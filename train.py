import argparse
import csv
import hashlib
import json
import pickle
import random
from dataclasses import asdict
from math import cos, pi
from pathlib import Path

import numpy as np
import torch
import sklearn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from augment import AugmentConfig, DualBranchAug
from model import ModelConfig, DualBranchEnsembleNet, head_classification_loss
from ensemble import FUSION_SETTINGS, META_LOGISTIC_SETTINGS, StagedEnsemble, entropy_weighted_fusion


LABEL_SMOOTHING = 0.05
WARMUP_EPOCHS = 5
TOP_CHECKPOINTS = 3
SUBJECT_AGGREGATIONS = {
    "mean": "arithmetic mean of final per-record PD probabilities",
    "median": "median of final per-record PD probabilities",
    "max": "maximum of final per-record PD probabilities",
    "min": "minimum of final per-record PD probabilities",
    "geometric_mean": "geometric mean of final per-record PD probabilities",
    "logit_mean": "sigmoid of the mean log-odds of final per-record PD probabilities",
}


def json_dump(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=convert, allow_nan=False), encoding="utf-8")


def read_ids(path, column="subject_id"):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False).tolist()
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data.get("subject_ids", data) if isinstance(data, dict) else data
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            raise ValueError("Empty subject-ID file")
        if column in rows[0]:
            col = rows[0].index(column)
            return [row[col] for row in rows[1:] if row]
        if len(rows[0]) != 1:
            raise ValueError("ID CSV needs the configured column or one ID per row")
        return [row[0] for row in rows if row]
    return path.read_text(encoding="utf-8-sig").splitlines()


def _first(mapping, keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _normalize_subject_ids(ids, n, source):
    if isinstance(ids, dict):
        raise ValueError("{} is a dictionary, not a record-aligned ID array. "
                         "Supply one real subject ID per record, in the original order.".format(source))
    values = np.asarray(ids, dtype=object)
    original_shape = values.shape
    if values.ndim == 2 and 1 in values.shape:
        values = values.reshape(-1)
    if values.ndim != 1 or len(values) != n:
        raise ValueError("Subject-ID shape/count mismatch: {} has shape {}, but labels contain {} records. "
                         "Expected ({},), ({}, 1), or (1, {}). IDs must repeat for multiple records "
                         "from the same subject; do not pass only the list of unique subjects.".format(
                             source, original_shape, n, n, n, n))
    groups = []
    for index, value in enumerate(values):
        if value is not None and not np.isscalar(value):
            raise ValueError("{}[{}] must be one scalar subject ID".format(source, index))
        value = "" if value is None else str(value).strip()
        if not value or value.lower() in ("nan", "none", "null"):
            raise ValueError("Missing subject ID at record {}; cannot guarantee subject isolation".format(index))
        groups.append(value)
    return groups


def _to_tc(value, channels, name):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("{} must have two dimensions, got {}".format(name, x.shape))
    if x.shape[1] == channels:
        pass
    elif x.shape[0] == channels:
        x = x.T
    else:
        raise ValueError("{} needs {} channels, got {}".format(name, channels, x.shape))
    if len(x) < 1 or not np.isfinite(x).all():
        raise ValueError("{} is empty or contains non-finite values".format(name))
    return np.ascontiguousarray(x)


def load_data(path, subject_ids_file=None, id_column="subject_id", *, include_touch_timestamps=False):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as archive:
            obj = {key: archive[key] for key in archive.files}
    else:
        with path.open("rb") as f:
            obj = pickle.load(f)
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        obj = obj.item() if obj.size == 1 else obj.tolist()
    builtin_ids, record_ids, touch_timestamps = None, None, None
    id_keys = ("subject_ids", "user_ids", "participant_ids", "groups", "healthCode")
    if isinstance(obj, dict):
        builtin_ids = _first(obj, id_keys)
        touch_timestamps = obj.get("touch_timestamps")
    if isinstance(obj, dict) and "data" in obj:
        samples = obj["data"]
        acc = [_first(s, ("ACC", "acc")) for s in samples]
        loc = [_first(s, ("LOC", "loc", "COO")) for s in samples]
        labels = [_first(s, ("label", "labels")) for s in samples]
        if builtin_ids is None:
            builtin_ids = [_first(s, ("subject_id", "user_id", "participant_id", "healthCode")) for s in samples]
        record_ids = [s.get("record_id", str(i)) for i, s in enumerate(samples)]
        if touch_timestamps is None and include_touch_timestamps:
            touch_timestamps = [s.get("touch_timestamps") for s in samples]
    elif isinstance(obj, dict):
        acc = _first(obj, ("processed_data_acc", "acc", "ACC"))
        loc = _first(obj, ("processed_data_loc", "loc", "LOC", "COO"))
        labels = _first(obj, ("labels", "label", "y"))
        record_ids = obj.get("record_ids")
    elif isinstance(obj, (tuple, list)) and len(obj) == 5:
        loc, touch_timestamps, acc, user_ids, labels = obj
        builtin_ids = user_ids
    elif isinstance(obj, (tuple, list)) and len(obj) == 3:
        acc, loc, labels = obj
    else:
        raise ValueError("Unsupported dataset format; see README.md")
    if acc is None or loc is None or labels is None:
        raise ValueError("Dataset needs acceleration, coordinates and labels")
    raw_labels = np.asarray(labels).reshape(-1)
    labels = raw_labels.astype(np.int64)
    if not np.isin(raw_labels, [0, 1]).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 (HC) or 1 (PD)")
    n = len(labels)
    if len(acc) != n or len(loc) != n or n == 0:
        raise ValueError("ACC, COO and labels must have the same nonzero record count")
    ids = read_ids(subject_ids_file, id_column) if subject_ids_file else builtin_ids
    if ids is None:
        structure = "keys={}".format(list(obj.keys())) if isinstance(obj, dict) else "type={}".format(type(obj).__name__)
        raise ValueError("Real subject IDs are required, one per record. No recognized ID field was found "
                         "in {} ({} records; {}). Supply subject_ids/user_ids in the dataset "
                         "or --subject_ids_file. No record-level fallback is allowed.".format(path, n, structure))
    source = str(subject_ids_file) if subject_ids_file else "dataset subject_ids/user_ids"
    groups = _normalize_subject_ids(ids, n, source)
    if subject_ids_file and builtin_ids is not None:
        if any(v is not None and str(v).strip() for v in np.asarray(builtin_ids, dtype=object).flat):
            present = _normalize_subject_ids(builtin_ids, n, "dataset subject_ids/user_ids")
            if present != groups:
                raise ValueError("External subject IDs disagree with dataset IDs")
    record_ids = list(map(str, record_ids)) if record_ids is not None else list(map(str, range(n)))
    if len(record_ids) != n or len(set(record_ids)) != n:
        raise ValueError("record_ids must be unique and match the record count")
    groups = np.asarray(groups)
    indices = np.arange(n)
    cohort = summarize_subject_cohort(labels, groups)
    data = {"acc": [_to_tc(acc[i], 3, "ACC record {}".format(i)) for i in indices],
            "loc": [_to_tc(loc[i], 2, "COO record {}".format(i)) for i in indices],
            "labels": labels[indices], "subject_ids": groups[indices],
            "record_ids": np.asarray(record_ids)[indices], "cohort": cohort}
    if include_touch_timestamps:
        if touch_timestamps is None or len(touch_timestamps) != n:
            raise ValueError("Expected one touch timestamp array per record")
        data["touch_timestamps"] = [touch_timestamps[i] for i in indices]
    return data


def subject_labels(labels, groups):
    mapping = {}
    for label, group in zip(labels, groups):
        if group in mapping and mapping[group] != int(label):
            raise ValueError("Conflicting labels for subject {}".format(group))
        mapping[group] = int(label)
    subjects = np.asarray(sorted(mapping))
    return subjects, np.asarray([mapping[s] for s in subjects])


def summarize_subject_cohort(labels, groups):
    _, targets = subject_labels(labels, groups)
    counts = np.bincount(targets, minlength=2)
    per_class = {"HC": int(counts[0]), "PD": int(counts[1])}
    return {"selection": "all_loaded_subjects",
            "original_subjects_per_class": dict(per_class),
            "subjects_per_class": per_class,
            "pd_subject_fraction": float(counts[1] / counts.sum()),
            "original_records": len(labels), "records": len(labels)}


def subject_folds(labels, groups, n_splits, seed):
    subjects, y_subject = subject_labels(labels, groups)
    if n_splits < 2 or np.bincount(y_subject, minlength=2).min() < n_splits:
        raise ValueError("Each class needs at least {} distinct subjects for this split".format(n_splits))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_subject, test_subject in splitter.split(subjects, y_subject):
        train = np.flatnonzero(np.isin(groups, subjects[train_subject]))
        test = np.flatnonzero(np.isin(groups, subjects[test_subject]))
        assert not set(groups[train]) & set(groups[test])
        yield train, test


def early_stopping_split(labels, groups, indices, validation_fraction, seed):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    indices = np.asarray(indices, dtype=np.int64)
    labels, groups = np.asarray(labels), np.asarray(groups)
    subjects, targets = subject_labels(labels[indices], groups[indices])
    if np.bincount(targets, minlength=2).min() < 2:
        raise ValueError("Early stopping needs at least two subjects per class in each outer-training "
                         "fold, so training and internal validation both contain HC and PD.")
    rng = np.random.RandomState(seed)
    selected = []
    for label in (0, 1):
        positions = rng.permutation(np.flatnonzero(targets == label))
        count = min(len(positions) - 1, max(1, int(np.ceil(len(positions) * validation_fraction))))
        selected.extend(positions[:count])
    validation_subjects = subjects[np.asarray(selected, dtype=np.int64)]
    mask = np.isin(groups[indices], validation_subjects)
    train, validation = indices[~mask], indices[mask]
    assert not set(train) & set(validation)
    assert not set(groups[train]) & set(groups[validation])
    return train, validation


def normalize_record(x):
    mean, std = x.mean(axis=0, keepdims=True), x.std(axis=0, keepdims=True)
    return (x - mean) / np.where(std < 1e-6, 1.0, std)


class AccLocDataset(Dataset):
    def __init__(self, data, indices, config, transform=None, allow_short_acc=False,
                 *, raw_transform=None):
        self.data, self.indices = data, np.asarray(indices)
        self.config, self.transform = config, transform
        self.allow_short_acc = allow_short_acc
        self.raw_transform = raw_transform

    def __len__(self):
        return len(self.indices)

    @staticmethod
    def _pad(x, length):
        out = torch.zeros(length, x.shape[1], dtype=torch.float32)
        valid = torch.zeros(length, dtype=torch.bool)
        out[:len(x)], valid[:len(x)] = x, True
        return out.T.contiguous(), valid

    def __getitem__(self, index):
        i, c = int(self.indices[index]), self.config
        acc, loc = self.data["acc"][i], self.data["loc"][i]
        if len(acc) < c.acc_seq_len and not self.allow_short_acc:
            raise ValueError("ACC record {} has only {} points; {} required. "
                             "Use the original records rather than invent missing samples, "
                             "or explicitly allow masked short records.".format(i, len(acc), c.acc_seq_len))
        start = max(0, (len(acc) - c.acc_seq_len) // 2)
        acc = acc[start:start + c.acc_seq_len]
        loc = loc[:c.loc_seq_len]
        if self.raw_transform is not None:
            acc, loc = self.raw_transform(acc, loc, i)
        if self.transform is not None:
            acc, loc = self.transform(torch.as_tensor(acc), torch.as_tensor(loc))
            acc, loc = acc.numpy(), loc.numpy()
        acc = torch.from_numpy(normalize_record(acc).astype(np.float32))
        loc = torch.from_numpy(normalize_record(loc).astype(np.float32))
        acc, acc_valid = self._pad(acc, c.acc_seq_len)
        loc, loc_valid = self._pad(loc, c.loc_seq_len)
        return {"acc": acc, "loc": loc, "acc_valid": acc_valid,
                "loc_valid": loc_valid, "label": torch.tensor(self.data["labels"][i]),
                "index": torch.tensor(i)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics(labels, probabilities, threshold=0.5):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    pre, rec, f1, _ = precision_recall_fscore_support(
        labels, pred, average="binary", zero_division=0)
    return {"auc": float(roc_auc_score(labels, probabilities)),
            "precision": float(pre), "recall": float(rec), "f1": float(f1),
            "acc": float(accuracy_score(labels, pred))}


def optimize_threshold(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if (labels.ndim != 1 or labels.shape != probabilities.shape or set(labels) != {0, 1}
            or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Threshold selection requires aligned binary labels and valid probabilities from both classes")
    false_positive_rate, sensitivity, thresholds = roc_curve(labels, probabilities, drop_intermediate=False)
    valid = (thresholds >= 0) & (thresholds <= 1)
    anchors = np.array([0.5, 1.0])
    anchor_predictions = probabilities[:, None] >= anchors
    anchor_youden = anchor_predictions[labels == 1].mean(axis=0) - anchor_predictions[labels == 0].mean(axis=0)
    youden = np.r_[sensitivity[valid] - false_positive_rate[valid], anchor_youden]
    thresholds = np.r_[thresholds[valid], anchors]
    tied = np.flatnonzero(np.isclose(youden, youden.max(), rtol=0, atol=1e-12))
    best = min(tied, key=lambda index: (abs(thresholds[index] - 0.5), -thresholds[index]))
    return float(thresholds[best]), float(youden[best])


def make_loader(data, indices, cfg, args, training=False, *, raw_transform=None):
    transform = DualBranchAug(AugmentConfig(
        p_time=args.aug_p_time, p_rotation=args.aug_p_rotation,
        p_shift=args.aug_p_shift, shift_max=args.aug_shift_max)) if training and args.use_aug else None
    dataset = AccLocDataset(data, indices, cfg, transform, args.allow_short_acc,
                            raw_transform=raw_transform)
    sampler = None
    if training and args.balanced_sampling:
        y = data["labels"][indices]
        _, first, membership, records_per_subject = np.unique(
            data["subject_ids"][indices], return_index=True, return_inverse=True, return_counts=True)
        subjects_per_class = np.bincount(y[first], minlength=2)
        weights = 1.0 / (subjects_per_class[y] * records_per_subject[membership])
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                         len(indices), replacement=True)
    return DataLoader(dataset, batch_size=args.batch_size,
                      shuffle=training and sampler is None, sampler=sampler,
                      num_workers=args.num_workers)


def move_batch(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_model(model, loader, device, description="Validation", no_progress=False):
    model.eval()
    labels, probabilities, indices, features, head_probabilities = [], [], [], [], []
    loss_sum = 0.0
    with tqdm(loader, desc=description, dynamic_ncols=True, leave=False,
              disable=no_progress) as progress:
        for batch in progress:
            batch = move_batch(batch, device)
            result = model(batch["acc"], batch["loc"], batch["acc_valid"], batch["loc_valid"])
            loss_sum += head_classification_loss(result, batch["label"]).item() * len(batch["label"])
            labels.extend(batch["label"].cpu().tolist())
            probabilities.extend(result["mean_probabilities"].cpu().numpy())
            features.extend(result["meta_features"].cpu().numpy())
            head_probabilities.extend(result["head_probabilities"].cpu().numpy())
            indices.extend(batch["index"].cpu().tolist())
            progress.set_postfix(loss="{:.4f}".format(loss_sum / len(labels)))
    return {"labels": np.asarray(labels), "mean_probabilities": np.asarray(probabilities),
            "meta_features": np.asarray(features), "head_probabilities": np.asarray(head_probabilities),
            "indices": np.asarray(indices), "loss": loss_sum / len(labels)}


def schedule_settings(args):
    warmup = min(WARMUP_EPOCHS, args.epochs)
    return {"name": "linear_warmup_then_cosine", "warmup_epochs": warmup,
            "cosine_epochs": args.epochs - warmup, "eta_min": args.min_lr, "step_unit": "epoch"}


def fit_fold(data, train_indices, cfg, args, hyperparameters, device, description="Fold",
             *, validation_indices, model_factory=DualBranchEnsembleNet):
    local_args = argparse.Namespace(**vars(args))
    for key, value in hyperparameters.items():
        setattr(local_args, key, value)
    if set(train_indices) & set(validation_indices):
        raise ValueError("Neural training and early-stopping validation records overlap")
    if set(data["subject_ids"][train_indices]) & set(data["subject_ids"][validation_indices]):
        raise ValueError("Neural training and early-stopping validation subjects overlap")
    train_loader = make_loader(data, train_indices, cfg, local_args, training=True)
    validation_loader = make_loader(data, validation_indices, cfg, local_args)
    model = model_factory(cfg).to(device)
    opt_name = local_args.optimizer.lower()
    if opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=local_args.lr,
                                     weight_decay=local_args.weight_decay, momentum=0.9)
    elif opt_name in ("adam", "adamw"):
        cls = torch.optim.Adam if opt_name == "adam" else torch.optim.AdamW
        optimizer = cls(model.parameters(), lr=local_args.lr, weight_decay=local_args.weight_decay)
    else:
        raise ValueError("Unsupported optimizer: " + opt_name)
    schedule = schedule_settings(args)
    warmup, cosine_epochs = schedule["warmup_epochs"], schedule["cosine_epochs"]
    min_factor = args.min_lr / local_args.lr

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        if cosine_epochs == 0:
            return 1.0
        elapsed = min(step - warmup + 1, cosine_epochs)
        return min_factor + (1 - min_factor) * (1 + cos(pi * elapsed / cosine_epochs)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    history = []
    checkpoints = []
    stopping_reference = float("inf")
    bad_epochs = 0
    stopped_early = False
    with tqdm(range(1, args.epochs + 1), desc=description + " epochs",
              dynamic_ncols=True, disable=args.no_progress) as epochs:
        for epoch in epochs:
            current_lr = optimizer.param_groups[0]["lr"]
            model.train()
            train_loss, seen = 0.0, 0
            with tqdm(train_loader, desc="{} train {}/{}".format(description, epoch, args.epochs),
                      dynamic_ncols=True, leave=False, disable=args.no_progress) as batches:
                for batch in batches:
                    batch = move_batch(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    result = model(batch["acc"], batch["loc"], batch["acc_valid"], batch["loc_valid"])
                    loss = head_classification_loss(result, batch["label"], label_smoothing=LABEL_SMOOTHING)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    seen += len(batch["label"])
                    train_loss += loss.item() * len(batch["label"])
                    batches.set_postfix(loss="{:.4f}".format(train_loss / seen),
                                        lr="{:.2g}".format(optimizer.param_groups[0]["lr"]))
            validation = evaluate_model(model, validation_loader, device,
                                        description + " early-stopping validation", args.no_progress)
            val_loss = float(validation["loss"])
            if not np.isfinite(val_loss):
                raise FloatingPointError("Non-finite early-stopping validation loss")
            improved = not checkpoints or val_loss < checkpoints[0][0]
            if len(checkpoints) < TOP_CHECKPOINTS or val_loss < checkpoints[-1][0]:
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                checkpoints.append((val_loss, epoch, state))
                checkpoints.sort(key=lambda entry: (entry[0], entry[1]))
                del checkpoints[TOP_CHECKPOINTS:]
            significant_improvement = val_loss < stopping_reference - args.early_stopping_min_delta
            if significant_improvement:
                stopping_reference, bad_epochs = val_loss, 0
            else:
                bad_epochs += 1
            scheduler.step()
            history.append({"epoch": epoch, "train_loss": train_loss / seen,
                            "validation_loss": val_loss, "lr": current_lr,
                            "next_lr": optimizer.param_groups[0]["lr"],
                            "is_best": improved, "significant_improvement": significant_improvement,
                            "epochs_without_improvement": bad_epochs})
            epochs.set_postfix(train_loss="{:.4f}".format(train_loss / seen),
                               val_loss="{:.4f}".format(val_loss), lr="{:.2g}".format(current_lr),
                               patience="{}/{}".format(bad_epochs, args.early_stopping_patience))
            tqdm.write("{} epoch {}/{} | train_loss={:.4f} | inner_val_loss={:.4f} | "
                       "lr={:.6g} | best_epoch={} | patience={}/{}".format(
                           description, epoch, args.epochs, train_loss / seen, val_loss, current_lr,
                           checkpoints[0][1], bad_epochs, args.early_stopping_patience))
            if bad_epochs >= args.early_stopping_patience:
                stopped_early = epoch < args.epochs
                tqdm.write(description + " early stopping: averaging top validation checkpoints")
                break
    best_loss, best_epoch, best_state = checkpoints[0]
    averaged_state = {
        key: torch.stack([state[key] for _, _, state in checkpoints]).mean(dim=0)
        if value.is_floating_point() else value
        for key, value in best_state.items()
    }
    model.load_state_dict(averaged_state)
    model.eval()
    return model, {"epochs_trained": len(history), "max_epochs": args.epochs,
                   "best_epoch": best_epoch, "best_validation_loss": best_loss,
                   "checkpoint": "top_3_inner_validation_loss_weight_average", "stopped_early": stopped_early,
                   "averaged_checkpoints": [{"epoch": epoch, "validation_loss": loss}
                                            for loss, epoch, _ in checkpoints],
                   "loss": "mean of per-head cross-entropies", "label_smoothing": LABEL_SMOOTHING,
                   "scheduler": schedule,
                   "early_stopping": {"monitor": "inner_validation_loss", "mode": "min",
                                      "patience": args.early_stopping_patience,
                                      "min_delta": args.early_stopping_min_delta},
                   "fit_records": len(train_indices), "inner_validation_records": len(validation_indices),
                   "history": history, "hyperparameters": hyperparameters}


def fit_meta_stage(model, data, train_indices, cfg, args, device, description="Stage 2"):
    model.eval()
    model.requires_grad_(False)
    rows = evaluate_model(model, make_loader(data, train_indices, cfg, args), device,
                          description + " training features", args.no_progress)
    ensemble = StagedEnsemble(model.meta_input_dim, seed=args.seed)
    ensemble.fit(rows["meta_features"], rows["labels"])
    return ensemble


def score_records(data, ensemble, prediction, mode):
    indices = prediction["indices"]
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Record scoring requires one output per task record")
    paths = ensemble.predict_paths(prediction["meta_features"], prediction["mean_probabilities"])
    _, weights, entropies = entropy_weighted_fusion(paths["mean"], paths["meta"])
    return {"indices": indices, "record_ids": data["record_ids"][indices],
            "subject_ids": data["subject_ids"][indices], "labels": prediction["labels"],
            "probabilities": paths[mode][:, 1], "ensemble_mode": mode,
            "mean_probabilities": paths["mean"][:, 1], "meta_probabilities": paths["meta"][:, 1],
            "mean_weights": weights[:, 0], "meta_weights": weights[:, 1],
            "mean_entropies": entropies[:, 0], "meta_entropies": entropies[:, 1]}


def aggregate_record_probabilities(records, method):
    if method not in SUBJECT_AGGREGATIONS:
        raise ValueError("Unknown subject aggregation method: {}. Choose from {}".format(
            method, ", ".join(SUBJECT_AGGREGATIONS)))
    record_labels = np.asarray(records["labels"])
    record_subjects = np.asarray(records["subject_ids"])
    scores = np.asarray(records["probabilities"], dtype=np.float64)
    if (scores.ndim != 1 or not scores.size or record_labels.shape != scores.shape
            or record_subjects.shape != scores.shape):
        raise ValueError("Subject aggregation needs aligned nonempty 1D subjects, labels and probabilities")
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Record PD probabilities must be finite and in [0,1]")
    subjects, first, membership, counts = np.unique(
        record_subjects, return_index=True, return_inverse=True, return_counts=True)
    labels = record_labels[first]
    if not np.array_equal(labels[membership], record_labels):
        raise ValueError("Subject aggregation requires a consistent label for each subject")
    if method == "mean":
        probabilities = np.bincount(membership, weights=scores, minlength=len(subjects)) / counts
    else:
        probabilities = []
        for index in range(len(subjects)):
            values = scores[membership == index]
            if np.all(values == values[0]):
                value = values[0]
            elif method in ("median", "max", "min"):
                value = getattr(np, method)(values)
            elif method == "geometric_mean":
                value = 0.0 if np.any(values == 0) else np.exp(np.mean(np.log(values)))
            else:
                log_odds = np.log(np.maximum(values, 1e-12)) - np.log(np.maximum(1 - values, 1e-12))
                value = np.exp(-np.logaddexp(0.0, -np.mean(log_odds)))
            probabilities.append(value)
        probabilities = np.asarray(probabilities, dtype=np.float64)
    return {"subject_ids": subjects, "labels": labels, "record_counts": counts,
            "probabilities": probabilities}


def record_identity_digest(data, indices):
    rows = [(str(data["record_ids"][i]), str(data["subject_ids"][i]), int(data["labels"][i])) for i in indices]
    encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_record_predictions(path, fold_predictions):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "subject_id", "record_id", "record_index", "label", "probability_pd",
                         "p_mean", "p_meta", "w_mean", "w_meta", "h_mean", "h_meta", "ensemble_mode"])
        for fold, records in fold_predictions:
            order = np.lexsort((records["indices"], records["subject_ids"]))
            for row in order:
                writer.writerow([fold, records["subject_ids"][row], records["record_ids"][row],
                                 int(records["indices"][row]), int(records["labels"][row]),
                                 float(records["probabilities"][row]),
                                 float(records["mean_probabilities"][row]), float(records["meta_probabilities"][row]),
                                 float(records["mean_weights"][row]), float(records["meta_weights"][row]),
                                 float(records["mean_entropies"][row]), float(records["meta_entropies"][row]),
                                 records["ensemble_mode"]])


def write_subject_predictions(path, fold_predictions):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "subject_id", "record_count", "label", "probability_pd", "prediction", "threshold"])
        for fold, prediction, threshold in fold_predictions:
            for subject, count, label, probability in zip(
                    prediction["subject_ids"], prediction["record_counts"],
                    prediction["labels"], prediction["probabilities"]):
                writer.writerow([fold, subject, int(count), int(label), float(probability),
                                 int(probability >= threshold), threshold])


def aggregate(folds, key):
    names = ("auc", "precision", "recall", "f1", "acc")
    return {name: {"mean": float(np.mean([f[key][name] for f in folds])),
                   "std": float(np.std([f[key][name] for f in folds], ddof=1))}
            for name in names}


def print_label_distribution(data, indices, description):
    labels, groups = data["labels"][indices], data["subject_ids"][indices]
    subjects, person_labels = subject_labels(labels, groups)
    result = {}
    for unit, values in (("records", labels), ("subjects", person_labels)):
        counts = np.bincount(values, minlength=2)
        total = len(values)
        result[unit] = {"total": total, "HC": int(counts[0]), "PD": int(counts[1])}
        tqdm.write("{} {}: total={} | HC(0)={} ({:.2%}) | PD(1)={} ({:.2%})".format(
            description, unit, total, counts[0], counts[0] / total, counts[1], counts[1] / total))
    return result


def print_fold_metrics(description, values):
    tqdm.write("{} subjects | AUC={:.4f} ACC={:.4f} Precision={:.4f} Recall={:.4f} F1={:.4f}".format(
        description, values["auc"], values["acc"], values["precision"],
        values["recall"], values["f1"]))


def save_cv_report(output, summary):
    json_dump(output / "cv_report.json", summary)
    with (output / "cv_report.txt").open("w", encoding="utf-8") as f:
        f.write("K-fold CV; split_level={}; inner validation, warmup, cosine annealing and early stopping.\n".format(
            summary["split_level"]))
        f.write("Stage 1: label-smoothed per-head CE; average up to three lowest-inner-validation-loss checkpoints.\n")
        f.write("Stage 2: neural-training-subset features -> scaler + balanced L2 logistic regression (C=0.05).\n")
        f.write("Combined record probabilities: entropy-softmax weights, fixed tau=1, no fitted fusion parameters.\n")
        f.write("Maximum epochs: {}; early-stopping settings: {}\n".format(
            summary["max_epochs"], summary["early_stopping"]))
        f.write("Epochs trained per fold: {}\n".format([fold["epochs_trained"] for fold in summary["folds"]]))
        f.write("Best epoch per fold: {}\n".format([fold["best_epoch"] for fold in summary["folds"]]))
        f.write("Subject scoring: {}. Record probabilities are saved in record_predictions.csv.\n".format(
            summary["subject_aggregation"]))
        f.write("Threshold selection: {}\n".format(summary["threshold_policy"]))
        f.write("Outer test thresholds by fold: {}\n".format(summary["fold_thresholds"]))
        if summary.get("selected_from_grid"):
            f.write("Each outer fold selected its hyperparameters on its own internal validation split.\n")
            for fold in summary["folds"]:
                f.write("Fold {}: candidate {}; hyperparameters={}; inner subject AUC={:.6f}\n".format(
                    fold["fold"], fold["candidate_id"], fold["hyperparameters"],
                    fold["inner_validation_metrics"]["auc"]))
        f.write("Outer test folds were evaluated with the selected models after fitting.\n")
        f.write("subject_metrics\n")
        for key, value in summary["subject_metrics"].items():
            f.write("  {}: {:.6f} +/- {:.6f} (fold SD)\n".format(key, value["mean"], value["std"]))


def fit_and_select_candidate(data, fit_indices, stopping_indices, cfg, args, device,
                             candidates, fold):
    ranking = []
    best_key = None
    for candidate_id, hyper in enumerate(candidates, 1):
        fold_args = argparse.Namespace(**dict(vars(args), **hyper))
        description = "Fold {}/{} | Config {}/{}".format(fold, args.kfold, candidate_id, len(candidates))
        tqdm.write("{}: {}".format(description, hyper))
        set_seed(args.seed + fold)
        model, training = fit_fold(data, fit_indices, cfg, args, hyper, device, description,
                                   validation_indices=stopping_indices)
        ensemble = fit_meta_stage(model, data, fit_indices, cfg, fold_args, device, description)
        loader = make_loader(data, stopping_indices, cfg, fold_args)
        prediction = evaluate_model(model, loader, device, description + " selection validation", args.no_progress)
        records = score_records(data, ensemble, prediction, args.ensemble)
        subject_prediction = aggregate_record_probabilities(records, args.subject_aggregation)
        validation_labels = subject_prediction["labels"]
        validation_probabilities = subject_prediction["probabilities"]
        threshold, youden_j = (optimize_threshold(validation_labels, validation_probabilities)
                               if args.threshold is None else (args.threshold, None))
        scores = metrics(validation_labels, validation_probabilities, threshold)
        loss = prediction["loss"]
        print_fold_metrics(description + " inner validation", scores)
        ranking.append({"candidate_id": candidate_id, "hyperparameters": hyper,
                        "inner_validation_metrics": scores, "inner_validation_loss": loss,
                        "threshold": threshold, "inner_validation_youden_j": youden_j})
        key = (-scores["auc"], loss, candidate_id)
        if best_key is None or key < best_key:
            best_key = key
            selected = (model.cpu(), ensemble, training, fold_args)
        del model, ensemble, prediction

    ranking.sort(key=lambda entry: (-entry["inner_validation_metrics"]["auc"],
                                    entry["inner_validation_loss"], entry["candidate_id"]))
    for rank, entry in enumerate(ranking, 1):
        entry["rank"] = rank
    return (*selected, ranking)


def save_grid_report(output, summary, search_folds):
    selection = {"protocol": summary["protocol"], "split_level": summary["split_level"],
                 "validation_fraction": summary["early_stopping"]["validation_fraction"],
                 "selection_metric": "inner validation subject-level AUC within each outer fold",
                 "tie_breakers": ["lowest inner-validation loss", "candidate order"],
                 "outer_test_used_for_selection": False}
    json_dump(output / "grid_summary.json", dict(selection, folds=search_folds))
    json_dump(output / "best_config.json", dict(selection, folds=[
        {"fold": entry["fold"], "directory": "fold_{}".format(entry["fold"]),
         **entry["candidates"][0]} for entry in search_folds]))
    with (output / "grid_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "rank", "candidate_id", "lr", "batch_size", "optimizer", "weight_decay",
                         "inner_auc", "inner_precision", "inner_recall", "inner_f1", "inner_acc", "inner_loss",
                         "threshold", "inner_youden_j"])
        for entry in search_folds:
            for candidate in entry["candidates"]:
                hyper = candidate["hyperparameters"]
                scores = candidate["inner_validation_metrics"]
                writer.writerow([entry["fold"], candidate["rank"], candidate["candidate_id"],
                                 hyper["lr"], hyper["batch_size"], hyper["optimizer"], hyper["weight_decay"],
                                 scores["auc"], scores["precision"], scores["recall"], scores["f1"], scores["acc"],
                                 candidate["inner_validation_loss"], candidate["threshold"],
                                 candidate["inner_validation_youden_j"]])


def run_kfold_once(args, candidates=None):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if min(args.acc_seq_len, args.loc_seq_len) < 1 or args.lr <= 0 or args.weight_decay < 0:
        raise ValueError("Sequence lengths and lr must be positive; weight_decay must be nonnegative")
    if args.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive")
    if not np.isfinite(args.early_stopping_min_delta) or args.early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be finite and nonnegative")
    if not np.isfinite(args.min_lr) or args.min_lr < 0:
        raise ValueError("min_lr must be finite and nonnegative")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    threshold_policy = ({"criterion": "youden_j", "subset": "inner_validation", "unit": "subject",
                         "tie_breakers": ["closest to 0.5", "higher threshold"]}
                        if args.threshold is None else {"criterion": "fixed", "value": args.threshold})
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    device_name = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    data = load_data(args.data_pickle, args.subject_ids_file, args.id_column)
    cohort = data["cohort"]
    tqdm.write("Cohort subjects (all retained): {} | PD fraction={:.2%}".format(
        cohort["subjects_per_class"], cohort["pd_subject_fraction"]))
    cfg = ModelConfig(acc_seq_len=args.acc_seq_len, loc_seq_len=args.loc_seq_len,
                      modality=args.modality, ensemble=args.ensemble)
    if not args.allow_short_acc and any(len(x) < cfg.acc_seq_len for x in data["acc"]):
        raise ValueError("Some ACC records are shorter than acc_seq_len. Original 1800/2000-point "
                         "records are required with --reject_short_acc; use --allow_short_acc "
                         "to explicitly permit masked padding.")
    splits = list(subject_folds(data["labels"], data["subject_ids"], args.kfold, args.seed))
    inner_splits = [early_stopping_split(data["labels"], data["subject_ids"], train,
                    args.validation_fraction, args.seed + fold)
                    for fold, (train, _) in enumerate(splits, 1)]
    split_level = "subject"
    is_search = candidates is not None
    protocol = ("subject_grouped_kfold_with_single_inner_validation_search" if is_search
                else "subject_grouped_kfold_with_inner_early_stopping")
    if candidates is None:
        candidates = [{"lr": args.lr, "batch_size": args.batch_size,
                       "optimizer": args.optimizer, "weight_decay": args.weight_decay}]
    if not candidates:
        raise ValueError("Empty hyperparameter grid")
    for hyper in candidates:
        if (hyper["lr"] <= 0 or hyper["batch_size"] < 1 or hyper["weight_decay"] < 0
                or hyper["optimizer"].lower() not in ("adam", "adamw", "sgd")):
            raise ValueError("Invalid candidate hyperparameters")
        if args.min_lr >= hyper["lr"]:
            raise ValueError("min_lr must be below every candidate initial lr; reduce --min_lr")
    output = Path(args.output_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory to avoid mixing experiments: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    subjects, subject_y = subject_labels(data["labels"], data["subject_ids"])
    json_dump(output / "run_config.json", {"arguments": vars(args), "model": asdict(cfg),
        "candidates": candidates, "torch": torch.__version__, "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "implementation": "staged_features18_entropy_fusion_then_subject_" + args.subject_aggregation,
        "device": str(device), "records": len(data["labels"]), "subjects": len(subjects),
        "subjects_per_class": np.bincount(subject_y, minlength=2),
        "cohort": cohort, "evaluation_unit": "subject", "threshold_policy": threshold_policy,
        "subject_aggregation_method": args.subject_aggregation,
        "subject_aggregation": SUBJECT_AGGREGATIONS[args.subject_aggregation],
        "protocol": protocol, "split_level": split_level,
        "epoch_selection": "average up to three checkpoints ranked by internal validation loss",
        "label_smoothing": LABEL_SMOOTHING,
        "training_sampling": "subject_balanced_by_class" if args.balanced_sampling else "record_shuffle",
        "scheduler": schedule_settings(args),
        "early_stopping": {"validation_fraction": args.validation_fraction,
                           "split_level": split_level, "monitor": "inner_validation_loss",
                           "patience": args.early_stopping_patience,
                           "min_delta": args.early_stopping_min_delta},
        "training_method": "staged_neural_then_sklearn",
        "meta_training_source": "in-sample neural-training-subset features; internal validation excluded",
        "meta_input": "concatenated six-dimensional latent features per head",
        "scaler": "sklearn StandardScaler fitted on neural-training-subset features only",
        "fusion": "per-record entropy-softmax weighted Mean and Meta probabilities; fixed tau=1",
        "probability_fusion": FUSION_SETTINGS,
        "meta_settings": META_LOGISTIC_SETTINGS,
        "has_internal_validation_split": True, "has_separate_test_set": False,
        "has_held_out_outer_test_folds": True, "outer_test_used_for_selection": False,
        "selection": "inner validation subject-level AUC within each outer fold" if is_search else "fixed hyperparameters"})
    tqdm.write("Device={} | split_level={} | records={} | subjects={} | folds={} | candidates={} | max_epochs={}".format(
        device, split_level, len(data["labels"]), len(subjects), args.kfold, len(candidates), args.epochs))
    folds, search_folds, record_predictions, subject_predictions = [], [], [], []
    for fold, ((train, test), (fit_indices, stopping_indices)) in enumerate(zip(splits, inner_splits), 1):
        description = "Fold {}/{}".format(fold, args.kfold)
        train_ids, test_ids = [set(data["subject_ids"][idx]) for idx in (train, test)]
        fit_ids, stopping_ids = [set(data["subject_ids"][idx]) for idx in (fit_indices, stopping_indices)]
        shared_subjects = sorted(train_ids & test_ids)
        assert not shared_subjects and not fit_ids & stopping_ids
        assert fit_ids | stopping_ids == train_ids
        tqdm.write("\n" + description)
        distribution = {"train": print_label_distribution(data, train, "Outer train"),
                        "validation": print_label_distribution(data, test, "Outer test"),
                        "fit": print_label_distribution(data, fit_indices, "Neural/Meta train"),
                        "early_stopping": print_label_distribution(data, stopping_indices, "Inner validation")}
        fold_dir = output / "fold_{}".format(fold)
        fold_dir.mkdir()
        json_dump(fold_dir / "split.json", {"split_level": split_level,
            "train_indices": train, "validation_indices": test,
            "train_subjects": sorted(train_ids), "validation_subjects": sorted(test_ids),
            "fit_indices": fit_indices, "early_stopping_indices": stopping_indices,
            "fit_subjects": sorted(fit_ids), "early_stopping_subjects": sorted(stopping_ids),
            "train_indices_definition": "outer-training complement, partitioned into fit and inner validation subsets",
            "validation_indices_definition": "outer test fold, excluded from fitting, early stopping and hyperparameter selection",
            "validation_record_identity_sha256": record_identity_digest(data, test),
            "shared_subjects": shared_subjects, "shared_subject_count": len(shared_subjects),
            "label_distribution": distribution})

        model, ensemble, training, fold_args, ranking = fit_and_select_candidate(
            data, fit_indices, stopping_indices, cfg, args, device, candidates, fold)
        selection = ranking[0]
        threshold = selection["threshold"]
        if is_search:
            search_folds.append({"fold": fold, "candidates": ranking})
            tqdm.write("{} selected candidate {} | inner validation AUC={:.4f}".format(
                description, selection["candidate_id"], selection["inner_validation_metrics"]["auc"]))
        tqdm.write("{} classification threshold={:.8g} | {}".format(
            description, threshold, threshold_policy["criterion"]))

        test_loader = make_loader(data, test, cfg, fold_args)
        prediction = evaluate_model(model.to(device), test_loader, device, description + " outer test", args.no_progress)
        records = score_records(data, ensemble, prediction, args.ensemble)
        subject_prediction = aggregate_record_probabilities(records, args.subject_aggregation)
        subject_scores = metrics(subject_prediction["labels"], subject_prediction["probabilities"], threshold)
        print_fold_metrics(description + " outer test", subject_scores)
        record_predictions.append((fold, records))
        subject_predictions.append((fold, subject_prediction, threshold))
        write_record_predictions(fold_dir / "record_predictions.csv", [(fold, records)])
        write_subject_predictions(fold_dir / "subject_predictions.csv", [(fold, subject_prediction, threshold)])
        json_dump(fold_dir / "training_history.json", training)
        torch.save(model.cpu().state_dict(), fold_dir / "model.pt")
        ensemble.save(fold_dir / "meta.pkl")
        json_dump(fold_dir / "model_config.json", asdict(cfg))
        parameters = sum(p.numel() for p in model.parameters())
        result = {"fold": fold, "split_level": split_level,
            "shared_subject_count": len(shared_subjects),
            "epochs_trained": training["epochs_trained"],
            "max_epochs": args.epochs, "best_epoch": training["best_epoch"],
            "best_inner_validation_loss": training["best_validation_loss"],
            "stopped_early": training["stopped_early"],
            "checkpoint": training["checkpoint"], "threshold_policy": threshold_policy,
            "subject_metrics": subject_scores, "train_records": len(train),
            "validation_records": len(test), "train_subjects": len(train_ids),
            "validation_subjects": len(test_ids),
            "neural_train_records": len(fit_indices), "neural_train_subjects": len(fit_ids),
            "early_stopping_records": len(stopping_indices), "early_stopping_subjects": len(stopping_ids),
            "parameters": parameters, "meta_parameters": ensemble.parameter_count,
            "total_fitted_parameters": parameters + ensemble.parameter_count,
            "meta_input_dim_derived": model.meta_input_dim,
            "head_feature_dim": cfg.head_feature_dim, "head_order": model.head_names,
            "meta_training_source": "in-sample neural-training-subset features; internal validation excluded",
            "meta_fit_records": len(fit_indices), "meta_fit_subjects": len(fit_ids),
            "meta_scaler_samples_seen": int(ensemble.pipeline.named_steps["scaler"].n_samples_seen_),
            "meta_solver_iterations": ensemble.pipeline.named_steps["logistic"].n_iter_,
            "probability_fusion": FUSION_SETTINGS, "ensemble_mode": args.ensemble,
            "subject_aggregation_method": args.subject_aggregation,
            "subject_aggregation": SUBJECT_AGGREGATIONS[args.subject_aggregation],
            **selection}
        json_dump(fold_dir / "metrics.json", result)
        tqdm.write("Neural parameters={} | Meta parameters={} | Meta input={} | entropy weights, tau=1".format(
            parameters, ensemble.parameter_count, model.meta_input_dim))
        folds.append(result)
        del model, ensemble
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {"protocol": protocol, "split_level": split_level,
               "evaluation_unit": "subject", "cohort": cohort,
               "probability_fusion": FUSION_SETTINGS,
               "subject_aggregation_method": args.subject_aggregation,
               "subject_aggregation": SUBJECT_AGGREGATIONS[args.subject_aggregation],
               "epochs": args.epochs, "threshold_policy": threshold_policy,
               "fold_thresholds": [fold["threshold"] for fold in folds],
               "max_epochs": args.epochs, "has_internal_validation_split": True,
               "has_held_out_outer_test_folds": True, "outer_test_used_for_selection": False,
               "selected_from_grid": is_search,
               "early_stopping": {"validation_fraction": args.validation_fraction,
                                  "patience": args.early_stopping_patience,
                                  "min_delta": args.early_stopping_min_delta},
               "subject_metrics": aggregate(folds, "subject_metrics"), "folds": folds}
    if is_search:
        save_grid_report(output, summary, search_folds)
    else:
        summary["hyperparameters"] = candidates[0]
    write_record_predictions(output / "record_predictions.csv", record_predictions)
    write_subject_predictions(output / "subject_predictions.csv", subject_predictions)
    save_cv_report(output, summary)
    scores = summary["subject_metrics"]
    tqdm.write("Subject-level outer test CV: AUC={:.4f} +/- {:.4f}, ACC={:.4f} +/- {:.4f}".format(
        scores["auc"]["mean"], scores["auc"]["std"], scores["acc"]["mean"], scores["acc"]["std"]))
    return summary


def subject_ids_source(value):
    return None if value.strip().lower() == "embedded" else value


def threshold_option(value):
    if value.strip().lower() == "auto":
        return None
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use 'auto' or a number in [0,1]") from error
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("Use 'auto' or a number in [0,1]")
    return threshold


def add_boolean_choice(parser, enabled, disabled, dest, help):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(enabled, dest=dest, action="store_true", help=help)
    group.add_argument(disabled, dest=dest, action="store_false")


def add_data_arguments(parser):
    parser.add_argument("--data_pickle", required=True)
    parser.add_argument("--subject_ids_file", type=subject_ids_source, required=True,
                        help="An aligned subject-ID file, or 'embedded' to use IDs in the dataset")
    parser.add_argument("--id_column", required=True,
                        help="Subject-ID column name when using a CSV ID file")
    parser.add_argument("--subject_aggregation", "--subject-aggregation",
                        choices=list(SUBJECT_AGGREGATIONS), required=True,
                        help="Explicit subject probability aggregation; must also match the saved model at prediction")


def add_runtime_arguments(parser):
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--num_workers", type=int, required=True)
    parser.add_argument("--device", required=True, help="cpu, cuda:0, or auto")
    parser.add_argument("--torch_threads", type=int, required=True,
                        help="CPU thread count; 0 explicitly retains the PyTorch runtime setting")
    add_boolean_choice(parser, "--allow_short_acc", "--reject_short_acc", "allow_short_acc",
                       "Permit masked padding for short ACC records")
    add_boolean_choice(parser, "--no_progress", "--progress", "no_progress",
                       "Disable tqdm bars; retain distributions and fold results")


def build_parser():
    p = argparse.ArgumentParser(description="Staged DBCM-Net with explicitly supplied settings, subject-level K-fold CV and isolated inner validation.")
    add_data_arguments(p)
    add_runtime_arguments(p)
    p.add_argument("--output_root", required=True)
    p.add_argument("--kfold", type=int, required=True)
    p.add_argument("--epochs", type=int, required=True, help="Maximum neural-training epochs")
    p.add_argument("--validation_fraction", type=float, required=True,
                   help="Class-stratified internal validation fraction within outer-training folds")
    p.add_argument("--early_stopping_patience", type=int, required=True,
                   help="Stop after this many epochs without a sufficient validation-loss improvement")
    p.add_argument("--early_stopping_min_delta", type=float, required=True,
                   help="Minimum validation-loss decrease that resets early-stopping patience")
    p.add_argument("--min_lr", type=float, required=True,
                   help="Minimum learning rate for cosine annealing after warmup")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], required=True)
    p.add_argument("--weight_decay", type=float, required=True)
    p.add_argument("--acc_seq_len", type=int, required=True)
    p.add_argument("--loc_seq_len", type=int, required=True)
    p.add_argument("--modality", choices=["both", "acc", "loc"], required=True)
    p.add_argument("--ensemble", choices=["mean", "meta", "combined"], required=True)
    add_boolean_choice(p, "--aug", "--no_aug", "use_aug", "Enable training data augmentation")
    add_boolean_choice(p, "--balanced_sampling", "--no_balanced_sampling", "balanced_sampling",
                       "Enable subject-level class-balanced training sampling; retain the full cohort")
    p.add_argument("--aug_p_time", type=float, required=True)
    p.add_argument("--aug_p_rotation", type=float, required=True)
    p.add_argument("--aug_p_shift", type=float, required=True)
    p.add_argument("--aug_shift_max", type=float, required=True,
                   help="Maximum shift as a fraction of each coordinate channel's standard deviation")
    p.add_argument("--threshold", type=threshold_option, required=True,
                   help="'auto' selects a threshold on each inner validation split; a number fixes the threshold")
    p.add_argument("--seed", type=int, required=True)
    return p


if __name__ == "__main__":
    run_kfold_once(build_parser().parse_args())
