# main.py
import os
import re
import json
import gc
import pickle
import argparse
import random
from itertools import product
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from model1 import TFFormer_Light, Config


# =========================
# GRID
# =========================
GRID = {
    "lr": [1e-4, 1e-3],
    "batch_size": [32, 64, 128],
    "optimizer": ["adamw", "adam", "sgd"],
    "weight_decay": [1e-5, 1e-4],
}


# =========================
# Utils
# =========================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    if p:
        os.makedirs(p, exist_ok=True)


def atomic_write_text(path: str, text: str):
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: str, obj: dict):
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def safe_folder_name(s: str, max_len: int = 180) -> str:
    s = re.sub(r"[^\w\.\-_=]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len] if len(s) > max_len else s


def infer_task_name_from_path(pkl_path: str) -> str:
    p = pkl_path.replace("\\", "/").lower()
    for t in ["outbound", "rest", "return"]:
        if f"/{t}/" in p:
            return t.capitalize()
    return "Task"


def fmt_metrics(m: dict) -> str:
    return (
        f"loss={m.get('loss', 0.0):.4f} "
        f"acc={m.get('acc', 0.0):.3f} "
        f"auc={m.get('auc', 0.5):.3f} "
        f"f1={m.get('f1', 0.0):.3f} "
        f"pre={m.get('precision', 0.0):.3f} "
        f"rec={m.get('recall', 0.0):.3f} "
        f"sens={m.get('sensitivity', 0.0):.3f} "
        f"fnr={m.get('fnr', 0.0):.3f}"
    )


# =========================
# Load PKL -> DataFrame
# =========================
def build_df_from_task_pkl(pkl_path: str) -> pd.DataFrame:
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Not found: {pkl_path}")

    print("[PKL] Loading:", pkl_path)
    task_name = infer_task_name_from_path(pkl_path)

    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)

    if not (isinstance(obj, (tuple, list)) and len(obj) == 6):
        raise ValueError("PKL 必须是 6-tuple: (rotation_list, acc_list, ts_list, user_ids, labels, files_out)")

    rotation_list, acc_list, ts_list, user_ids, labels, files_out = obj
    n = len(user_ids)
    if not (len(rotation_list) == len(acc_list) == len(ts_list) == len(labels) == len(files_out) == n):
        raise ValueError("6-tuple 内部长度不一致，请检查导出过程。")

    rows = []
    for rot, acc, ts, uid, y, fn in zip(rotation_list, acc_list, ts_list, user_ids, labels, files_out):
        uid = str(uid).strip()
        if not uid:
            continue
        acc = np.asarray(acc, dtype=np.float32)
        rot = np.asarray(rot, dtype=np.float32)
        if acc.ndim != 2 or rot.ndim != 2:
            continue
        if acc.shape[1] != 3 or rot.shape[1] != 3:
            continue
        T = min(acc.shape[0], rot.shape[0])
        if T < 2:
            continue
        rows.append(
            {
                "healthCode": uid,
                "label": int(y),
                "task": task_name,
                "acc": acc[:T],
                "rot": rot[:T],
                "ts": ts,
                "file": fn,
            }
        )

    del obj, rotation_list, acc_list, ts_list, user_ids, labels, files_out
    gc.collect()

    df = pd.DataFrame(rows).reset_index(drop=True)
    print(f"[PKL] Loaded samples: {len(df)} | users: {df['healthCode'].nunique() if len(df) else 0}")
    if len(df):
        print("[PKL] Label counts:\n", df["label"].value_counts())
    return df


# =========================
# Feature select
# =========================
def build_features(acc: np.ndarray, gyro: np.ndarray, mode: str = "both") -> np.ndarray:
    acc = np.asarray(acc, dtype=np.float32)
    gyro = np.asarray(gyro, dtype=np.float32)
    mode = (mode or "both").lower()
    if mode == "acc":
        return acc.astype(np.float32)  # (T,3)
    if mode == "gyro":
        return gyro.astype(np.float32)  # (T,3)
    if mode == "both":
        return np.concatenate([acc, gyro], axis=1).astype(np.float32)  # (T,6)
    raise ValueError(f"Unknown sensor_mode: {mode}")


# =========================
# Center crop (NO pad)
# =========================
def center_crop_np(x: np.ndarray, target_len: int) -> np.ndarray:
    T = int(x.shape[0])
    if target_len <= 0 or target_len == T:
        return x
    if target_len > T:
        raise ValueError(f"target_len({target_len}) > seq_len({T})")
    start = (T - target_len) // 2
    return x[start : start + target_len, :]


# =========================
# Z-norm (per-sample, per-channel)
# =========================
def z_norm_per_sample_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    x: (T,C)
    ◦ mean/std 在 dim=0 上做 => 按通道（C=6 or 3）标准化

    """
    x = x.float()
    mu = x.mean(dim=0, keepdim=True)                          # (1,C)
    sd = x.std(dim=0, keepdim=True, unbiased=False) + eps     # (1,C)
    return (x - mu) / sd


# =========================
# PD augmentation (only label==1)
# =========================
class PDAugment:
    def __init__(
        self,
        p: float = 0.9,
        amp_scale_range=(0.55, 0.9),
        warp_prob: float = 0.7,
        warp_segments: int = 3,
        warp_range=(0.7, 1.3),
        freeze_prob: float = 0.6,
        freeze_max_events: int = 2,
        freeze_len_range=(20, 120),
        freeze_scale_range=(0.02, 0.15),
        noise_std: float = 0.01,
        bias_std: float = 0.005,
    ):
        self.p = float(p)
        self.amp_scale_range = amp_scale_range

        self.warp_prob = float(warp_prob)
        self.warp_segments = int(warp_segments)
        self.warp_range = warp_range

        self.freeze_prob = float(freeze_prob)
        self.freeze_max_events = int(freeze_max_events)
        self.freeze_len_range = freeze_len_range
        self.freeze_scale_range = freeze_scale_range

        self.noise_std = float(noise_std)
        self.bias_std = float(bias_std)

    def _piecewise_timewarp(self, x: np.ndarray) -> np.ndarray:
        T, C = x.shape
        if T < 10:
            return x
        segs = self.warp_segments
        cut = np.linspace(0, T, segs + 1).astype(int)
        out = []
        for i in range(segs):
            a, b = cut[i], cut[i + 1]
            if b <= a + 2:
                out.append(x[a:b])
                continue
            seg = x[a:b]
            r = np.random.uniform(self.warp_range[0], self.warp_range[1])
            new_len = max(2, int(round((b - a) * r)))
            t_old = np.linspace(0, 1, b - a)
            t_new = np.linspace(0, 1, new_len)
            seg_new = np.stack([np.interp(t_new, t_old, seg[:, c]) for c in range(C)], axis=1)
            out.append(seg_new.astype(np.float32))
        y = np.concatenate(out, axis=0)
        return y.astype(np.float32)

    def _insert_freeze(self, x: np.ndarray) -> np.ndarray:
        T, C = x.shape
        if T < 50:
            return x
        k = np.random.randint(1, self.freeze_max_events + 1)
        y = x.copy()
        for _ in range(k):
            L = np.random.randint(self.freeze_len_range[0], self.freeze_len_range[1] + 1)
            if L >= T - 2:
                continue
            s = np.random.randint(0, T - L)
            scale = np.random.uniform(self.freeze_scale_range[0], self.freeze_scale_range[1])
            y[s : s + L] = y[s : s + L] * scale
        return y.astype(np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if np.random.rand() > self.p:
            return x.astype(np.float32)

        y = x.astype(np.float32)

        a = np.random.uniform(self.amp_scale_range[0], self.amp_scale_range[1])
        y = y * a

        if np.random.rand() < self.warp_prob:
            y = self._piecewise_timewarp(y)

        if np.random.rand() < self.freeze_prob:
            y = self._insert_freeze(y)

        if self.bias_std > 0:
            bias = np.random.randn(1, y.shape[1]).astype(np.float32) * self.bias_std
            y = y + bias
        if self.noise_std > 0:
            y = y + np.random.randn(*y.shape).astype(np.float32) * self.noise_std

        return y.astype(np.float32)


# =========================
# Dataset
# =========================
class IMUDataset(Dataset):
    """
    关键：这里完成所有预处理
      1) 合并特征 (acc/gyro/both)
      2) (train only & label==1) PD augment
      3) center crop 到 max_frames（去首尾）
      4) per-sample per-channel z-norm
    DataLoader collate 只负责 stack
    """
    def __init__(self, df_all: pd.DataFrame, indices: np.ndarray, args, is_train: bool):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.args = args
        self.is_train = bool(is_train)

        self.acc_list = df_all["acc"].tolist()
        self.gyr_list = df_all["rot"].tolist()
        self.y_all = df_all["label"].astype(int).to_numpy()
        self.uid_all = df_all["healthCode"].astype(str).tolist()

        self.pd_aug = PDAugment(
            p=args.pd_aug_p,
            amp_scale_range=(args.pd_amp_min, args.pd_amp_max),
            warp_prob=args.pd_warp_p,
            warp_segments=args.pd_warp_segments,
            warp_range=(args.pd_warp_min, args.pd_warp_max),
            freeze_prob=args.pd_freeze_p,
            freeze_max_events=args.pd_freeze_events,
            freeze_len_range=(args.pd_freeze_len_min, args.pd_freeze_len_max),
            freeze_scale_range=(args.pd_freeze_scale_min, args.pd_freeze_scale_max),
            noise_std=args.pd_noise_std,
            bias_std=args.pd_bias_std,
        ) if self.is_train else None

    def __len__(self):
        return int(self.indices.shape[0])

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        y = int(self.y_all[idx])
        uid = self.uid_all[idx]

        acc = self.acc_list[idx]
        gyr = self.gyr_list[idx]
        T = min(int(acc.shape[0]), int(gyr.shape[0]))
        acc = acc[:T]
        gyr = gyr[:T]

        x = build_features(acc, gyr, mode=self.args.sensor_mode)  # (T,C)

        # train only, PD only
        if self.is_train and y == 1 and (self.pd_aug is not None):
            x = self.pd_aug(x)

        # center crop (去首尾)
        x = center_crop_np(x, self.args.max_frames)               # (max_frames,C)

        # to torch + z-norm per channel
        xt = torch.from_numpy(x.astype(np.float32))               # (T,C)
        xt = z_norm_per_sample_torch(xt, eps=1e-6)                # (T,C)

        return xt, torch.tensor(y, dtype=torch.long), uid


def collate_stack_only(batch):
    xs, ys, uids = zip(*batch)
    x_out = torch.stack(xs, 0)  # (B,T,C)
    y_out = torch.stack(ys, 0)  # (B,)
    return x_out, y_out, list(uids)


# =========================
# Metrics
# =========================
def sklearn_metrics_from_probs(y_true: np.ndarray, prob_pos: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(int).reshape(-1)
    prob_pos = prob_pos.astype(float).reshape(-1)
    y_pred = (prob_pos >= 0.5).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    pre = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, prob_pos))
    except Exception:
        auc = 0.5
    return {"acc": acc, "precision": pre, "recall": rec, "f1": f1, "auc": auc}


@torch.no_grad()
def eval_one_epoch_tfstyle(model, loader, criterion, device, *, agg_mode: str = "max"):
    """
    完全复刻你 TF 的 append 写法：
      individual_predictions[uid] 持续更新（max/mean）
      每条样本都 append：
         true_labels.append(individual_label)
         highest_predictions.append(individual_predictions[uid] 或当前 mean)
    """
    model.eval()
    total_loss = 0.0
    n = 0

    agg_mode = (agg_mode or "max").lower()

    # uid -> float (max) 或 (sum,count) (mean)
    individual_predictions = {}

    true_labels = []
    highest_predictions = []

    for x, y, uids in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logit = model(x)  # (B,)
        loss = criterion(logit, y.float())

        total_loss += float(loss.item()) * x.size(0)
        n += int(x.size(0))

        prob = torch.sigmoid(logit).detach().cpu().numpy().reshape(-1)
        y_cpu = y.detach().cpu().numpy().astype(int).reshape(-1)

        for uid, individual_label, p in zip(uids, y_cpu, prob):
            uid = str(uid)
            p = float(p)
            individual_label = int(individual_label)

            if agg_mode == "none":
                cur_score = p

            elif agg_mode == "max":
                if uid in individual_predictions:
                    if p > float(individual_predictions[uid]):
                        individual_predictions[uid] = p
                else:
                    individual_predictions[uid] = p
                cur_score = float(individual_predictions[uid])

            elif agg_mode == "mean":
                if uid in individual_predictions:
                    s, c = individual_predictions[uid]
                    s += p
                    c += 1
                    individual_predictions[uid] = (s, c)
                else:
                    individual_predictions[uid] = (p, 1)
                s, c = individual_predictions[uid]
                cur_score = float(s / max(c, 1))

            else:
                raise ValueError("agg_mode must be one of: none/max/mean")

            true_labels.append(individual_label)
            highest_predictions.append(cur_score)

    true_labels = np.asarray(true_labels, dtype=int)
    highest_predictions = np.asarray(highest_predictions, dtype=float)

    m = sklearn_metrics_from_probs(true_labels, highest_predictions) if true_labels.size else \
        {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "auc": 0.5}
    m["loss"] = total_loss / max(n, 1)

    # sensitivity & fnr（按 TF confusion_matrix）
    if true_labels.size and len(np.unique(true_labels)) == 2:
        tn, fp, fn, tp = confusion_matrix(true_labels, (highest_predictions >= 0.5).astype(int)).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    else:
        sens, fnr = 0.0, 0.0
    m["sensitivity"] = float(sens)
    m["fnr"] = float(fnr)

    return m


# =========================
# Folds
# =========================
def make_user_stratified_folds_indices(df: pd.DataFrame, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    df = df.reset_index(drop=True)

    def user_label(x: pd.Series) -> int:
        vc = x.value_counts()
        if len(vc) == 0:
            return 0
        if len(vc) == 1:
            return int(vc.index[0])
        if vc.iloc[0] == vc.iloc[1]:
            return int(x.mean() >= 0.5)
        return int(vc.idxmax())

    user_labels = df.groupby("healthCode")["label"].apply(user_label).reset_index()
    users = user_labels["healthCode"].astype(str).tolist()
    y = user_labels["label"].astype(int).to_numpy()

    user_to_indices: Dict[str, np.ndarray] = {}
    for u, g in df.groupby("healthCode").groups.items():
        user_to_indices[str(u)] = np.asarray(list(g), dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    folds0 = np.array_split(idx0, n_splits)
    folds1 = np.array_split(idx1, n_splits)

    out = []
    all_user_idx = np.arange(len(users), dtype=np.int64)
    for k in range(n_splits):
        val_u_idx = np.concatenate([folds0[k], folds1[k]]) if (len(folds0[k]) + len(folds1[k])) else np.array([], dtype=np.int64)
        train_u_idx = np.setdiff1d(all_user_idx, val_u_idx)

        train_users = [users[i] for i in train_u_idx]
        val_users = [users[i] for i in val_u_idx]

        train_idx = np.concatenate([user_to_indices[u] for u in train_users]) if len(train_users) else np.array([], dtype=np.int64)
        val_idx = np.concatenate([user_to_indices[u] for u in val_users]) if len(val_users) else np.array([], dtype=np.int64)
        out.append((train_idx, val_idx))
    return out


def make_random_stratified_folds_indices(df: pd.DataFrame, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    df = df.reset_index(drop=True)
    y = df["label"].astype(int).to_numpy()
    idx_all = np.arange(len(df), dtype=np.int64)
    rng = np.random.default_rng(seed)

    idx0 = idx_all[y == 0]
    idx1 = idx_all[y == 1]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    folds0 = np.array_split(idx0, n_splits)
    folds1 = np.array_split(idx1, n_splits)

    out = []
    for k in range(n_splits):
        val_idx = np.concatenate([folds0[k], folds1[k]]) if (len(folds0[k]) + len(folds1[k])) else np.array([], dtype=np.int64)
        train_idx = np.setdiff1d(idx_all, val_idx)
        out.append((train_idx, val_idx))
    return out


def make_folds_indices(df: pd.DataFrame, split_mode: str, k_folds: int, seed: int):
    if split_mode == "user":
        return make_user_stratified_folds_indices(df, k_folds, seed)
    if split_mode == "random":
        return make_random_stratified_folds_indices(df, k_folds, seed)
    raise ValueError("split_mode must be user or random")


# =========================
# Optimizer
# =========================
def make_optimizer(name: str, params, lr: float, weight_decay: float):
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


# =========================
# Model builder
# =========================
def build_model(args) -> nn.Module:
    cfg = Config(
        in_ch=6 if args.sensor_mode == "both" else 3,num_classes=1,)
    return TFFormer_Light(cfg)


# =========================
# Train
# =========================
def train_one_epoch(model, loader, optimizer, criterion, device, amp: bool):
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0

    scaler = torch.amp.GradScaler("cuda") if (amp and device.type == "cuda") else None

    for x, y, _uids in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                logit = model(x)
                loss = criterion(logit, y.float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logit = model(x)
            loss = criterion(logit, y.float())
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        with torch.no_grad():
            pred = (torch.sigmoid(logit) >= 0.5).long()
            correct += int((pred == y).sum().item())
            n += int(y.numel())

    return {"loss": total_loss / max(n, 1), "acc": correct / max(n, 1)}


# =========================
# Saving paths
# =========================
def point_paths(save_dir: str, cfg_str: str) -> Tuple[str, str, str, str]:
    point_folder = safe_folder_name(cfg_str)
    point_dir = os.path.join(save_dir, point_folder)
    fold_csv = os.path.join(point_dir, "fold_metrics.csv")
    done_flag = os.path.join(point_dir, "DONE")
    grid_cfg_json = os.path.join(point_dir, "grid_cfg.json")
    return point_dir, fold_csv, done_flag, grid_cfg_json


def fold_result_json(point_dir: str, fold_id: int) -> str:
    return os.path.join(point_dir, f"fold{fold_id}_best.json")


def fold_best_pt(point_dir: str, fold_id: int) -> str:
    return os.path.join(point_dir, f"fold{fold_id}_best.pt")


def fold_done(point_dir: str, fold_id: int) -> bool:
    return os.path.exists(fold_result_json(point_dir, fold_id))


def load_existing_fold_csv(fold_csv: str) -> pd.DataFrame:
    cols = ["fold", "ACC", "F1", "Rec", "AUC", "Pre", "Sens", "FNR"]
    if not os.path.exists(fold_csv):
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(fold_csv)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df[cols]
    except Exception:
        return pd.DataFrame(columns=cols)


def update_fold_csv(fold_csv: str, fold_id: int, m: Dict[str, float]):
    df = load_existing_fold_csv(fold_csv)
    if len(df) > 0:
        df = df[df["fold"].astype(int) != int(fold_id)]

    row = {
        "fold": int(fold_id),
        "ACC": float(m.get("acc", 0.0)),
        "F1": float(m.get("f1", 0.0)),
        "Rec": float(m.get("recall", 0.0)),
        "AUC": float(m.get("auc", 0.5)),
        "Pre": float(m.get("precision", 0.0)),
        "Sens": float(m.get("sensitivity", 0.0)),
        "FNR": float(m.get("fnr", 0.0)),
    }
    df2 = pd.concat([df, pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row])
    df2 = df2.sort_values("fold").reset_index(drop=True)
    ensure_dir(os.path.dirname(fold_csv))
    df2.to_csv(fold_csv, index=False, encoding="utf-8-sig")


def mean_metrics_from_fold_csv(fold_csv: str) -> Dict[str, float]:
    df = load_existing_fold_csv(fold_csv)
    out = {}
    for col in ["ACC", "F1", "Rec", "AUC", "Pre", "Sens", "FNR"]:
        out[col] = float(np.nanmean(df[col].to_numpy(dtype=np.float64))) if len(df) else float("nan")
    return out


def load_grid_results(csv_path: str) -> pd.DataFrame:
    cols = ["网格配置", "ACC", "F1", "Rec", "AUC", "Pre", "Sens", "FNR"]
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(csv_path)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df[cols]
    except Exception:
        return pd.DataFrame(columns=cols)


def save_grid_results(csv_path: str, df: pd.DataFrame):
    ensure_dir(os.path.dirname(csv_path))
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")


def upsert_grid_row(grid_df: pd.DataFrame, cfg_str: str, mean_m: Dict[str, float]) -> pd.DataFrame:
    if len(grid_df) > 0:
        grid_df = grid_df[grid_df["网格配置"] != cfg_str]
    row = {
        "网格配置": cfg_str,
        "ACC": float(mean_m["ACC"]),
        "F1": float(mean_m["F1"]),
        "Rec": float(mean_m["Rec"]),
        "AUC": float(mean_m["AUC"]),
        "Pre": float(mean_m["Pre"]),
        "Sens": float(mean_m.get("Sens", 0.0)),
        "FNR": float(mean_m.get("FNR", 0.0)),
    }
    out = pd.concat([grid_df, pd.DataFrame([row])], ignore_index=True) if len(grid_df) else pd.DataFrame([row])
    out = out.sort_values("AUC", ascending=False).reset_index(drop=True)
    return out


# =========================
# One fold
# =========================
def run_one_fold(
    args,
    df_all: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    fold_id: int,
    *,
    lr: float,
    bs: int,
    opt: str,
    wd: float,
    point_dir: str,
) -> Dict[str, float]:

    if args.resume and fold_done(point_dir, fold_id):
        with open(fold_result_json(point_dir, fold_id), "r", encoding="utf-8") as f:
            r = json.load(f)
        return r["best_metrics"]

    device = torch.device(args.device)
    pin_memory = (device.type == "cuda")

    train_ds = IMUDataset(df_all, train_idx, args, is_train=True)
    val_ds = IMUDataset(df_all, val_idx, args, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=collate_stack_only,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=collate_stack_only,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    model = build_model(args).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = make_optimizer(opt, model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.rop_factor, patience=args.rop_patience, min_lr=args.min_lr
    )

    best_auc = -1.0
    best_state = None
    best_epoch = 0
    best_metrics_full = None

    print(
        f"\n[Fold {fold_id}] start | lr={lr:g} bs={bs} opt={opt} wd={wd:g} "
        f"| train={len(train_idx)} val={len(val_idx)} device={device.type} agg_mode={args.agg_mode}"
    )

    for ep in range(1, args.epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, amp=bool(args.amp))
        va = eval_one_epoch_tfstyle(model, val_loader, criterion, device, agg_mode=args.agg_mode)
        scheduler.step(va["loss"])

        cur_auc = float(va.get("auc", 0.5))
        if cur_auc > best_auc:
            best_auc = cur_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            best_metrics_full = dict(va)

        lr_now = optimizer.param_groups[0]["lr"]
        flag = " *" if ep == best_epoch else ""
        print(
            f"[Fold {fold_id}] ep={ep:03d} lr={lr_now:.1e} tr_loss={tr['loss']:.4f} tr_acc={tr['acc']:.3f} "
            f"| va {fmt_metrics(va)}{flag}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    if best_metrics_full is None:
        best_metrics_full = {
            "acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "auc": 0.5,
            "sensitivity": 0.0, "fnr": 0.0, "loss": 0.0
        }

    torch.save(model.state_dict(), fold_best_pt(point_dir, fold_id))

    best_metrics_saved = {k: float(v) for k, v in best_metrics_full.items() if k != "loss"}
    result = {
        "fold": int(fold_id),
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics_saved,
        "hyper": {"lr": float(lr), "bs": int(bs), "opt": str(opt), "wd": float(wd)},
        "data": {"sensor_mode": args.sensor_mode, "agg_mode": args.agg_mode, "max_frames": int(args.max_frames)},
    }
    atomic_write_json(fold_result_json(point_dir, fold_id), result)

    del train_loader, val_loader, train_ds, val_ds, model, optimizer, criterion, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_metrics_saved


# =========================
# Grid
# =========================
def run_grid(args, df_all: pd.DataFrame):
    ensure_dir(args.save_dir)
    grid_csv = os.path.join(args.save_dir, "grid_results.csv")
    grid_df = load_grid_results(grid_csv)

    folds = make_folds_indices(df_all, args.split_mode, args.k_folds, args.seed)
    combos = list(product(GRID["lr"], GRID["batch_size"], GRID["optimizer"], GRID["weight_decay"]))
    pbar = tqdm(combos, desc="Grid", total=len(combos), ncols=120)

    for (lr, bs, opt, wd) in pbar:
        cfg_str = f"lr={lr:g} bs={bs} opt={opt} wd={wd:g}"
        point_dir, fold_csv, done_flag, grid_cfg_json = point_paths(args.save_dir, cfg_str)
        ensure_dir(point_dir)

        if not os.path.exists(grid_cfg_json):
            atomic_write_json(grid_cfg_json, {"cfg_str": cfg_str, "args": vars(args)})

        if args.resume and os.path.exists(done_flag):
            mean_m = mean_metrics_from_fold_csv(fold_csv)
            grid_df = upsert_grid_row(grid_df, cfg_str, mean_m)
            save_grid_results(grid_csv, grid_df)
            pbar.set_postfix({"skip": "done", "AUC": f"{mean_m['AUC']:.3f}", "F1": f"{mean_m['F1']:.3f}"})
            continue

        print(f"\n========== GRID POINT: {cfg_str} ==========")
        for fold_id, (train_idx, val_idx) in enumerate(folds, 1):
            m = run_one_fold(
                args, df_all, train_idx, val_idx, fold_id,
                lr=lr, bs=bs, opt=opt, wd=wd,
                point_dir=point_dir
            )
            update_fold_csv(fold_csv, fold_id, m)

        atomic_write_text(done_flag, "done\n")
        mean_m = mean_metrics_from_fold_csv(fold_csv)
        grid_df = upsert_grid_row(grid_df, cfg_str, mean_m)
        save_grid_results(grid_csv, grid_df)

        pbar.set_postfix({"AUC": f"{mean_m['AUC']:.3f}", "F1": f"{mean_m['F1']:.3f}"})


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pkl_path", type=str, default="early_HC(Rest).pkl")
    parser.add_argument("--save_dir", type=str, default="./runs_grid(L_7_Rest)")
    parser.add_argument("--split_mode", type=str, default="user", choices=["user", "random"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)

    # training
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", type=int, default=1)

    # input
    parser.add_argument("--max_frames", type=int, default=1600, help="从 2500 中裁剪中间这段长度")
    parser.add_argument("--sensor_mode", type=str, default="acc", choices=["acc", "gyro", "both"])
    parser.add_argument("--agg_mode", type=str, default="max", choices=["none", "max", "mean"])

    # scheduler
    parser.add_argument("--rop_factor", type=float, default=0.5)
    parser.add_argument("--rop_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)

    # PD aug params
    parser.add_argument("--pd_aug_p", type=float, default=0.9)
    parser.add_argument("--pd_amp_min", type=float, default=0.55)
    parser.add_argument("--pd_amp_max", type=float, default=0.90)

    parser.add_argument("--pd_warp_p", type=float, default=0.7)
    parser.add_argument("--pd_warp_segments", type=int, default=3)
    parser.add_argument("--pd_warp_min", type=float, default=0.7)
    parser.add_argument("--pd_warp_max", type=float, default=1.3)

    parser.add_argument("--pd_freeze_p", type=float, default=0.6)
    parser.add_argument("--pd_freeze_events", type=int, default=2)
    parser.add_argument("--pd_freeze_len_min", type=int, default=20)
    parser.add_argument("--pd_freeze_len_max", type=int, default=120)
    parser.add_argument("--pd_freeze_scale_min", type=float, default=0.02)
    parser.add_argument("--pd_freeze_scale_max", type=float, default=0.15)

    parser.add_argument("--pd_noise_std", type=float, default=0.01)
    parser.add_argument("--pd_bias_std", type=float, default=0.005)

    # resume
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--resume", dest="resume", action="store_true")
    g.add_argument("--no_resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)

    args = parser.parse_args()
    args.amp = bool(int(args.amp))

    seed_everything(args.seed)
    ensure_dir(args.save_dir)

    df = build_df_from_task_pkl(args.pkl_path)
    if len(df) == 0:
        raise RuntimeError("df 为空：请检查 pkl_path。")

    lens = df["acc"].apply(lambda a: int(np.asarray(a).shape[0]))
    print("\n==================== DATA SUMMARY ====================")
    print("Task:", df["task"].iloc[0] if "task" in df.columns and len(df) else "Task")
    print("Total samples:", len(df))
    print("Label counts:\n", df["label"].value_counts())
    print("Unique users:", df["healthCode"].nunique())
    print("Seq len min=%d max=%d | unique=%d" % (int(lens.min()), int(lens.max()), int(lens.nunique())))
    print("max_frames (center crop):", args.max_frames)
    print("sensor_mode:", args.sensor_mode, "| agg_mode:", args.agg_mode)
    print("======================================================\n")

    if int(lens.min()) < int(args.max_frames):
        raise RuntimeError(f"min sequence length {int(lens.min())} < max_frames {int(args.max_frames)}")

    run_grid(args, df)


if __name__ == "__main__":
    main()