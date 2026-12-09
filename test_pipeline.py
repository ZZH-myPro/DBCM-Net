import json
import pickle
import io
import csv
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from augment import time_scale, random_rotation, local_shift, DualBranchAug, AugmentConfig
from model import ModelConfig, DualBranchEnsembleNet, FeatureFusion1D, ECA1D, head_classification_loss
from ensemble import StagedEnsemble, entropy_weighted_fusion
from predict import build_prediction_parser, main as prediction_main, predict_saved, load_model_config
from grid_search import build_grid_parser, main as grid_main
from train import (load_data, subject_folds, AccLocDataset, build_parser,
                   run_kfold_once, fit_fold, evaluate_model, make_loader,
                   fit_meta_stage, early_stopping_split, score_records,
                   aggregate_record_probabilities, optimize_threshold, record_identity_digest)


TRAIN_VALUES = {
    "--data_pickle": "data.npz", "--subject_ids_file": "embedded", "--id_column": "subject_id",
    "--subject_aggregation": "mean", "--output_root": "test-output", "--kfold": "5",
    "--epochs": "70", "--validation_fraction": "0.2", "--early_stopping_patience": "10",
    "--early_stopping_min_delta": "0.0001", "--min_lr": "0.000001", "--batch_size": "32",
    "--lr": "0.001", "--optimizer": "adamw", "--weight_decay": "0.001",
    "--acc_seq_len": "1800", "--loc_seq_len": "260", "--modality": "both",
    "--ensemble": "combined", "--aug_p_time": "0.5",
    "--aug_p_rotation": "0.5", "--aug_p_shift": "0.3", "--aug_shift_max": "0.3",
    "--threshold": "auto", "--seed": "42", "--num_workers": "0", "--device": "cpu",
    "--torch_threads": "1",
}
TRAIN_SWITCHES = [
    ("--aug", "--no_aug"), ("--balanced_sampling", "--no_balanced_sampling"),
    ("--reject_short_acc", "--allow_short_acc"), ("--no_progress", "--progress"),
]


def explicit_training_arguments(extra=()):
    arguments = [item for key, value in TRAIN_VALUES.items() for item in (key, value)]
    arguments += [options[0] for options in TRAIN_SWITCHES if not set(options).intersection(extra)]
    return arguments + list(extra)


def parse_test_args(extra=()):
    return build_parser().parse_args(explicit_training_arguments(extra))


def synthetic_dataset(path, include_ids=True):
    rng = np.random.RandomState(13)
    groups = np.repeat(["person_{:02d}".format(i) for i in range(16)], 2)
    labels = np.repeat(np.arange(16) % 2, 2)
    data = dict(acc=rng.randn(32, 64, 3).astype("float32"),
                loc=rng.randn(32, 20, 2).astype("float32"), labels=labels)
    if include_ids:
        data["subject_ids"] = groups
    np.savez(path, **data)
    return groups


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_time_scaling_matches_equation_and_direction(self):
        x = torch.arange(10, dtype=torch.float32)[:, None]
        torch.testing.assert_close(time_scale(x, 1), x)
        self.assertEqual(time_scale(x, .8)[4].item(), 5)
        self.assertEqual(len(time_scale(x, .8)), 8)
        self.assertEqual(time_scale(x, .8)[-1].item(), 8.75)
        self.assertEqual(len(time_scale(x, 1.2)), len(x))
        self.assertAlmostEqual(time_scale(x, 1.2)[6].item(), 5, places=5)

    def test_training_augmentation_precedes_normalization_and_padding(self):
        x = np.arange(10, dtype=np.float32)[:, None]
        data = {"acc": [np.tile(x + 10, (1, 3))], "loc": [np.tile(x + 100, (1, 2))],
                "labels": [0]}

        def shorten(acc, loc):
            self.assertEqual(acc[0, 0].item(), 10)
            self.assertEqual(loc[0, 0].item(), 100)
            return time_scale(acc, .8), time_scale(loc, .8)

        sample = AccLocDataset(data, [0], ModelConfig(acc_seq_len=10, loc_seq_len=10),
                               transform=shorten)[0]
        for name in ("acc", "loc"):
            valid = sample[name + "_valid"]
            self.assertEqual(valid.tolist(), [True] * 8 + [False] * 2)
            torch.testing.assert_close(sample[name][:, ~valid], torch.zeros_like(sample[name][:, ~valid]))
            channel_means = sample[name][:, valid].mean(-1)
            torch.testing.assert_close(channel_means, torch.zeros_like(channel_means), atol=1e-6, rtol=0)

    def test_training_sampler_balances_classes_and_subjects_within_each_class(self):
        groups = np.array(["hc1", "hc1", "hc1", "hc2", "pd1", "pd1"])
        labels = np.array([0, 0, 0, 0, 1, 1])
        indices = np.array([5, 0, 2, 4, 3, 1])
        args = parse_test_args(["--no_aug"])
        data = {"labels": labels, "subject_ids": groups}
        loader = make_loader(data, indices, ModelConfig(), args, training=True)
        weights = loader.sampler.weights.numpy()
        self.assertEqual(len(loader.sampler), len(indices))
        for label in (0, 1):
            self.assertAlmostEqual(weights[labels[indices] == label].sum(), 1)
        for subject, mass in (("hc1", .5), ("hc2", .5), ("pd1", 1.0)):
            self.assertAlmostEqual(weights[groups[indices] == subject].sum(), mass)
        loader = make_loader(data, indices, ModelConfig(), args)
        self.assertEqual(list(loader.sampler), list(range(len(indices))))

    def test_rotation_and_local_shift_preserve_their_invariants(self):
        rotation = random_rotation()
        torch.testing.assert_close(rotation.T @ rotation, torch.eye(3), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(torch.det(rotation).item(), 1, places=5)
        x = torch.randn(12, 3)
        torch.testing.assert_close(x.norm(dim=1), (x @ rotation.T).norm(dim=1))
        for _ in range(32):
            rotation = random_rotation()
            self.assertLessEqual(abs(torch.asin(-rotation[2, 0]).item()), np.pi / 18 + 1e-6)
            self.assertLessEqual(abs(torch.atan2(rotation[2, 1], rotation[2, 2]).item()), np.pi / 18 + 1e-6)
        loc = torch.randn(12, 2)
        delta = torch.tensor([.2, -.3])
        shifted = local_shift(loc, 3, 7, delta)
        torch.testing.assert_close(shifted[:3], loc[:3])
        torch.testing.assert_close(shifted[7:], loc[7:])
        torch.testing.assert_close(shifted[3:7] - loc[3:7], delta.expand(4, -1))
        before = loc.clone()
        DualBranchAug(AugmentConfig(p_time=1, p_rotation=1, p_shift=1))(x, loc)
        torch.testing.assert_close(loc, before)

    def test_latent_features_are_18d_and_mean_averages_binary_probabilities(self):
        cfg = ModelConfig(acc_seq_len=48, loc_seq_len=24, ensemble="mean")
        model = DualBranchEnsembleNet(cfg).eval()
        self.assertEqual(model.meta_input_dim, 18)
        out = model(torch.randn(2, 3, 48), torch.randn(2, 2, 24))
        self.assertEqual(out["head_features"].shape, (2, 3, 6))
        torch.testing.assert_close(out["meta_features"], out["head_features"].flatten(1))
        self.assertEqual(out["head_probabilities"].shape, (2, 3, 2))
        expected = torch.stack([x.softmax(-1) for x in out["head_logits"]], dim=1).mean(1)
        torch.testing.assert_close(out["mean_probabilities"], expected)
        self.assertFalse(any("meta" in key for key in model.state_dict()))
        with self.assertRaisesRegex(ValueError, "two classes"):
            DualBranchEnsembleNet(ModelConfig(num_classes=6))
        self.assertFalse(hasattr(cfg, "attention"))
        self.assertIsNotNone(model.acc_from_loc)
        self.assertIsNotNone(model.loc_from_acc)
        for branch in (model.acc_branch, model.loc_branch):
            self.assertIsNotNone(branch.fusion.branch_gate)
            self.assertIsInstance(branch.fusion.eca, ECA1D)
            self.assertFalse(hasattr(branch.fusion, "enabled"))
        for setting in ({"cimf_acc": False}, {"cimf_loc": False}, {"attention": "none"}):
            with self.subTest(setting=setting), self.assertRaises(TypeError):
                ModelConfig(**setting)
        with self.assertRaises(TypeError):
            FeatureFusion1D(48, enabled=False)

    def test_legacy_saved_config_loads_without_restoring_removed_switches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_config.json"
            path.write_text(json.dumps({"cimf_acc": True, "cimf_loc": True,
                                        "attention": "bidirectional", "fusion_dim": 230}))
            cfg = load_model_config(path)
            self.assertEqual(cfg, ModelConfig(fusion_dim=230))
            self.assertTrue(all(name not in vars(cfg) for name in ("cimf_acc", "cimf_loc", "attention")))

    def test_sklearn_meta_probabilities_scaler_and_persistence(self):
        rng = np.random.RandomState(24)
        train_x, test_x = rng.randn(20, 18), rng.randn(5, 18) + 100
        meta = StagedEnsemble().fit(train_x, np.arange(20) % 2)
        scaler = meta.pipeline.named_steps["scaler"]
        logistic = meta.pipeline.named_steps["logistic"]
        self.assertEqual(logistic.C, .05)
        self.assertEqual(logistic.class_weight, "balanced")
        np.testing.assert_allclose(scaler.mean_, train_x.mean(0))
        self.assertEqual(scaler.n_samples_seen_, 20)
        self.assertEqual(meta.parameter_count, 19)
        mean = np.tile([.3, .7], (5, 1))
        paths = meta.predict_paths(test_x, mean)
        expected, weights, _ = entropy_weighted_fusion(paths["mean"], paths["meta"])
        np.testing.assert_allclose(paths["combined"], expected)
        np.testing.assert_allclose(weights.sum(1), 1)
        np.testing.assert_allclose(scaler.mean_, train_x.mean(0))
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "meta.pkl"
            meta.save(file)
            np.testing.assert_allclose(StagedEnsemble.load(file).predict_paths(test_x, mean)["combined"],
                                       paths["combined"])
        with self.assertRaisesRegex(ValueError, "shape"):
            meta.predict_paths(np.zeros((5, 6)), mean)
        with self.assertRaisesRegex(ValueError, "both classes"):
            StagedEnsemble().fit(train_x, np.zeros(20))

    def test_both_and_single_modalities_forward_backward(self):
        acc, loc = torch.randn(2, 3, 48), torch.randn(2, 2, 24)
        for mode in ("both", "acc", "loc"):
            cfg = ModelConfig(acc_seq_len=48, loc_seq_len=24, modality=mode)
            model = DualBranchEnsembleNet(cfg)
            out = model(acc, loc)
            self.assertEqual(tuple(out["mean_probabilities"].shape), (2, 2))
            head_classification_loss(out, torch.tensor([0, 1])).backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            model.eval()
            with torch.no_grad():
                first = model(acc[:1], loc[:1])["mean_probabilities"]
                if mode == "acc":
                    torch.testing.assert_close(first, model(acc[:1], loc[:1] + 100)["mean_probabilities"])
                if mode == "loc":
                    torch.testing.assert_close(first, model(acc[:1] + 100, loc[:1])["mean_probabilities"])
            model.train()
            self.assertTrue(torch.isfinite(model(acc[:1], loc[:1])["mean_probabilities"]).all())

    def test_subject_isolation_ids_and_valid_only_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dataset.npz"
            synthetic_dataset(path)
            with np.load(path) as archive:
                obj = dict(archive)
            obj["user_ids"] = obj.pop("subject_ids")
            pickle_path = Path(temp) / "dataset.pkl"
            with pickle_path.open("wb") as f:
                pickle.dump(obj, f)
            data = load_data(pickle_path)
            np.testing.assert_array_equal(data["subject_ids"], obj["user_ids"])
            tests = []
            for train, test in subject_folds(data["labels"], data["subject_ids"], 4, 42):
                self.assertFalse(set(data["subject_ids"][train]) & set(data["subject_ids"][test]))
                tests.extend(test.tolist())
            self.assertEqual(sorted(tests), list(range(32)))
            ds = AccLocDataset(data, [0], ModelConfig(acc_seq_len=48, loc_seq_len=24))
            sample = ds[0]
            self.assertEqual(sample["loc_valid"].sum().item(), 20)
            self.assertTrue(torch.equal(sample["loc"][:, 20:], torch.zeros(2, 4)))
            torch.testing.assert_close(sample["loc"][:, :20].mean(-1), torch.zeros(2), atol=1e-6, rtol=0)
            torch.testing.assert_close(sample["loc"][:, :20].std(-1, unbiased=False), torch.ones(2))
            original = data["acc"][0][8:56]
            expected = (original - original.mean(0)) / original.std(0)
            np.testing.assert_allclose(sample["acc"].numpy().T, expected, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "only 64 points"):
                AccLocDataset(data, [0], ModelConfig())[0]
            missing = Path(temp) / "no_ids.npz"
            groups = synthetic_dataset(missing, include_ids=False)
            with self.assertRaisesRegex(ValueError, "Real subject IDs"):
                load_data(missing)
            ids_path = Path(temp) / "ids.json"
            ids_path.write_text(json.dumps(groups.tolist()))
            np.testing.assert_array_equal(load_data(missing, ids_path)["subject_ids"], groups)

    def test_fivefold_isolates_early_stopping_and_tests_once_after_fitting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            synthetic_dataset(root / "data.npz")
            args = parse_test_args([
                "--data_pickle", str(root / "data.npz"), "--output_root", str(root / "out"),
                "--epochs", "2", "--batch_size", "4", "--no_progress",
                "--acc_seq_len", "48", "--loc_seq_len", "24", "--device", "cpu", "--torch_threads", "1"])
            console = io.StringIO()
            with redirect_stdout(console), patch("train.fit_fold", wraps=fit_fold) as fit, \
                    patch("train.evaluate_model", wraps=evaluate_model) as validate, \
                    patch("train.optimize_threshold", wraps=optimize_threshold) as choose_threshold:
                result = run_kfold_once(args)
            self.assertEqual(len(result["folds"]), 5)
            self.assertEqual(fit.call_count, 5)
            self.assertEqual(validate.call_count, 25)
            self.assertEqual(choose_threshold.call_count, 5)
            with (root / "out" / "subject_predictions.csv").open() as stream:
                subjects = list(csv.DictReader(stream))
            with (root / "out" / "record_predictions.csv").open() as stream:
                records = list(csv.DictReader(stream))
            by_subject = {row["subject_id"]: row for row in subjects}
            data = load_data(root / "data.npz")
            self.assertEqual(sorted(int(row["record_index"]) for row in records), list(range(32)))
            held_out = []
            for fold in range(1, 6):
                fold_dir = root / "out" / ("fold_{}".format(fold))
                split = json.loads((fold_dir / "split.json").read_text())
                tr, va = [set(split[k + "_subjects"]) for k in ("train", "validation")]
                self.assertFalse(tr & va)
                fit_subjects, stopping_subjects = [set(split[k + "_subjects"])
                                                  for k in ("fit", "early_stopping")]
                self.assertFalse(fit_subjects & stopping_subjects)
                self.assertEqual(fit_subjects | stopping_subjects, tr)
                self.assertEqual(sorted(split["fit_indices"] + split["early_stopping_indices"]),
                                 sorted(split["train_indices"]))
                self.assertEqual(len(tr | va), 16)
                self.assertEqual(sorted(split["train_indices"] + split["validation_indices"]), list(range(32)))
                held_out.extend(split["validation_indices"])
                history = json.loads((fold_dir / "training_history.json").read_text())
                self.assertEqual(history["epochs_trained"], 2)
                self.assertEqual(history["checkpoint"], "top_3_inner_validation_loss_weight_average")
                self.assertEqual(len(history["averaged_checkpoints"]), 2)
                self.assertEqual(history["best_validation_loss"],
                                 min(row["validation_loss"] for row in history["history"]))
                self.assertLess(history["history"][0]["lr"], history["history"][1]["lr"])
                self.assertEqual([r["epoch"] for r in history["history"]], [1, 2])
                np.testing.assert_array_equal(fit.call_args_list[fold - 1].args[1], split["fit_indices"])
                np.testing.assert_array_equal(fit.call_args_list[fold - 1].kwargs["validation_indices"],
                                              split["early_stopping_indices"])
                self.assertEqual(split["label_distribution"]["train"]["records"]["total"], len(split["train_indices"]))
                for call_offset, indices in ((0, split["early_stopping_indices"]),
                                              (1, split["early_stopping_indices"]),
                                              (2, split["fit_indices"]),
                                              (3, split["early_stopping_indices"]), (4, split["validation_indices"])):
                    np.testing.assert_array_equal(
                        validate.call_args_list[5 * (fold - 1) + call_offset].args[1].dataset.indices, indices)
                saved_meta = StagedEnsemble.load(fold_dir / "meta.pkl")
                self.assertEqual(saved_meta.pipeline.named_steps["scaler"].n_samples_seen_, len(split["fit_indices"]))
                recorded = result["folds"][fold - 1]
                threshold, youden = optimize_threshold(*choose_threshold.call_args_list[fold - 1].args)
                self.assertEqual(recorded["threshold"], threshold)
                self.assertEqual(recorded["inner_validation_youden_j"], youden)
                self.assertEqual(recorded["epochs_trained"], history["epochs_trained"])
                self.assertEqual(recorded["best_epoch"], history["best_epoch"])
                self.assertEqual(recorded["meta_fit_records"], len(split["fit_indices"]))
                self.assertEqual(saved_meta.feature_dim, 18)
                self.assertEqual(split["validation_record_identity_sha256"],
                                 record_identity_digest(data, split["validation_indices"]))
                self.assertNotIn("record_metrics", recorded)
                self.assertNotIn("path_record_metrics", recorded)
                fold_records = [row for row in records if int(row["fold"]) == fold]
                with (fold_dir / "record_predictions.csv").open() as stream:
                    self.assertEqual(list(csv.DictReader(stream)), fold_records)
                self.assertEqual(sorted(int(row["record_index"]) for row in fold_records), split["validation_indices"])
                with patch.object(StagedEnsemble, "fit", side_effect=AssertionError("prediction must not fit")):
                    replay_records, replay, replay_threshold = predict_saved(fold_dir, data, args, torch.device("cpu"))
                self.assertEqual(replay_threshold, threshold)
                for row in fold_records:
                    self.assertAlmostEqual(float(row["w_mean"]) + float(row["w_meta"]), 1)
                    self.assertAlmostEqual(float(row["probability_pd"]),
                                           float(row["w_mean"]) * float(row["p_mean"])
                                           + float(row["w_meta"]) * float(row["p_meta"]))
                    i = int(row["record_index"])
                    self.assertEqual(row["record_id"], data["record_ids"][i])
                    self.assertEqual(row["subject_id"], data["subject_ids"][i])
                    self.assertEqual(int(row["label"]), data["labels"][i])
                    self.assertAlmostEqual(float(row["probability_pd"]), replay_records["probabilities"][i], places=6)
                for sid in va:
                    scores = [float(row["probability_pd"]) for row in fold_records if row["subject_id"] == sid]
                    self.assertAlmostEqual(float(by_subject[sid]["probability_pd"]), np.mean(scores), places=14)
                test_mask = np.isin(replay["subject_ids"], list(va))
                np.testing.assert_allclose(replay["probabilities"][test_mask],
                                           [float(by_subject[subject]["probability_pd"])
                                            for subject in replay["subject_ids"][test_mask]], atol=1e-6)
            self.assertEqual(sorted(held_out), list(range(32)))
            self.assertIn("HC(0)=", console.getvalue())
            self.assertIn("PD(1)=", console.getvalue())
            self.assertNotIn("outer test records |", console.getvalue())
            self.assertEqual(console.getvalue().count("outer test subjects |"), 5)
            self.assertFalse(list((root / "out").rglob("validation_predictions.csv")))
            self.assertNotIn("record_metrics", result)
            self.assertEqual(len(subjects), 16)
            self.assertEqual(len(by_subject), 16)
            self.assertTrue(all(row["record_count"] == "2" for row in subjects))
            self.assertTrue(all(int(row["prediction"]) == (float(row["probability_pd"]) >= float(row["threshold"]))
                                for row in subjects))
            config = json.loads((root / "out" / "run_config.json").read_text())
            self.assertTrue(config["has_internal_validation_split"])
            self.assertFalse(config["has_separate_test_set"])
            self.assertEqual(config["split_level"], "subject")
            self.assertEqual(result["split_level"], "subject")

    def test_early_stopping_averages_top_checkpoints_after_linear_warmup(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.npz"
            synthetic_dataset(path)
            data = load_data(path)
            args = parse_test_args([
                "--epochs", "8", "--batch_size", "4", "--no_progress", "--no_aug",
                "--early_stopping_patience", "2", "--early_stopping_min_delta", "0.0001",
                "--min_lr", "0.00001"])
            outer_train, _ = next(subject_folds(data["labels"], data["subject_ids"], 5, 42))
            train, validation = early_stopping_split(data["labels"], data["subject_ids"],
                                                     outer_train, .2, 43)
            losses = iter([1.0, .8, .7, .6, .5, .49995, .7])
            states = []

            def controlled_validation(model, loader, *unused):
                np.testing.assert_array_equal(loader.dataset.indices, validation)
                states.append({key: value.detach().clone() for key, value in model.state_dict().items()})
                return {"loss": next(losses)}

            hyper = dict(lr=.001, batch_size=4, optimizer="adamw", weight_decay=args.weight_decay)
            with redirect_stdout(io.StringIO()), patch("train.evaluate_model", side_effect=controlled_validation):
                model, history = fit_fold(data, train, ModelConfig(acc_seq_len=48, loc_seq_len=24),
                                           args, hyper, torch.device("cpu"), validation_indices=validation)
            self.assertTrue(history["stopped_early"])
            self.assertEqual(history["epochs_trained"], 7)
            self.assertEqual(history["max_epochs"], 8)
            self.assertEqual(history["best_epoch"], 6)
            self.assertEqual(history["best_validation_loss"], .49995)
            self.assertEqual([entry["epoch"] for entry in history["averaged_checkpoints"]], [6, 5, 4])
            self.assertEqual(history["label_smoothing"], .05)
            self.assertEqual(history["hyperparameters"]["weight_decay"], .001)
            for key, value in model.state_dict().items():
                expected = (torch.stack([states[i][key] for i in (5, 4, 3)]).mean(dim=0)
                            if value.is_floating_point() else states[5][key])
                torch.testing.assert_close(value, expected)
            expected = [.001 * i / 5 for i in range(1, 6)]
            expected += [args.min_lr + (.001 - args.min_lr) * (1 + np.cos(np.pi * t / 3)) / 2
                         for t in (1, 2)]
            np.testing.assert_allclose([row["lr"] for row in history["history"]], expected, rtol=1e-10)
            self.assertEqual(history["history"][-1]["epochs_without_improvement"], 2)

    def test_internal_split_keeps_subjects_isolated_and_requires_both_classes(self):
        labels = np.repeat([0, 0, 1, 1], 3)
        groups = np.repeat(["HC1", "HC2", "PD1", "PD2"], 3)
        rows = np.arange(12)
        train, validation = early_stopping_split(labels, groups, rows, .2, 11)
        repeated = early_stopping_split(labels, groups, rows, .2, 11)
        np.testing.assert_array_equal(train, repeated[0])
        np.testing.assert_array_equal(validation, repeated[1])
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(sorted(list(train) + list(validation)), rows.tolist())
        self.assertEqual(set(labels[train]), {0, 1})
        self.assertEqual(set(labels[validation]), {0, 1})
        self.assertFalse(set(groups[train]) & set(groups[validation]))
        with self.assertRaisesRegex(ValueError, "at least two subjects"):
            early_stopping_split([0, 1], ["HC", "PD"], [0, 1], .2, 11)

    def test_meta_fitting_freezes_network_and_uses_training_records_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.npz"
            synthetic_dataset(path)
            data = load_data(path)
            cfg = ModelConfig(acc_seq_len=48, loc_seq_len=24)
            args = parse_test_args(["--no_progress", "--batch_size", "4"])
            model = DualBranchEnsembleNet(cfg).train()
            state = {key: value.clone() for key, value in model.state_dict().items()}
            train, _ = next(subject_folds(data["labels"], data["subject_ids"], 5, 42))
            meta = fit_meta_stage(model, data, train, cfg, args, torch.device("cpu"))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, state[key])
            self.assertFalse(model.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
            rows = evaluate_model(model, make_loader(data, train, cfg, args), torch.device("cpu"), no_progress=True)
            np.testing.assert_allclose(meta.pipeline.named_steps["scaler"].mean_,
                                       rows["meta_features"].mean(0), atol=1e-6)

    def test_subject_folds_are_shuffled_stratified_and_reproducible(self):
        subjects = np.array(["subject_{:02d}".format(i) for i in range(20)])
        subject_labels = np.repeat([0, 1], 10)
        counts = np.arange(1, len(subjects) + 1)
        labels = np.repeat(subject_labels, counts)
        groups = np.repeat(subjects, counts)
        splits = list(subject_folds(labels, groups, 5, 42))
        repeated = list(subject_folds(labels, groups, 5, 42))
        different_seed = list(subject_folds(labels, groups, 5, 43))
        held_out = []
        for (train, test), (same_train, same_test) in zip(splits, repeated):
            np.testing.assert_array_equal(train, same_train)
            np.testing.assert_array_equal(test, same_test)
            self.assertFalse(set(groups[train]) & set(groups[test]))
            np.testing.assert_array_equal(
                np.bincount(subject_labels[np.isin(subjects, groups[test])]), [2, 2])
            held_out.extend(test.tolist())
        self.assertEqual(sorted(held_out), list(range(len(labels))))
        self.assertTrue(any(not np.array_equal(a[1], b[1]) for a, b in zip(splits, different_seed)))
        with self.assertRaisesRegex(ValueError, "distinct subjects"):
            list(subject_folds(np.repeat([0, 1], 10), np.repeat(["HC1", "PD1"], 10), 5, 42))

    def test_grid_selects_per_fold_on_inner_validation_and_tests_only_winners(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            synthetic_dataset(root / "data.npz")
            args = parse_test_args([
                "--data_pickle", str(root / "data.npz"), "--output_root", str(root / "out"),
                "--epochs", "1", "--batch_size", "4", "--no_progress", "--subject_aggregation", "median",
                "--acc_seq_len", "48", "--loc_seq_len", "24", "--device", "cpu", "--torch_threads", "1"])
            candidates = [dict(lr=.001, batch_size=4, optimizer="adam", weight_decay=.0001),
                          dict(lr=.0001, batch_size=4, optimizer="sgd", weight_decay=.0001)]
            console = io.StringIO()
            with redirect_stdout(console), patch("train.evaluate_model", wraps=evaluate_model) as evaluate, \
                    patch("train.aggregate_record_probabilities", wraps=aggregate_record_probabilities) as combine:
                result = run_kfold_once(args, candidates)
            self.assertEqual(combine.call_count, 15)
            self.assertTrue(all(call.args[1] == "median" for call in combine.call_args_list))
            self.assertEqual(result["subject_aggregation_method"], "median")
            self.assertEqual(len(result["folds"]), 5)
            self.assertTrue(result["has_held_out_outer_test_folds"])
            self.assertFalse(result["outer_test_used_for_selection"])
            self.assertEqual(result["split_level"], "subject")
            search = json.loads((root / "out" / "grid_summary.json").read_text())
            selections = json.loads((root / "out" / "best_config.json").read_text())["folds"]
            self.assertEqual(search["validation_fraction"], .2)
            self.assertEqual(len(selections), 5)
            self.assertEqual(evaluate.call_count, 35)
            held_out = []
            for fold, fold_search in enumerate(search["folds"], 1):
                self.assertEqual(fold_search["fold"], fold)
                ranking = fold_search["candidates"]
                self.assertEqual(len(ranking), 2)
                expected = min(ranking, key=lambda row: (-row["inner_validation_metrics"]["auc"],
                                                        row["inner_validation_loss"], row["candidate_id"]))
                selected = result["folds"][fold - 1]
                self.assertEqual(ranking[0], expected)
                self.assertEqual(selected["candidate_id"], expected["candidate_id"])
                self.assertEqual(selections[fold - 1]["candidate_id"], expected["candidate_id"])
                self.assertEqual(selected["hyperparameters"], expected["hyperparameters"])
                self.assertEqual(selected["inner_validation_metrics"], expected["inner_validation_metrics"])
                self.assertEqual(selected["threshold"], expected["threshold"])
                self.assertEqual(selections[fold - 1]["threshold"], expected["threshold"])

                fold_dir = root / "out" / ("fold_{}".format(fold))
                saved = json.loads((fold_dir / "metrics.json").read_text())
                self.assertEqual(saved["subject_aggregation_method"], "median")
                if fold == 1:
                    with patch.object(args, "subject_aggregation", "mean"), \
                            self.assertRaisesRegex(ValueError, "aggregation differs"):
                        predict_saved(fold_dir, load_data(root / "data.npz"), args, torch.device("cpu"))
                    prediction_args = [
                        "predict.py", "--data_pickle", str(root / "data.npz"),
                        "--subject_ids_file", "embedded", "--id_column", "subject_id",
                        "--subject_aggregation", "median", "--fold_dir", str(fold_dir),
                        "--batch_size", "4", "--num_workers", "0", "--device", "cpu",
                        "--torch_threads", "1", "--reject_short_acc", "--no_progress",
                        "--predictions_csv", str(root / "external_subjects.csv"),
                        "--record_predictions_csv", str(root / "external_records.csv")]
                    with patch("sys.argv", prediction_args), redirect_stdout(io.StringIO()):
                        prediction_main()
                    with (root / "external_records.csv").open(newline="") as stream:
                        record_rows = list(csv.DictReader(stream))
                    with (root / "external_subjects.csv").open(newline="") as stream:
                        subject_rows = list(csv.DictReader(stream))
                    self.assertEqual(len(record_rows), 32)
                    self.assertEqual(len(subject_rows), 16)
                    for row in subject_rows:
                        scores = [float(record["probability_pd"]) for record in record_rows
                                  if record["subject_id"] == row["subject_id"]]
                        self.assertAlmostEqual(float(row["probability_pd"]), np.median(scores))
                        self.assertEqual(float(row["threshold"]), saved["threshold"])
                split = json.loads((fold_dir / "split.json").read_text())
                fit_ids = set(split["fit_subjects"])
                inner_ids = set(split["early_stopping_subjects"])
                test_ids = set(split["validation_subjects"])
                self.assertFalse(fit_ids & inner_ids)
                self.assertFalse((fit_ids | inner_ids) & test_ids)
                held_out.extend(split["validation_indices"])
                calls = evaluate.call_args_list[7 * (fold - 1):7 * fold]
                candidate_splits = ["early_stopping_indices", "fit_indices", "early_stopping_indices"]
                for call, split_key in zip(calls, candidate_splits * 2 + ["validation_indices"]):
                    np.testing.assert_array_equal(call.args[1].dataset.indices, split[split_key])
                self.assertIs(calls[-1].args[0], calls[3 * (expected["candidate_id"] - 1) + 2].args[0])
                model = DualBranchEnsembleNet(ModelConfig(**json.loads((fold_dir / "model_config.json").read_text())))
                model.load_state_dict(torch.load(fold_dir / "model.pt", map_location="cpu", weights_only=True))
                meta = StagedEnsemble.load(fold_dir / "meta.pkl")
                self.assertEqual(meta.pipeline.named_steps["scaler"].n_samples_seen_, len(split["fit_indices"]))
                self.assertIn("validation_record_identity_sha256", split)
            self.assertEqual(sorted(held_out), list(range(32)))
            self.assertNotIn("outer test records |", console.getvalue())
            self.assertEqual(console.getvalue().count("inner validation subjects |"), 10)
            for metric, score in result["subject_metrics"].items():
                self.assertAlmostEqual(score["mean"], np.mean([fold["subject_metrics"][metric] for fold in result["folds"]]))
            config = json.loads((root / "out" / "run_config.json").read_text())
            self.assertEqual(config["protocol"], "subject_grouped_kfold_with_single_inner_validation_search")
            report = (root / "out" / "cv_report.txt").read_text()
            self.assertIn("selected its hyperparameters on its own internal validation split", report)
            self.assertTrue((root / "out" / "grid_summary.csv").exists())
            self.assertTrue((root / "out" / "cv_report.json").exists())

    def test_youden_threshold_is_optimized_with_a_deterministic_tie_break(self):
        self.assertEqual(optimize_threshold([0, 0, 1, 1], [.1, .2, .41, .8]), (.41, 1.0))
        self.assertEqual(optimize_threshold([0, 1], [.25, .25]), (.5, 0.0))
        self.assertEqual(optimize_threshold([1, 0], [.3, .9]), (.3, 0.0))
        with self.assertRaisesRegex(ValueError, "both classes"):
            optimize_threshold([1, 1], [.2, .5])

    def test_loading_preserves_the_full_cohort_without_downsampling(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.npz"
            participants = np.array([f"person_{i:04d}" for i in range(1071)])
            counts = 1 + np.arange(len(participants)) % 3
            groups = np.repeat(participants, counts)
            labels = np.repeat(np.r_[np.zeros(846, dtype=int), np.ones(225, dtype=int)], counts)
            np.savez(path, acc=np.ones((len(groups), 3, 3)), loc=np.ones((len(groups), 3, 2)),
                     labels=labels, subject_ids=groups)
            data = load_data(path)
            self.assertEqual(data["cohort"]["original_subjects_per_class"], {"HC": 846, "PD": 225})
            self.assertEqual(data["cohort"]["subjects_per_class"], {"HC": 846, "PD": 225})
            self.assertEqual(data["cohort"]["selection"], "all_loaded_subjects")
            self.assertAlmostEqual(data["cohort"]["pd_subject_fraction"], 225 / 1071)
            self.assertEqual(data["cohort"]["records"], len(groups))
            np.testing.assert_array_equal(data["record_ids"], np.arange(len(groups)).astype(str))
            np.testing.assert_array_equal(data["subject_ids"], groups)
            np.testing.assert_array_equal(data["labels"], labels)

    def test_subject_aggregation_methods_and_probability_boundaries(self):
        records = {"subject_ids": np.array(["A", "B", "A", "D", "A", "C"]),
                   "labels": np.array([1, 0, 1, 1, 1, 0]),
                   "probabilities": np.array([.1, .6, .2, 1., .9, 0.])}
        a = np.array([.1, .2, .9])
        odds = np.exp(np.mean(np.log(a / (1 - a))))
        expected = {"mean": .4, "median": .2, "max": .9, "min": .1,
                    "geometric_mean": (.1 * .2 * .9) ** (1 / 3),
                    "logit_mean": odds / (1 + odds)}
        for method, first in expected.items():
            with self.subTest(method=method):
                result = aggregate_record_probabilities(records, method)
                np.testing.assert_array_equal(result["subject_ids"], ["A", "B", "C", "D"])
                np.testing.assert_array_equal(result["labels"], [1, 0, 0, 1])
                np.testing.assert_array_equal(result["record_counts"], [3, 1, 1, 1])
                np.testing.assert_allclose(result["probabilities"], [first, .6, 0., 1.])
        with self.assertRaisesRegex(ValueError, "Unknown subject aggregation"):
            aggregate_record_probabilities(records, "unsupported")
        for invalid in (np.nan, np.inf, -.1, 1.1):
            bad = dict(records, probabilities=np.array([invalid, .6, .2, 1., .9, 0.]))
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite and"):
                aggregate_record_probabilities(bad, "mean")

    def test_subject_aggregation_can_be_selected_from_the_command_line(self):
        for option in ("--subject_aggregation", "--subject-aggregation"):
            for method in ("mean", "median", "max", "min", "geometric_mean", "logit_mean"):
                self.assertEqual(parse_test_args([option, method]).subject_aggregation, method)
        option_names = {name for action in build_parser()._actions for name in action.option_strings}
        self.assertNotIn("--keep_original_cohort", option_names)
        self.assertNotIn("--pd_fraction", option_names)

    def test_training_settings_and_switches_require_explicit_arguments(self):
        for name in ("cimf_acc", "cimf_loc"):
            self.assertFalse(hasattr(parse_test_args(), name))
            for option in ("--" + name, "--no_" + name):
                self.assertNotIn(option, build_parser().format_help())
                with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_test_args([option])
        self.assertFalse(hasattr(parse_test_args(), "attention"))
        self.assertNotIn("--attention", build_parser().format_help())
        for value in ("none", "bidirectional"):
            with self.subTest(attention=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_test_args(["--attention", value])
        for option in TRAIN_VALUES:
            arguments = explicit_training_arguments()
            index = arguments.index(option)
            del arguments[index:index + 2]
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_parser().parse_args(arguments)
        for enabled, disabled in TRAIN_SWITCHES:
            arguments = explicit_training_arguments()
            arguments.remove(enabled)
            with self.subTest(option=enabled), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_parser().parse_args(arguments)
            arguments.extend([enabled, disabled])
            with self.subTest(conflict=enabled), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_parser().parse_args(arguments)
        args = parse_test_args(["--no_aug", "--no_balanced_sampling",
                                "--allow_short_acc", "--progress"])
        self.assertFalse(args.use_aug or args.balanced_sampling)
        self.assertTrue(args.allow_short_acc)
        self.assertFalse(args.no_progress)
        self.assertIsNone(args.subject_ids_file)
        self.assertIsNone(args.threshold)
        self.assertEqual(parse_test_args(["--threshold", "0.4"]).threshold, .4)
        for value in ("nan", "inf", "-0.1", "1.1", "invalid"):
            with self.subTest(threshold=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_test_args(["--threshold", value])

    def test_grid_requires_explicit_candidates_and_passes_them_to_cv(self):
        required = {"--grid_lrs": ".001,.0001", "--grid_bszs": "4", "--grid_opts": "adamw,sgd",
                    "--grid_wds": ".001", "--grid_max_runs": "0"}
        additions = [item for key, value in required.items() for item in (key, value)]
        for option in required:
            arguments = additions.copy()
            index = arguments.index(option)
            del arguments[index:index + 2]
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_grid_parser().parse_args(explicit_training_arguments(arguments))
        with patch("sys.argv", ["grid_search.py"] + explicit_training_arguments(additions)), \
                patch("grid_search.run_kfold_once") as run:
            grid_main()
        args, candidates = run.call_args.args
        for name in ("cimf_acc", "cimf_loc"):
            self.assertFalse(hasattr(args, name))
            for option in ("--" + name, "--no_" + name):
                self.assertNotIn(option, build_grid_parser().format_help())
                with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    build_grid_parser().parse_args(explicit_training_arguments(additions + [option]))
        self.assertFalse(hasattr(args, "attention"))
        self.assertNotIn("--attention", build_grid_parser().format_help())
        for value in ("none", "bidirectional"):
            with self.subTest(attention=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_grid_parser().parse_args(explicit_training_arguments(additions + ["--attention", value]))
        self.assertEqual(len(candidates), 4)
        self.assertEqual({c["lr"] for c in candidates}, {.001, .0001})
        self.assertEqual({c["optimizer"] for c in candidates}, {"adamw", "sgd"})
        self.assertEqual(args.subject_aggregation, "mean")

    def test_prediction_has_a_separate_explicit_parser(self):
        values = {
            "--data_pickle": "external.npz", "--subject_ids_file": "embedded", "--id_column": "subject_id",
            "--subject_aggregation": "median", "--batch_size": "4", "--num_workers": "0", "--device": "cpu",
            "--torch_threads": "1", "--fold_dir": "run/fold_1", "--predictions_csv": "subjects.csv",
            "--record_predictions_csv": "records.csv",
        }
        arguments = [item for key, value in values.items() for item in (key, value)]
        arguments += ["--reject_short_acc", "--no_progress"]
        args = build_prediction_parser().parse_args(arguments)
        self.assertEqual(args.subject_aggregation, "median")
        self.assertFalse(hasattr(args, "epochs"))
        self.assertFalse(hasattr(args, "threshold"))
        for option in values:
            missing = arguments.copy()
            index = missing.index(option)
            del missing[index:index + 2]
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_prediction_parser().parse_args(missing)

    def test_subject_prediction_averages_probabilities_before_thresholding(self):
        data = {"subject_ids": np.array(["A", "B", "A", "A"]),
                "record_ids": np.array(["a1", "b1", "a2", "a3"])}
        mean = np.array([.2, .7, .2, .95])
        meta = np.array([.4, .9, .4, .95])
        combined = entropy_weighted_fusion(np.column_stack((1 - mean, mean)),
                                          np.column_stack((1 - meta, meta)))[0][:, 1]
        features = np.zeros((4, 18))
        prediction = {"indices": np.arange(4), "labels": np.array([1, 0, 1, 1]),
                      "meta_features": features, "mean_probabilities": np.column_stack((1 - mean, mean))}
        ensemble = StagedEnsemble()
        paths = {name: np.column_stack([1 - values, values])
                 for name, values in (("mean", mean), ("meta", meta), ("combined", combined))}
        with patch.object(ensemble, "predict_paths", return_value=paths) as predict:
            records = score_records(data, ensemble, prediction, "combined")
        self.assertIs(predict.call_args.args[0], features)
        np.testing.assert_array_equal(records["record_ids"], data["record_ids"])
        np.testing.assert_allclose(records["probabilities"], combined)
        result = aggregate_record_probabilities(records, "mean")
        np.testing.assert_array_equal(result["subject_ids"], ["A", "B"])
        np.testing.assert_array_equal(result["record_counts"], [3, 1])
        np.testing.assert_array_equal(result["labels"], [1, 0])
        np.testing.assert_allclose(result["probabilities"], [combined[[0, 2, 3]].mean(), combined[1]])
        self.assertGreaterEqual(result["probabilities"][0], .5)
        self.assertEqual(int((combined[[0, 2, 3]] >= .5).sum()), 1)

    def test_id_shapes_wrappers_and_actionable_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            synthetic_dataset(root / "source.npz")
            with np.load(root / "source.npz") as archive:
                obj = dict(archive)
            expected = obj.pop("subject_ids")
            path = root / "input.pkl"

            def read(payload):
                with path.open("wb") as f:
                    pickle.dump(payload, f)
                return load_data(path)

            for shape in ((32,), (32, 1), (1, 32)):
                candidate = dict(obj, subject_ids=None, user_ids=expected.reshape(shape))
                np.testing.assert_array_equal(read(candidate)["subject_ids"], expected)
            samples = [dict(acc=a, loc=b, label=int(y)) for a, b, y in zip(
                obj["acc"], obj["loc"], obj["labels"])]
            np.testing.assert_array_equal(read(dict(data=samples, user_ids=expected))["subject_ids"], expected)
            with self.assertRaisesRegex(ValueError, "shape/count mismatch.*32 records"):
                read(dict(obj, user_ids=np.unique(expected)))
            with self.assertRaisesRegex(ValueError, "No recognized ID field.*keys="):
                read(obj)
            with self.assertRaisesRegex(ValueError, "shape/count mismatch"):
                read(dict(obj, user_ids=np.tile(expected[:, None], (1, 2))))

    def test_five_tuple_uses_fourth_item_for_subject_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.RandomState(5)
            groups = ["person_{}".format(i // 2) for i in range(16)]
            labels = [(i // 2) % 2 for i in range(16)]
            loc = [rng.randn(300, 2).astype("float32") for _ in labels]
            auxiliary = [np.arange(300) for _ in labels]
            acc = [rng.randn(1600, 3).astype("float32") for _ in labels]
            path = root / "five_tuple.pkl"
            with path.open("wb") as f:
                pickle.dump((loc, auxiliary, acc, groups, labels), f)
            data = load_data(path)
            np.testing.assert_array_equal(data["subject_ids"], groups)
            for train, test in subject_folds(data["labels"], data["subject_ids"], 2, 42):
                self.assertFalse(set(data["subject_ids"][train]) & set(data["subject_ids"][test]))
            cfg = ModelConfig(acc_seq_len=1600, loc_seq_len=300)
            sample = AccLocDataset(data, [0], cfg)[0]
            self.assertEqual(tuple(sample["acc"].shape), (3, 1600))
            self.assertEqual(tuple(sample["loc"].shape), (2, 300))
            self.assertTrue(sample["acc_valid"].all())
            self.assertTrue(sample["loc_valid"].all())
            ids_path = root / "wrong_ids.json"
            ids_path.write_text(json.dumps(["different_" + s for s in groups]))
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_data(path, ids_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
