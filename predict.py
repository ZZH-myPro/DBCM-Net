import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ensemble import StagedEnsemble, validate_saved_fusion
from model import DualBranchEnsembleNet, ModelConfig
from train import (SUBJECT_AGGREGATIONS, add_data_arguments, add_runtime_arguments,
                   aggregate_record_probabilities, evaluate_model, load_data,
                   make_loader, metrics, score_records, write_record_predictions,
                   write_subject_predictions)


def load_model_config(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    for obsolete in ("cimf_acc", "cimf_loc", "attention"):
        settings.pop(obsolete, None)
    return ModelConfig(**settings)


def predict_saved(fold_dir, data, args, device):
    fold_dir = Path(fold_dir)
    cfg = load_model_config(fold_dir / "model_config.json")
    model = DualBranchEnsembleNet(cfg).to(device)
    state = torch.load(fold_dir / "model.pt", map_location=device, weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint does not match this staged six-features-per-head architecture. "
                         "Use model.pt, model_config.json and meta.pkl from the same new training fold.") from error
    model.eval()
    model.requires_grad_(False)
    ensemble = StagedEnsemble.load(fold_dir / "meta.pkl")
    if ensemble.feature_dim != model.meta_input_dim:
        raise ValueError("Neural model and Meta feature dimensions differ")
    saved = json.loads((fold_dir / "metrics.json").read_text(encoding="utf-8"))
    validate_saved_fusion(saved)
    method = saved.get("subject_aggregation_method")
    if method not in SUBJECT_AGGREGATIONS:
        raise ValueError("Unknown subject aggregation method in saved model: " + str(method))
    requested_method = args.subject_aggregation
    if requested_method != method:
        raise ValueError("Requested subject aggregation differs from the saved model ({}). "
                         "Its threshold was selected with that method; use the saved method "
                         "or train a new run with the requested aggregation.".format(method))
    loader = make_loader(data, np.arange(len(data["labels"])), cfg, args)
    prediction = evaluate_model(model, loader, device, "Predict", args.no_progress)
    records = score_records(data, ensemble, prediction, saved["ensemble_mode"])
    records["fold"] = saved.get("fold")
    return records, aggregate_record_probabilities(records, method), saved["threshold"]


def build_prediction_parser():
    parser = argparse.ArgumentParser(description="Load one trained fold and predict participants using explicitly supplied settings.")
    add_data_arguments(parser)
    add_runtime_arguments(parser)
    parser.add_argument("--fold_dir", required=True)
    parser.add_argument("--predictions_csv", required=True,
                        help="Output CSV with one prediction per subject")
    parser.add_argument("--record_predictions_csv", required=True,
                        help="Output CSV with one fused probability per task record")
    return parser


def main():
    parser = build_prediction_parser()
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.torch_threads < 0:
        parser.error("batch_size must be positive; num_workers and torch_threads must be nonnegative")
    target = Path(args.predictions_csv)
    records_target = Path(args.record_predictions_csv)
    if target.resolve() == records_target.resolve() or target.exists() or records_target.exists():
        parser.error("Choose two distinct new paths for the subject and record prediction CSVs.")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    data = load_data(args.data_pickle, args.subject_ids_file, args.id_column)
    records, subject_prediction, threshold = predict_saved(args.fold_dir, data, args, device)
    target.parent.mkdir(parents=True, exist_ok=True)
    records_target.parent.mkdir(parents=True, exist_ok=True)
    fold = records["fold"]
    write_record_predictions(records_target, [(fold, records)])
    write_subject_predictions(target, [(fold, subject_prediction, threshold)])
    print("Saved task record probabilities:", records_target)
    print("Saved subject predictions:", target)
    if len(np.unique(subject_prediction["labels"])) == 2:
        print("Subject metrics:", metrics(subject_prediction["labels"], subject_prediction["probabilities"], threshold))


if __name__ == "__main__":
    main()
