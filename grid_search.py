import itertools
from train import build_parser, run_kfold_once


def parse_list(value, cast):
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def build_grid_parser():
    parser = build_parser()
    parser.description = "Subject-level outer CV with independent grid selection on one inner split per fold."
    parser.add_argument("--grid_lrs", required=True)
    parser.add_argument("--grid_bszs", required=True)
    parser.add_argument("--grid_opts", required=True)
    parser.add_argument("--grid_wds", required=True, help="Comma-separated weight decays")
    parser.add_argument("--grid_max_runs", type=int, required=True,
                        help="Debug limit on configurations; 0 runs the full grid")
    return parser


def main():
    parser = build_grid_parser()
    args = parser.parse_args()
    if args.grid_max_runs < 0:
        raise ValueError("grid_max_runs must be nonnegative")
    weight_decays = parse_list(args.grid_wds, float)
    grid = itertools.product(parse_list(args.grid_lrs, float),
                             parse_list(args.grid_bszs, int),
                             parse_list(args.grid_opts, str),
                             weight_decays)
    candidates = [{"lr": lr, "batch_size": batch, "optimizer": opt.lower(), "weight_decay": wd}
                  for lr, batch, opt, wd in grid]
    if args.grid_max_runs:
        candidates = candidates[:args.grid_max_runs]
    if any(c["optimizer"] not in ("sgd", "adam", "adamw") for c in candidates):
        raise ValueError("Grid optimizers must be sgd, adam or adamw")
    if any(c["lr"] <= 0 or c["batch_size"] < 1 or c["weight_decay"] < 0 for c in candidates):
        raise ValueError("Invalid grid hyperparameters")
    run_kfold_once(args, candidates)


if __name__ == "__main__":
    main()
