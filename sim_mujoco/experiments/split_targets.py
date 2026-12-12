import argparse
from pathlib import Path

from common import TargetSplitConfig, sample_targets, write_json, write_targets


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--val-count", type=int, default=60)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--out-dir", default="data/target_splits")
    return parser.parse_args()


def main():
    args = parse_args()
    config = TargetSplitConfig(
        seed=args.seed,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
    )
    rng = np.random.default_rng(config.seed)
    out_dir = Path(args.out_dir)
    train = sample_targets(rng, config.train_count, config.x_range, config.y_range, config.z_range)
    val = sample_targets(rng, config.val_count, config.x_range, config.y_range, config.z_range)
    test = sample_targets(rng, config.test_count, config.x_range, config.y_range, config.z_range)

    write_targets(out_dir / "train_targets.csv", train)
    write_targets(out_dir / "val_targets.csv", val)
    write_targets(out_dir / "test_targets_100.csv", test)
    write_json(
        out_dir / "split_config.json",
        {
            "seed": config.seed,
            "sampling_ranges_m": {
                "x": list(config.x_range),
                "y": list(config.y_range),
                "z": list(config.z_range),
            },
            "splits": {
                "train": {
                    "count": config.train_count,
                    "path": str(out_dir / "train_targets.csv"),
                    "usage": "PPO system configuration optimization only",
                },
                "validation": {
                    "count": config.val_count,
                    "path": str(out_dir / "val_targets.csv"),
                    "usage": "model/configuration selection only",
                },
                "test": {
                    "count": config.test_count,
                    "path": str(out_dir / "test_targets_100.csv"),
                    "usage": "final evaluation only; not used in training or model selection",
                },
            },
        },
    )
    print(f"wrote target splits to {out_dir}")


if __name__ == "__main__":
    main()
