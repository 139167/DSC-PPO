"""PPO with disturbance: the reaching policy is trained under the 1.0x composite disturbance
(visual noise, joint zero-offset, link-length error, execution noise).

    python experiments/train_ppo_with_disturbance.py                                # seed 20260817
    python experiments/train_ppo_with_disturbance.py --seeds 20260817 20260818 20260819

Outputs go to results/ppo_with_disturbance/seed_<seed>/: best_model.zip (highest 1.0x
composite validation success rate), final_model.zip, val_log.csv, train_episodes.csv and
run_config.json.
"""

import argparse
import os

import torch

from common import DEFAULT_MODEL_PATH, DEFAULT_SEED, ROOT, TRAIN_ENV_STEP_BUDGET
from ppo_training import train_ppo

VARIANT = "with_disturbance"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="single training seed")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="train several seeds one after another")
    parser.add_argument("--total-timesteps", type=int, default=TRAIN_ENV_STEP_BUDGET)
    parser.add_argument("--eval-freq", type=int, default=2500, help="validation interval in env steps")
    parser.add_argument("--snapshot-freq", type=int, default=50_000, help="also save a snapshot every N steps (0 = off)")
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--log-std-init", type=float, default=None, help="initial exploration log-std")
    parser.add_argument("--ent-coef", type=float, default=None, help="entropy coefficient")
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    # one BLAS thread per process keeps parallel seed runs from oversubscribing the CPU
    torch.set_num_threads(int(os.environ.get("JETARM_TORCH_THREADS", "1")))
    overrides = {
        key: value
        for key, value in (("log_std_init", args.log_std_init), ("ent_coef", args.ent_coef))
        if value is not None
    }
    for seed in args.seeds if args.seeds else [args.seed]:
        output_dir = train_ppo(
            VARIANT,
            seed,
            total_timesteps=args.total_timesteps,
            eval_freq=args.eval_freq,
            settle_steps=args.settle_steps,
            max_steps=args.max_steps,
            model_path=args.model_path,
            results_root=args.results_root,
            verbose=args.verbose,
            ppo_overrides=overrides,
            snapshot_freq=args.snapshot_freq,
        )
        print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
