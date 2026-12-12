import argparse
import csv
import json
import math
import time
from pathlib import Path

from common import DEFAULT_SEED, evaluate_action_provider, make_fixed_env, write_json


DEFAULT_MODEL_PATH = "sim_mujoco/assets/jetarm_real/jetarm_compiled_scene.xml"
DEFAULT_TRAIN_TARGETS = "data/target_splits/train_targets.csv"
DEFAULT_TEST_TARGETS = "data/target_splits/test_targets_100.csv"


SAC_VARIANTS = {
    "no_disturbance": {
        "method": "SAC w/o Dist.",
        "train_disturbance": "none",
        "target_noise_std": 0.0,
        "control_noise_std": 0.0,
        "init_joint_noise_std": 0.0,
        "log_dir": "results/sac_no_disturbance",
    },
    "with_disturbance": {
        "method": "SAC w/ Dist.",
        "train_disturbance": "target_noise=0.005, control_noise=0.01, init_joint_noise=0.03",
        "target_noise_std": 0.005,
        "control_noise_std": 0.01,
        "init_joint_noise_std": 0.03,
        "log_dir": "results/sac_with_disturbance",
    },
}


SUMMARY_FIELDS = [
    "method",
    "variant",
    "train_disturbance",
    "train_set",
    "test_set",
    "total_timesteps",
    "settle_steps",
    "max_steps",
    "success_rate",
    "mean_error_mm",
    "median_error_mm",
    "p90_error_mm",
    "max_error_mm",
    "std_error_mm",
    "failure_count",
]


def load_sac():
    from stable_baselines3 import SAC

    return SAC


def load_train_env_wrappers():
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    return Monitor, DummyVecEnv


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def selected_variants(args):
    if args.mode == "view" and args.variant == "both":
        return ["with_disturbance"]
    if args.variant == "both":
        return ["no_disturbance", "with_disturbance"]
    return [args.variant]


def variant_log_dir(args, variant):
    if args.log_dir and args.variant != "both":
        return Path(args.log_dir)
    return Path(SAC_VARIANTS[variant]["log_dir"])


def model_path_for(log_dir):
    return log_dir / "final_model.zip"


def make_env_factory(args, variant_info):
    Monitor, _ = load_train_env_wrappers()

    def factory():
        return Monitor(
            make_fixed_env(
                target_file=args.train_targets,
                model_path=args.model_path,
                seed=args.seed,
                target_noise_std=variant_info["target_noise_std"],
                control_noise_std=variant_info["control_noise_std"],
                init_joint_noise_std=variant_info["init_joint_noise_std"],
                settle_steps=args.settle_steps,
                max_steps=args.max_steps,
            )
        )

    return factory


def train_sac(args, variant, variant_info):
    SAC = load_sac()
    _, DummyVecEnv = load_train_env_wrappers()
    log_dir = variant_log_dir(args, variant)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([make_env_factory(args, variant_info)])
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=str(log_dir / "tb"),
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        tau=0.005,
        gamma=args.gamma,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        seed=args.seed,
        device=args.device,
    )
    model.learn(total_timesteps=args.total_timesteps, tb_log_name=variant)
    model.save(str(log_dir / "final_model"))
    write_json(
        log_dir / "run_config.json",
        {
            "method": variant_info["method"],
            "variant": variant,
            "algorithm": "SAC",
            "policy": "MlpPolicy",
            "seed": args.seed,
            "train_targets": args.train_targets,
            "model_path": args.model_path,
            "total_timesteps": args.total_timesteps,
            "settle_steps": args.settle_steps,
            "max_steps": args.max_steps,
            "action_scale": 0.08,
            "target_noise_std": variant_info["target_noise_std"],
            "control_noise_std": variant_info["control_noise_std"],
            "init_joint_noise_std": variant_info["init_joint_noise_std"],
            "learning_rate": args.learning_rate,
            "buffer_size": args.buffer_size,
            "learning_starts": args.learning_starts,
            "batch_size": args.batch_size,
            "tau": 0.005,
            "gamma": args.gamma,
            "train_freq": args.train_freq,
            "gradient_steps": args.gradient_steps,
            "device": args.device,
        },
    )
    env.close()
    print(f"wrote {log_dir / 'final_model.zip'}")
    print(f"wrote {log_dir / 'run_config.json'}")


def evaluate_sac(args, variant, variant_info):
    SAC = load_sac()
    log_dir = variant_log_dir(args, variant)
    model_path = model_path_for(log_dir)
    if not model_path.exists():
        return None, [], f"{variant_info['method']} missing model: {model_path}"

    model = SAC.load(str(model_path), env=None, device=args.device)
    summary, per_target = evaluate_action_provider(
        method=variant_info["method"],
        train_disturbance=variant_info["train_disturbance"],
        action_provider=lambda obs: model.predict(obs, deterministic=True)[0],
        test_file=args.test_targets,
        model_path=args.model_path,
        seed=args.seed,
        settle_steps=args.settle_steps,
        max_steps=args.max_steps,
        target_noise_std=0.0,
        control_noise_std=0.0,
        init_joint_noise_std=0.0,
        object_count=args.object_count,
    )
    summary.update(
        {
            "variant": variant,
            "train_set": args.train_targets,
            "test_set": args.test_targets,
            "total_timesteps": args.total_timesteps,
            "settle_steps": args.settle_steps,
            "max_steps": args.max_steps,
        }
    )
    for row in per_target:
        row["variant"] = variant
        row["train_disturbance"] = variant_info["train_disturbance"]
    return summary, per_target, ""


def view_sac(args, variant, variant_info):
    import mujoco.viewer

    SAC = load_sac()
    log_dir = variant_log_dir(args, variant)
    model_path = model_path_for(log_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"{variant_info['method']} missing model: {model_path}")

    env = make_fixed_env(
        target_file=args.test_targets,
        model_path=args.model_path,
        seed=args.seed,
        target_noise_std=0.0,
        control_noise_std=0.0,
        init_joint_noise_std=0.0,
        settle_steps=args.settle_steps,
        max_steps=args.max_steps,
    )
    model = SAC.load(str(model_path), env=None, device=args.device)
    obs, _ = env.reset(seed=args.seed + args.target_index, options={"target_index": args.target_index})
    done = False
    total_reward = 0.0
    info = {}
    delay = 0.0 if args.fast else max(0.0, args.view_seconds / max(1, args.max_steps))
    print(f"view method: {variant_info['method']}")
    print(f"view target index: {args.target_index}")
    print(f"playback seconds: {args.view_seconds:.2f}")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            if done:
                if not args.loop_view:
                    break
                obs, _ = env.reset(seed=args.seed + args.target_index, options={"target_index": args.target_index})
                done = False
                total_reward = 0.0
                info = {}
            action = model.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)
            viewer.sync()
            if delay:
                time.sleep(delay)
        print(
            "episode result: "
            f"success={info.get('success', False)} "
            f"error_mm={float(info.get('error_m', math.nan)) * 1000.0:.2f} "
            f"reward={total_reward:.3f}"
        )
        if not args.loop_view:
            print("Close the MuJoCo viewer window to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    env.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval", "all", "view"], nargs="?", default="all")
    parser.add_argument("--variant", choices=["no_disturbance", "with_disturbance", "both"], default="both")
    parser.add_argument("--train-targets", default=DEFAULT_TRAIN_TARGETS)
    parser.add_argument("--test-targets", default=DEFAULT_TEST_TARGETS)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--total-timesteps", type=int, default=100000)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--object-count", type=int, default=None)
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--view-seconds", type=float, default=6.0)
    parser.add_argument("--loop-view", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--out-summary", default="results/sac_disturbance_summary.csv")
    parser.add_argument("--out-per-target", default="results/sac_per_target_results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    summaries = []
    per_target_rows = []
    skipped = []

    for variant in selected_variants(args):
        variant_info = SAC_VARIANTS[variant]
        if args.mode in {"train", "all"}:
            train_sac(args, variant, variant_info)
        if args.mode in {"eval", "all"}:
            summary, per_target, skip_reason = evaluate_sac(args, variant, variant_info)
            if skip_reason:
                skipped.append(skip_reason)
            else:
                summaries.append(summary)
                per_target_rows.extend(per_target)
        if args.mode == "view":
            view_sac(args, variant, variant_info)

    if args.mode in {"eval", "all"}:
        write_csv(args.out_summary, summaries, SUMMARY_FIELDS)
        write_csv(args.out_per_target, per_target_rows)
        if skipped:
            skipped_path = Path("results/sac_evaluation_skipped.txt")
            skipped_path.write_text("\n".join(skipped) + "\n", encoding="utf-8")
            print(f"wrote {skipped_path}")
        print(f"wrote {args.out_summary}")
        print(f"wrote {args.out_per_target}")
        if skipped:
            print("skipped:")
            for item in skipped:
                print(f"- {item}")


if __name__ == "__main__":
    main()
