"""Quantitative benchmark comparing trained RL Policy vs Classical PID/Pure Pursuit over 50 episodes."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.controllers_baseline import PurePursuitPIDController
from envs.differential_agv_env import DifferentialAGVBottleneckEnv


def evaluate_policy(
    mode: str,
    n_episodes: int,
    base_seed: int,
    env_kwargs: dict | None = None,
    model_path: Path | None = None,
    vec_norm_path: Path | None = None,
) -> Dict[str, float]:
    """Evaluate either 'rl' or 'pid' over n_episodes with identical seeds."""
    results: List[dict] = []
    kw = dict(env_kwargs or {})

    if mode == "rl":
        assert model_path is not None and vec_norm_path is not None
        dummy = DummyVecEnv([lambda: DifferentialAGVBottleneckEnv(**kw, seed=base_seed)])
        vec_env = VecNormalize.load(str(vec_norm_path), dummy)
        vec_env.training = False
        vec_env.norm_reward = False
        model = PPO.load(model_path, env=vec_env, device="cuda")

        for ep in range(n_episodes):
            vec_env.seed(base_seed + ep)
            obs = vec_env.reset()
            ctes, dus, us, drifts = [], [], [], []
            ep_rew = 0.0
            steps = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, rews, dones, infos = vec_env.step(action)
                info = infos[0]
                ep_rew += float(rews[0])
                steps += 1
                ctes.append(float(info["cte"]))
                dus.append(float(info["du_norm"]))
                us.append(np.asarray(info["u_applied"], dtype=np.float64))
                drifts.append(float(info["odom_drift"]))
                if bool(dones[0]):
                    results.append(
                        {
                            "success": bool(info["success"]),
                            "passed_bottleneck": bool(info["passed_bottleneck"]) and not bool(info["collision"]),
                            "collision": bool(info["collision"]),
                            "time_s": steps * 0.05,
                            "reward": ep_rew,
                            "cte_rmse": float(np.sqrt(np.mean(np.square(ctes)))),
                            "final_dist": float(info["dist_goal"]),
                            "final_yaw_err_deg": float(info["goal_yaw_err_deg"]),
                            "mean_du": float(np.mean(dus)),
                            "rms_u": float(np.sqrt(np.mean(np.square(np.vstack(us))))),
                            "max_drift": float(np.max(drifts)),
                        }
                    )
                    break
        vec_env.close()
    else:
        env = DifferentialAGVBottleneckEnv(**kw, seed=base_seed)
        ctrl = PurePursuitPIDController()
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=base_seed + ep)
            ctrl.reset()
            ctes, dus, us, drifts = [], [], [], []
            ep_rew = 0.0
            steps = 0
            while True:
                action = ctrl.predict(obs)
                obs, rew, term, trunc, info = env.step(action)
                ep_rew += float(rew)
                steps += 1
                ctes.append(float(info["cte"]))
                dus.append(float(info["du_norm"]))
                us.append(np.asarray(info["u_applied"], dtype=np.float64))
                drifts.append(float(info["odom_drift"]))
                if term or trunc:
                    results.append(
                        {
                            "success": bool(info["success"]),
                            "passed_bottleneck": bool(info["passed_bottleneck"]) and not bool(info["collision"]),
                            "collision": bool(info["collision"]),
                            "time_s": steps * 0.05,
                            "reward": ep_rew,
                            "cte_rmse": float(np.sqrt(np.mean(np.square(ctes)))),
                            "final_dist": float(info["dist_goal"]),
                            "final_yaw_err_deg": float(info["goal_yaw_err_deg"]),
                            "mean_du": float(np.mean(dus)),
                            "rms_u": float(np.sqrt(np.mean(np.square(np.vstack(us))))),
                            "max_drift": float(np.max(drifts)),
                        }
                    )
                    break
        env.close()

    succ_times = [r["time_s"] for r in results if r["success"]]
    return {
        "n_episodes": n_episodes,
        "success_rate_pct": 100.0 * float(np.mean([r["success"] for r in results])),
        "bottleneck_pass_pct": 100.0 * float(np.mean([r["passed_bottleneck"] for r in results])),
        "collision_rate_pct": 100.0 * float(np.mean([r["collision"] for r in results])),
        "mean_completion_time_s": float(np.mean(succ_times)) if succ_times else float(np.mean([r["time_s"] for r in results])),
        "mean_reward": float(np.mean([r["reward"] for r in results])),
        "cte_rmse_m": float(np.mean([r["cte_rmse"] for r in results])),
        "final_dist_m": float(np.mean([r["final_dist"] for r in results])),
        "final_yaw_err_deg": float(np.mean([r["final_yaw_err_deg"] for r in results])),
        "mean_du": float(np.mean([r["mean_du"] for r in results])),
        "rms_u": float(np.mean([r["rms_u"] for r in results])),
        "mean_max_drift_m": float(np.mean([r["max_drift"] for r in results])),
    }


def save_benchmark_plot(
    rl_stats: dict,
    pid_stats: dict,
    out_path: Path,
    ablation_1_stats: dict | None = None,
    ablation_2_stats: dict | None = None,
) -> None:
    """Create multi-model comparison bar chart (PID vs Ablation 1 vs Ablation 2 vs RL 10M)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    entries = [("PID\nBaseline", pid_stats, "#ff7f0e")]
    if ablation_1_stats is not None:
        entries.append(("RL 2.13M\n(Ablation 1)", ablation_1_stats, "#9467bd"))
    if ablation_2_stats is not None:
        entries.append(("RL 5.0M\n(Ablation 2)", ablation_2_stats, "#2ca02c"))
    entries.append(("RL 10.0M\n(Proposed)", rl_stats, "#1f77b4"))

    labels = [e[0] for e in entries]
    colors = [e[2] for e in entries]
    pass_vals = [e[1]["bottleneck_pass_pct"] for e in entries]
    cte_vals = [e[1]["cte_rmse_m"] for e in entries]
    du_vals = [e[1]["mean_du"] for e in entries]

    axes[0].bar(labels, pass_vals, color=colors, width=0.55)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_title("Bottleneck Safe Pass Rate (%)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    axes[1].bar(labels, cte_vals, color=colors, width=0.55)
    axes[1].set_ylabel("RMSE (m)")
    axes[1].set_title("Cross-Track Error RMSE (Lower Better)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    axes[2].bar(labels, du_vals, color=colors, width=0.55)
    axes[2].set_ylabel(r"Mean $\|\Delta u\|_2$")
    axes[2].set_title("Control Chattering (Lower = Smoother)")
    axes[2].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle(f"Multi-AGV Bottleneck Benchmark ({rl_stats['n_episodes']} Randomized Episodes)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RL policy vs Classical PID baseline.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train_heavy_rtx5070.yaml")
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vec-norm", type=Path, default=None)
    parser.add_argument("--ablation-1-json", type=Path, default=None)
    parser.add_argument("--ablation-2-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env_cfg = cfg["environment"]
    env_kwargs = {
        "max_episode_steps": env_cfg["max_episode_steps"],
        "corridor_half_width": env_cfg["corridor_half_width"],
        "bottleneck_half_length": env_cfg["bottleneck_half_length"],
        "max_du_per_step": env_cfg["max_du_per_step"],
    }
    output_dir = Path(cfg["output_root"])
    model_path = args.model or (output_dir / "ppo_agv_final.zip")
    vec_norm_path = args.vec_norm or (output_dir / "vec_normalize_final.pkl")
    abl1_path = args.ablation_1_json or (output_dir / "benchmark_results_2.13M_ablation.json")
    abl2_path = args.ablation_2_json or (output_dir / "benchmark_results_5.0M_ablation.json")
    abl1_stats = json.loads(abl1_path.read_text(encoding="utf-8")).get("rl") if abl1_path.exists() else None
    abl2_stats = json.loads(abl2_path.read_text(encoding="utf-8")).get("rl") if abl2_path.exists() else None

    pid_stats = evaluate_policy("pid", n_episodes=args.n_episodes, base_seed=args.seed, env_kwargs=env_kwargs)
    rl_stats = evaluate_policy(
        "rl",
        n_episodes=args.n_episodes,
        base_seed=args.seed,
        env_kwargs=env_kwargs,
        model_path=model_path,
        vec_norm_path=vec_norm_path,
    )

    summary = {"rl": rl_stats, "pid": pid_stats}
    if abl1_stats is not None:
        summary["rl_2.13M_ablation"] = abl1_stats
    if abl2_stats is not None:
        summary["rl_5.0M_ablation"] = abl2_stats
    json_path = output_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_path = output_dir / "benchmark_rl_vs_pid.png"
    save_benchmark_plot(rl_stats, pid_stats, plot_path, ablation_1_stats=abl1_stats, ablation_2_stats=abl2_stats)

    print(f"\n=== Quantitative Benchmark ({args.n_episodes} Randomized Episodes) ===")
    for key in (
        "bottleneck_pass_pct",
        "success_rate_pct",
        "collision_rate_pct",
        "mean_completion_time_s",
        "mean_reward",
        "cte_rmse_m",
        "final_dist_m",
        "final_yaw_err_deg",
        "mean_du",
        "rms_u",
    ):
        a1_str = f" | RL 2.13M: {abl1_stats[key]:8.3f}" if abl1_stats is not None else ""
        a2_str = f" | RL 5.0M: {abl2_stats[key]:8.3f}" if abl2_stats is not None else ""
        print(f"{key:24s} | PID: {pid_stats[key]:8.3f}{a1_str}{a2_str} | RL 10.0M: {rl_stats[key]:8.3f}")
    print(f"Saved JSON  : {json_path}")
    print(f"Saved Chart : {plot_path}")


if __name__ == "__main__":
    main()
