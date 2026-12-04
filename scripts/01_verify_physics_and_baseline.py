"""Step 2 verification: 3D physics, wheel slip, UWB anchor reset, PID baseline, and hardware benchmark."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml


def run_pid_baseline_verification(output_dir: Path, n_episodes: int = 5) -> None:
    """Run Pure Pursuit + PID baseline, export 720p demo MP4 and slip/odom telemetry plot."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from envs.controllers_baseline import PurePursuitPIDController
    from envs.differential_agv_env import DifferentialAGVBottleneckEnv

    env = DifferentialAGVBottleneckEnv(render_mode="rgb_array", showcase_width=1280, showcase_height=720, seed=100)
    ctrl = PurePursuitPIDController()

    video_path = output_dir / "baseline_demo.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 720))

    successes = 0
    passes = 0
    collisions = 0
    max_drifts = []
    ep0_trace = {"t": [], "x": [], "y": [], "drift": [], "u_l": [], "u_r": [], "slip": [], "anchor": []}

    for ep in range(n_episodes):
        obs, info = env.reset(seed=100 + ep)
        ctrl.reset()
        ep_rew = 0.0
        max_drift = 0.0
        steps = 0

        while True:
            action = ctrl.predict(obs)
            obs, rew, term, trunc, info = env.step(action)
            ep_rew += rew
            steps += 1
            max_drift = max(max_drift, info["odom_drift"])

            if ep == 0:
                ep0_trace["t"].append(steps * env.dt)
                ep0_trace["x"].append(info["x_true"])
                ep0_trace["y"].append(info["y_true"])
                ep0_trace["drift"].append(info["odom_drift"])
                ep0_trace["u_l"].append(float(info["u_applied"][0]))
                ep0_trace["u_r"].append(float(info["u_applied"][1]))
                ep0_trace["slip"].append(1.0 if info["in_slip_zone"] else 0.0)
                ep0_trace["anchor"].append(1.0 if info["in_anchor_zone"] else 0.0)

                frame_rgb = env.render_camera_frame("overhead_cam", width=1280, height=720)
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                hud = (
                    f"PID Baseline | t={steps * env.dt:4.1f}s | x={info['x_true']:+5.2f}m "
                    f"| drift={info['odom_drift']:.3f}m | mass={info['ego_mass']:.1f}kg | mu={info['slip_mu']:.2f}"
                )
                cv2.rectangle(frame_bgr, (12, 10), (1080, 46), (20, 20, 20), -1)
                cv2.putText(frame_bgr, hud, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
                writer.write(frame_bgr)

            if term or trunc:
                if info["success"]:
                    successes += 1
                if info["passed_bottleneck"]:
                    passes += 1
                if info["collision"]:
                    collisions += 1
                max_drifts.append(max_drift)
                print(
                    f"[PID Ep {ep + 1}/{n_episodes}] steps={steps}, rew={ep_rew:.1f}, "
                    f"passed={info['passed_bottleneck']}, success={info['success']}, "
                    f"collision={info['collision']}, max_drift={max_drift:.3f}m"
                )
                break

    writer.release()
    env.close()

    # Save physics/slip/odom diagnostic plot for Episode 0
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    t = ep0_trace["t"]
    axes[0].plot(t, ep0_trace["x"], label="x_true (m)", color="#1f77b4")
    axes[0].plot(t, ep0_trace["y"], label="y_true (m)", color="#2ca02c")
    axes[0].set_ylabel("Position (m)")
    axes[0].set_title("PID Baseline Physics Verification: Trajectory, Slip Drift & Anchor Reset")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper left")

    axes[1].plot(t, ep0_trace["drift"], label="Odometry Drift (m)", color="#d62728", linewidth=1.8)
    axes[1].fill_between(
        t, 0, max(ep0_trace["drift"] + [0.05]),
        where=np.array(ep0_trace["slip"]) > 0.5, color="#17becf", alpha=0.20, label="Slip Zone",
    )
    axes[1].fill_between(
        t, 0, max(ep0_trace["drift"] + [0.05]),
        where=np.array(ep0_trace["anchor"]) > 0.5, color="#2ca02c", alpha=0.22, label="UWB Anchor Zone",
    )
    axes[1].set_ylabel("Odom Drift (m)")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right")

    axes[2].plot(t, ep0_trace["u_l"], label="u_L", color="#ff7f0e")
    axes[2].plot(t, ep0_trace["u_r"], label="u_R", color="#9467bd")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Normalized Cmd")
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend(loc="upper right")

    plot_path = output_dir / "baseline_physics_check.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print("\n=== Baseline Physics Summary ===")
    print(f"Pass rate: {passes}/{n_episodes} | Success: {successes}/{n_episodes} | Collisions: {collisions}/{n_episodes}")
    print(f"Mean max odom drift: {np.mean(max_drifts):.3f} m")
    print(f"Saved baseline video : {video_path}")
    print(f"Saved physics plot   : {plot_path}")


def benchmark_parallel_throughput(cfg: dict, n_envs: int, batch_size: int) -> None:
    """Run 1 PPO iteration benchmark to measure real FPS, system RAM, and RTX 5070 VRAM."""
    import psutil
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from envs.fast_vec_env import FastSubprocVecEnv
    from models.custom_feature_extractor import ResidualMultiModalExtractor

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.zeros(1, device="cuda")
    torch.cuda.reset_peak_memory_stats(0)
    proc = psutil.Process()

    print(f"\n=== Hardware Throughput Benchmark (n_envs={n_envs}, batch_size={batch_size}) ===")
    t_init = time.perf_counter()

    env_cfg = cfg["environment"]
    env_kwargs = {
        "cam_width": env_cfg["cam_width"],
        "cam_height": env_cfg["cam_height"],
        "max_episode_steps": env_cfg["max_episode_steps"],
        "frame_skip": env_cfg["frame_skip"],
        "sim_timestep": env_cfg["sim_timestep"],
        "max_wheel_omega": env_cfg["max_wheel_omega"],
        "max_du_per_step": env_cfg["max_du_per_step"],
        "ego_mass_range": tuple(env_cfg["ego_mass_range"]),
        "slip_friction_range": tuple(env_cfg["slip_friction_range"]),
        "normal_friction": env_cfg["normal_friction"],
    }
    raw_vec = FastSubprocVecEnv([dict(env_kwargs) for _ in range(n_envs)], seeds=[500 + i for i in range(n_envs)])
    mon_vec = VecMonitor(raw_vec)
    vec_env = VecNormalize(mon_vec, norm_obs=True, norm_obs_keys=["state_vec"], norm_reward=True, clip_obs=10.0)

    n_steps = 512
    policy_kwargs = dict(
        features_extractor_class=ResidualMultiModalExtractor,
        features_extractor_kwargs=dict(
            img_channels=cfg["network"]["img_channels"],
            img_embed_dim=cfg["network"]["img_embed_dim"],
            state_hidden_dims=cfg["network"]["state_hidden_dims"],
            features_dim=cfg["network"]["fused_dim"],
        ),
        net_arch=dict(pi=cfg["network"]["pi_arch"], vf=cfg["network"]["vf_arch"]),
    )

    model = PPO(
        policy="MultiInputPolicy",
        env=vec_env,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=cfg["ppo"]["n_epochs"],
        learning_rate=cfg["ppo"]["learning_rate_start"],
        policy_kwargs=policy_kwargs,
        device="cuda",
        verbose=1,
        seed=42,
    )

    t_start = time.perf_counter()
    model.learn(total_timesteps=n_envs * n_steps)
    learn_dt = time.perf_counter() - t_start
    total_dt = time.perf_counter() - t_init

    peak_alloc_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    peak_res_gb = torch.cuda.max_memory_reserved(0) / (1024 ** 3)
    vm = psutil.virtual_memory()
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
    except Exception:
        smi = "N/A"

    vec_env.close()
    fps = (n_envs * n_steps) / max(learn_dt, 1e-6)
    print(f"Benchmark steps      : {n_envs * n_steps:,} in {learn_dt:.2f}s (setup+run {total_dt:.2f}s)")
    print(f"Measured throughput  : {fps:,.1f} fps")
    print(f"PyTorch CUDA VRAM    : allocated={peak_alloc_gb:.3f} GB, reserved={peak_res_gb:.3f} GB")
    print(f"nvidia-smi VRAM (MB) : {smi}")
    print(f"System RAM used      : {vm.used / (1024 ** 3):.1f} / {vm.total / (1024 ** 3):.1f} GB ({vm.percent:.1f}%)")
    print(f"Main proc RSS        : {proc.memory_info().rss / (1024 ** 3):.2f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify physics, PID baseline, and hardware throughput.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train_heavy_rtx5070.yaml")
    parser.add_argument("--n-envs", type=int, default=32, help="Number of FastSubprocVecEnv workers for benchmark.")
    parser.add_argument("--batch-size", type=int, default=2048, help="GPU minibatch size for benchmark.")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(cfg["output_root"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_baseline:
        run_pid_baseline_verification(output_dir=output_dir, n_episodes=5)
    if not args.skip_bench:
        benchmark_parallel_throughput(cfg=cfg, n_envs=args.n_envs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
