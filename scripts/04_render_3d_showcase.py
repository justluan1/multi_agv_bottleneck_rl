"""Render dual-camera 3D showcase MP4 (Overhead + Tracking Ego AGV) or launch --live3d viewer."""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.differential_agv_env import DifferentialAGVBottleneckEnv


def render_dual_showcase(
    model_path: Path,
    vec_norm_path: Path,
    output_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 20,
    seed: int = 1002,
    episodes: int = 2,
    max_episode_steps: int = 650,
    max_du_per_step: float = 0.18,
) -> None:
    """Export dual-camera (Overhead + Ego Chase) 3D showcase video."""
    dummy = DummyVecEnv(
        [
            lambda: DifferentialAGVBottleneckEnv(
                render_mode="rgb_array",
                showcase_width=width,
                showcase_height=height,
                max_episode_steps=max_episode_steps,
                max_du_per_step=max_du_per_step,
                seed=seed,
            )
        ]
    )
    vec_env = VecNormalize.load(str(vec_norm_path), dummy)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(model_path, env=vec_env, device="cuda")

    half_w = width // 2
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    raw_env: DifferentialAGVBottleneckEnv = vec_env.venv.envs[0]

    for ep in range(episodes):
        vec_env.seed(seed + ep)
        obs = vec_env.reset()
        total_rew = 0.0
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rews, dones, infos = vec_env.step(action)
            info = infos[0]
            total_rew += float(rews[0])
            steps += 1

            over_rgb = raw_env.render_camera_frame("overhead_cam", width=half_w, height=height)
            chase_rgb = raw_env.render_camera_frame("chase_cam", width=half_w, height=height)
            combined_rgb = np.hstack([over_rgb, chase_rgb])
            frame_bgr = cv2.cvtColor(combined_rgb, cv2.COLOR_RGB2BGR)

            # Camera dividers and live telemetry banner
            cv2.line(frame_bgr, (half_w, 0), (half_w, height), (240, 240, 240), 2)
            cv2.rectangle(frame_bgr, (0, 0), (width, 46), (18, 22, 28), -1)
            banner = (
                f"RL Showcase Ep {ep + 1} | t={steps * raw_env.dt:4.1f}s | x={info['x_true']:+5.2f}m "
                f"| v={info['v_body']:.2f}m/s | drift={info['odom_drift']:.3f}m | mass={info['ego_mass']:.0f}kg "
                f"| mu={info['slip_mu']:.2f} | rew={total_rew:.1f}"
            )
            cv2.putText(frame_bgr, banner, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 2, cv2.LINE_AA)
            cv2.putText(frame_bgr, "OVERHEAD CAM", (16, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 225, 255), 2, cv2.LINE_AA)
            cv2.putText(frame_bgr, "EGO CHASE CAM", (half_w + 16, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 140), 2, cv2.LINE_AA)

            writer.write(frame_bgr)
            if bool(dones[0]):
                print(
                    f"[Showcase Ep {ep + 1}] steps={steps}, reward={total_rew:.1f}, "
                    f"passed={info['passed_bottleneck']}, success={info['success']}, collision={info['collision']}"
                )
                break

    writer.release()
    vec_env.close()
    print(f"Saved dual-camera 3D showcase video to: {output_path}")


def launch_live_3d(model_path: Path, vec_norm_path: Path, seed: int = 1002, episodes: int = 5) -> None:
    """Launch interactive MuJoCo 3D passive viewer (--live3d)."""
    dummy = DummyVecEnv([lambda: DifferentialAGVBottleneckEnv(render_mode="human", seed=seed)])
    vec_env = VecNormalize.load(str(vec_norm_path), dummy)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(model_path, env=vec_env, device="cuda")
    raw_env: DifferentialAGVBottleneckEnv = vec_env.venv.envs[0]

    print("Interactive MuJoCo 3D viewer launched (drag to orbit, scroll to zoom). Close window to stop.")
    for ep in range(episodes):
        vec_env.seed(seed + ep)
        obs = vec_env.reset()
        raw_env.render()
        total_rew = 0.0
        steps = 0
        while True:
            t_step = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            obs, rews, dones, infos = vec_env.step(action)
            raw_env.render()
            total_rew += float(rews[0])
            steps += 1
            if raw_env._viewer is not None and not raw_env._viewer.is_running():
                vec_env.close()
                return
            sleep_s = raw_env.dt - (time.perf_counter() - t_step)
            if sleep_s > 0:
                time.sleep(sleep_s)
            if bool(dones[0]):
                info = infos[0]
                print(f"[Live3D Ep {ep + 1}] steps={steps}, rew={total_rew:.1f}, success={info['success']}, passed={info['passed_bottleneck']}")
                break
    vec_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D Multi-AGV RL showcase video or launch live 3D viewer.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train_heavy_rtx5070.yaml")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vec-norm", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1002)
    parser.add_argument("--live3d", action="store_true", help="Open interactive MuJoCo 3D window.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(cfg["output_root"])
    model_path = args.model or (output_dir / "ppo_agv_final.zip")
    vec_norm_path = args.vec_norm or (output_dir / "vec_normalize_final.pkl")
    out_video = args.output or (output_dir / "rl_showcase_3d.mp4")

    if not model_path.exists() or not vec_norm_path.exists():
        raise FileNotFoundError(f"Trained model/VecNormalize not found in {output_dir}")

    if args.live3d:
        launch_live_3d(model_path=model_path, vec_norm_path=vec_norm_path, seed=args.seed, episodes=args.episodes)
    else:
        render_dual_showcase(
            model_path=model_path,
            vec_norm_path=vec_norm_path,
            output_path=out_video,
            width=args.width,
            height=args.height,
            seed=args.seed,
            episodes=args.episodes,
            max_episode_steps=int(cfg["environment"]["max_episode_steps"]),
            max_du_per_step=float(cfg["environment"]["max_du_per_step"]),
        )


if __name__ == "__main__":
    main()
