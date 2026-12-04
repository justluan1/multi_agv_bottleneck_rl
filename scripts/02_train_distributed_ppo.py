"""Large-scale distributed PPO training (10M steps) on 32-48 parallel MuJoCo workers + RTX 5070 CUDA."""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml


def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """Linear learning rate decay from initial_value to final_value."""

    def _schedule(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining

    return _schedule


def resumed_linear_schedule(
    start_progress: float, initial_value: float, final_value: float
) -> Callable[[float], float]:
    """Linear LR schedule anchored to start_progress when reset_num_timesteps=False."""

    def _schedule(progress_remaining: float) -> float:
        frac = min(1.0, max(0.0, progress_remaining / max(start_progress, 1e-6)))
        return final_value + (initial_value - final_value) * frac

    return _schedule


def resolve_vec_normalize_path(resume_zip: Path, explicit_vec: Optional[Path] = None) -> Optional[Path]:
    """Locate matching VecNormalize .pkl file for a given model checkpoint .zip."""
    if explicit_vec is not None:
        return explicit_vec if explicit_vec.exists() else None

    parent = resume_zip.parent
    stem = resume_zip.stem
    candidates = []
    if stem.startswith("ppo_agv_") and stem.endswith("_steps"):
        candidates.append(parent / f"vec_norm_{stem[len('ppo_agv_'):]}.pkl")
    if stem == "ppo_agv_final":
        candidates.append(parent / "vec_normalize_final.pkl")
    candidates.extend([
        resume_zip.with_suffix(".pkl"),
        parent / "vec_normalize.pkl",
        parent / "vec_normalize_final.pkl",
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def main() -> None:
    import psutil
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from envs.fast_vec_env import FastSubprocVecEnv
    from models.custom_feature_extractor import ResidualMultiModalExtractor

    class SyncCheckpointCallback(BaseCallback):
        """Save PPO model weights and matching VecNormalize stats every save_freq_steps."""

        def __init__(self, save_freq_steps: int, ckpt_dir: Path, verbose: int = 1) -> None:
            super().__init__(verbose)
            self.save_freq_steps = int(save_freq_steps)
            self.ckpt_dir = ckpt_dir
            self._next_save = self.save_freq_steps

        def _on_training_start(self) -> None:
            # Align next checkpoint boundary cleanly when resuming from existing num_timesteps
            self._next_save = ((self.num_timesteps // self.save_freq_steps) + 1) * self.save_freq_steps

        def _on_rollout_start(self) -> None:
            import gc
            gc.collect()

        def _on_step(self) -> bool:
            if self.num_timesteps >= self._next_save:
                self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                tag = f"ppo_agv_{self.num_timesteps}_steps"
                model_file = self.ckpt_dir / f"{tag}.zip"
                vec_file = self.ckpt_dir / f"vec_norm_{self.num_timesteps}_steps.pkl"
                self.model.save(model_file)
                vec_env = self.model.get_vec_normalize_env()
                if vec_env is not None:
                    vec_env.save(str(vec_file))
                if self.verbose:
                    vram_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
                    print(f"[Checkpoint] Saved {model_file.name} at {self.num_timesteps:,} steps (peak CUDA alloc={vram_mb:.1f} MB)")
                while self._next_save <= self.num_timesteps:
                    self._next_save += self.save_freq_steps
            return True

    parser = argparse.ArgumentParser(description="Distributed PPO training for Multi-AGV Bottleneck RL.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train_heavy_rtx5070.yaml")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000, help="Timesteps to train (default: 10000000).")
    parser.add_argument("--n-envs", type=int, default=None, help="Override FastSubprocVecEnv workers (default from config: 48).")
    parser.add_argument("--batch-size", type=int, default=None, help="Override GPU minibatch size (default from config: 2048).")
    parser.add_argument("--checkpoint-freq", type=int, default=None, help="Override checkpoint interval in steps.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint .zip to resume training.")
    parser.add_argument("--resume-vec-norm", type=Path, default=None, help="Optional explicit VecNormalize .pkl path.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env_cfg = cfg["environment"]
    ppo_cfg = cfg["ppo"]
    net_cfg = cfg["network"]

    n_envs = int(args.n_envs or ppo_cfg["n_envs"])
    batch_size = args.batch_size or int(ppo_cfg["batch_size"])
    total_timesteps = int(args.total_timesteps)
    ckpt_freq = args.checkpoint_freq or int(ppo_cfg["checkpoint_freq_steps"])

    output_dir = Path(cfg["output_root"])
    ckpt_dir = output_dir / "checkpoints"
    tb_dir = output_dir / "tb_logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for distributed RTX 5070 training.")

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.zeros(1, device="cuda")
    torch.cuda.reset_peak_memory_stats(0)

    seed = int(ppo_cfg["seed"])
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
        "corridor_half_width": env_cfg["corridor_half_width"],
        "bottleneck_half_length": env_cfg["bottleneck_half_length"],
    }
    raw_vec = None
    candidates = [n_envs] + [c for c in (40, 32) if c < n_envs]
    for cand_envs in candidates:
        try:
            raw_vec = FastSubprocVecEnv(
                [dict(env_kwargs) for _ in range(cand_envs)],
                seeds=[seed + i for i in range(cand_envs)],
                max_procs=8,
            )
            n_envs = cand_envs
            break
        except (MemoryError, OSError) as exc:
            print(f"[warn] Failed to spawn n_envs={cand_envs} ({exc}); falling back...")
    if raw_vec is None:
        raise RuntimeError("Could not initialize FastSubprocVecEnv even at fallback n_envs=32.")
    mon_vec = VecMonitor(raw_vec)

    reset_num_timesteps = True
    if args.resume is not None:
        if not args.resume.exists():
            mon_vec.close()
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        vec_pkl = resolve_vec_normalize_path(args.resume, args.resume_vec_norm)
        if vec_pkl is not None:
            print(f"[Resume] Loading VecNormalize stats from: {vec_pkl}")
            vec_env = VecNormalize.load(str(vec_pkl), mon_vec)
            vec_env.training = True
            vec_env.norm_reward = True
            if bool(ppo_cfg.get("reset_ret_rms_on_resume", False)):
                import numpy as np
                from stable_baselines3.common.running_mean_std import RunningMeanStd

                vec_env.ret_rms = RunningMeanStd(shape=())
                vec_env.returns = np.zeros(vec_env.num_envs, dtype=np.float32)
                print("[Resume] Kept obs_rms and reset ret_rms for new reward scale.")
        else:
            print(f"[Resume][warn] No matching VecNormalize .pkl found for {args.resume}; initializing fresh VecNormalize.")
            vec_env = VecNormalize(
                mon_vec,
                norm_obs=True,
                norm_obs_keys=["state_vec"],
                norm_reward=True,
                clip_obs=10.0,
            )

        print(f"[Resume] Loading PPO model from: {args.resume}")
        model = PPO.load(
            args.resume,
            env=vec_env,
            device=str(ppo_cfg["device"]),
            custom_objects={"batch_size": batch_size},
        )
        model.tensorboard_log = str(tb_dir)
        model.batch_size = batch_size
        model.n_epochs = int(ppo_cfg["n_epochs"])
        model.ent_coef = float(ppo_cfg["ent_coef"])
        model.target_kl = float(ppo_cfg["target_kl"]) if ppo_cfg.get("target_kl") is not None else None

        start_progress = total_timesteps / max(1, model.num_timesteps + total_timesteps)
        new_sched = resumed_linear_schedule(
            start_progress=start_progress,
            initial_value=float(ppo_cfg["learning_rate_start"]),
            final_value=float(ppo_cfg["learning_rate_end"]),
        )
        model.learning_rate = new_sched
        model.lr_schedule = new_sched

        min_std = float(ppo_cfg.get("min_resume_std", 0.0))
        if min_std > 0.0 and hasattr(model.policy, "log_std"):
            import math
            with torch.no_grad():
                model.policy.log_std.data.clamp_(min=math.log(min_std))
            cur_std = float(torch.exp(model.policy.log_std).mean().item())
            print(f"[Resume] Applied std floor >= {min_std:.2f} (current mean std = {cur_std:.3f})")

        print(
            f"[Resume] Overrode PPO hyperparams: n_envs={model.n_envs}, batch_size={model.batch_size}, "
            f"n_epochs={model.n_epochs}, lr={ppo_cfg['learning_rate_start']}->{ppo_cfg['learning_rate_end']}, "
            f"ent_coef={model.ent_coef}, target_kl={model.target_kl}"
        )
        reset_num_timesteps = False
    else:
        vec_env = VecNormalize(
            mon_vec,
            norm_obs=True,
            norm_obs_keys=["state_vec"],
            norm_reward=True,
            clip_obs=10.0,
        )
        policy_kwargs = dict(
            features_extractor_class=ResidualMultiModalExtractor,
            features_extractor_kwargs=dict(
                img_channels=net_cfg["img_channels"],
                img_embed_dim=net_cfg["img_embed_dim"],
                state_hidden_dims=net_cfg["state_hidden_dims"],
                features_dim=net_cfg["fused_dim"],
            ),
            net_arch=dict(pi=net_cfg["pi_arch"], vf=net_cfg["vf_arch"]),
        )
        model = PPO(
            policy="MultiInputPolicy",
            env=vec_env,
            learning_rate=linear_schedule(float(ppo_cfg["learning_rate_start"]), float(ppo_cfg["learning_rate_end"])),
            n_steps=int(ppo_cfg["n_steps"]),
            batch_size=batch_size,
            n_epochs=int(ppo_cfg["n_epochs"]),
            gamma=float(ppo_cfg["gamma"]),
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            clip_range=float(ppo_cfg["clip_range"]),
            ent_coef=float(ppo_cfg["ent_coef"]),
            target_kl=float(ppo_cfg["target_kl"]) if ppo_cfg.get("target_kl") is not None else None,
            vf_coef=float(ppo_cfg["vf_coef"]),
            max_grad_norm=float(ppo_cfg["max_grad_norm"]),
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            device=str(ppo_cfg["device"]),
            verbose=1,
            seed=seed,
        )

    print("=== Distributed PPO Training Configuration ===")
    print(f"GPU Device        : {torch.cuda.get_device_name(0)}")
    print(f"Workers (n_envs)  : {n_envs} (FastSubprocVecEnv, pure MuJoCo workers)")
    print(f"Rollout size      : {n_envs * int(ppo_cfg['n_steps']):,} transitions/iter")
    print(f"Batch size        : {batch_size} | n_epochs: {ppo_cfg['n_epochs']}")
    print(f"Run timesteps     : {total_timesteps:,} (start num_timesteps={model.num_timesteps:,}, reset={reset_num_timesteps})")
    print(f"Checkpoint dir    : {ckpt_dir} (every {ckpt_freq:,} steps)")
    print(f"Output directory  : {output_dir}")
    print("==============================================")

    cb = SyncCheckpointCallback(save_freq_steps=ckpt_freq, ckpt_dir=ckpt_dir, verbose=1)
    start_steps = model.num_timesteps
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=total_timesteps,
        callback=cb,
        tb_log_name="PPO_MultiAGV_3D",
        reset_num_timesteps=reset_num_timesteps,
    )
    elapsed_s = time.perf_counter() - t0
    trained_steps = model.num_timesteps - start_steps

    final_model_path = output_dir / "ppo_agv_final.zip"
    final_vec_path = output_dir / "vec_normalize_final.pkl"
    model.save(final_model_path)
    vec_env.save(str(final_vec_path))
    vec_env.close()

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

    print("\n=== Distributed Training Completed ===")
    print(f"Steps this run    : {trained_steps:,} (total num_timesteps={model.num_timesteps:,})")
    print(f"Total time        : {elapsed_s:.2f} s ({elapsed_s / 60:.2f} min)")
    print(f"Mean throughput   : {trained_steps / max(elapsed_s, 1e-6):,.1f} fps")
    print(f"CUDA Peak VRAM    : allocated={peak_alloc_gb:.3f} GB, reserved={peak_res_gb:.3f} GB")
    print(f"nvidia-smi (MB)   : {smi}")
    print(f"System RAM        : {vm.used / (1024 ** 3):.1f} / {vm.total / (1024 ** 3):.1f} GB")
    print(f"Saved final model : {final_model_path}")
    print(f"Saved VecNorm     : {final_vec_path}")


if __name__ == "__main__":
    main()
