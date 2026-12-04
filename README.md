# Multi-AGV Bottleneck Navigation with Wheel-Slip Compensation and 3D MuJoCo Visual Servoing

**Language:** **English** | [Tiếng Việt](README.vi.md)

**`multi_agv_bottleneck_rl`** is a **Deep Reinforcement Learning (Multi-Input PPO)** research project for **Multi-AGV Differential-Drive Control & Automation** simulated in 3D **MuJoCo** physics.

---

## 1. Problem Formulation & System Architecture

The 3D warehouse arena (`16 m × 16 m`) features **1 Ego-AGV** controlled by an RL policy and **3 Peer-AGVs** executing staggered-phase crossing/oncoming patrols through a **central `2.45 m`-wide bottleneck intersection** containing low-friction slip zones (`μ = 0.15–0.25`) and randomized payload masses (`15–60 kg`).

- **Wheel-Slip Odometry Drift & UWB Anchor Reset:** Inside the low-friction slip pads, wheel encoder integration accumulates pose drift relative to ground-truth coordinates. Passing through the bottleneck UWB anchor zone (`x ∈ [-1.22, 0.22] m`) resets odometry to ground truth (with realistic measurement noise), forcing the policy to fuse overhead 3D vision with kinematic telemetry.
- **Observation Space (`Dict` — `MultiInputPolicy`):**
  - `overhead_cam`: `84 × 84 × 3` (`uint8`) RGB image rendered from the overhead 3D camera.
  - `state_vec`: `29`-dimensional (`float32`) vector containing odometry pose/velocities, goal/waypoint relative error, cross-track error (`cte`), bottleneck progress, anchor-zone flag, slip-rate indicator, relative positions/velocities of the 3 peer AGVs, and previous control command.
- **Action Space & Mechanical Smoothing:**
  - Raw policy output `Box(-1.0, 1.0, shape=(2,))` representing normalized differential wheel commands $(\omega_{L,\text{cmd}}, \omega_{R,\text{cmd}})$, smoothed via an **EMA low-pass filter** ($u_{\text{ema}} = 0.42\,u_{\text{raw}} + 0.58\,u_{\text{prev}}$) and a **Slew-Rate Limiter** ($|\Delta u| \le 0.18$) before driving the MuJoCo actuators.
- **Neural Architecture & Training Hardware:**
  - `ResidualMultiModalExtractor` (`bfloat16` CUDA autocast): 4-stage Residual CNN (`64 → 128 → 256 → 256`, `/4` stem) + 3-layer Residual MLP (`256 → 512 → 512`), feeding separate actor (`pi=[512, 512, 256]`) and critic (`vf=[512, 512, 256]`) heads.
  - Trained to **10,027,008 timesteps** on a Lenovo Legion R7000P (Ryzen 9 8945HX, NVIDIA RTX 5070 Laptop GPU 8GB VRAM, 32GB RAM) using `48` parallel environments (`FastSubprocVecEnv`), `n_steps=512`, `batch_size=2048`, achieving **`1,014.9 fps`** (`~4.04 GB` allocated / `6.1 GB` `nvidia-smi` VRAM).

---

## 2. Repository Structure

```text
multi_agv_bottleneck_rl/
├── assets/
│   └── warehouse_bottleneck_scene.xml   # Reference 3D MuJoCo warehouse scene
├── configs/
│   └── train_heavy_rtx5070.yaml         # PPO, environment & GPU network hyperparameters
├── envs/
│   ├── __init__.py
│   ├── mjcf_generator.py                # Dynamic MJCF XML generator & domain randomization
│   ├── differential_agv_env.py          # Gymnasium env + EMA/Slew-Rate + UWB anchor reset
│   ├── controllers_baseline.py          # Classical Pure Pursuit + PID baseline controller
│   ├── fast_vec_env.py                  # Memory-optimized multi-process VecEnv for Windows
│   └── vec_worker.py                    # Pure MuJoCo/NumPy worker (zero PyTorch DLL overhead)
├── models/
│   ├── __init__.py
│   └── custom_feature_extractor.py      # GPU Residual CNN + Residual MLP extractor
├── results/
│   ├── benchmark_results.json           # Quantitative metrics across 50 randomized episodes
│   └── benchmark_rl_vs_pid.png          # 4-model comparison chart
├── scripts/
│   ├── 01_verify_physics_and_baseline.py
│   ├── 02_train_distributed_ppo.py
│   ├── 03_evaluate_and_benchmark.py
│   └── 04_render_3d_showcase.py
├── tests/
│   └── test_env_sanity.py
├── .gitignore
├── requirements.txt
├── README.md
└── README.vi.md
```

---

## 3. Installation & Quickstart

### Create Conda Environment
```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt
```

### Run Sanity Tests & Physics Verification
```bash
python -m pytest tests/test_env_sanity.py -v
python scripts/01_verify_physics_and_baseline.py --n-envs 32
```

### Distributed PPO Training (or Resume)
```bash
# Train from scratch for 10,000,000 timesteps
python scripts/02_train_distributed_ppo.py --total-timesteps 10000000 --n-envs 48

# Resume training from a saved checkpoint
python scripts/02_train_distributed_ppo.py --resume <path_to_checkpoint.zip> --total-timesteps 5000000 --n-envs 48
```

### 50-Episode Benchmark & 3D Showcase Rendering
```bash
python scripts/03_evaluate_and_benchmark.py --n-episodes 50
python scripts/04_render_3d_showcase.py
python scripts/04_render_3d_showcase.py --live3d
```

---

## 4. Experimental Results (50 Randomized Episodes)

| Metric | PID Baseline | RL `2.13M` (Ablation 1)\* | RL `5.0M` (Ablation 2)\* | RL `10.0M` (Proposed) |
| --- | ---: | ---: | ---: | ---: |
| `bottleneck_pass_pct` (%) | `4.000` | `2.000` | `0.000` | **`4.000`** |
| `success_rate_pct` (%) | `0.000` | `0.000` | `0.000` | `0.000` |
| `collision_rate_pct` (%) | `66.000` | `90.000` | `72.000` | `76.000` |
| `mean_completion_time_s` (s) | `17.710` | `10.683` | `15.990` | `18.646` |
| `mean_reward` | `-491.173` | `+49.887`\* | `-121.933`\* | **`-57.780`** |
| `cte_rmse_m` (m) | `1.374` | `0.617` | `0.502` | **`0.410`** |
| `final_dist_m` (m) | `8.709` | `6.290` | `5.681` | **`3.277`** |
| `final_yaw_err_deg` (°) | `70.801` | `44.123` | `71.561` | `62.107` |
| `mean_du` ($\Vert\Delta u\Vert_2$) | `0.050` | `0.268` | `0.293` | **`0.165`** |
| `rms_u` | `0.408` | `0.796` | `0.793` | `0.731` |

*\*Note: `RL 2.13M` and `RL 5.0M` were evaluated under their respective prior reward/environment stages; `PID Baseline` and `RL 10.0M` are evaluated identically on the final environment configuration.*

![Benchmark Results](results/benchmark_rl_vs_pid.png)
