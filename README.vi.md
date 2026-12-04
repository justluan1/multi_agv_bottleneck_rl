# Điều phối Đa AGV Vi Sai qua Nút Thắt với Bù Trượt Bánh & Thị giác 3D MuJoCo

**Ngôn ngữ:** [English](README.md) | **Tiếng Việt**

**(`multi_agv_bottleneck_rl`)** — Dự án nghiên cứu **Deep Reinforcement Learning (Multi-Input PPO)** ứng dụng trong **Điều khiển & Tự động hóa hệ đa xe tự hành vi sai (Multi-AGV Differential-Drive)** trong môi trường mô phỏng vật lý 3D **MuJoCo**.

---

## 1. Tổng quan Bài toán & Kiến trúc Hệ thống

Môi trường mô phỏng nhà xưởng 3D (`16 m × 16 m`) gồm **1 Ego-AGV** điều khiển bởi RL và **3 Peer-AGV** di chuyển giao cắt lệch pha qua **nút thắt trung tâm rộng `2.45 m`** có chứa các vùng sàn ma sát thấp (`μ = 0.15–0.25`) và tải trọng thay đổi ngẫu nhiên (`15–60 kg`).

- **Bù trượt bánh & Tái định vị nút thắt:** Trong vùng sàn trơn, tích phân odometry bánh xe bị trôi sai số tích lũy; khi đi qua trạm UWB cục bộ tại lõi nút thắt (`x ∈ [-1.22, 0.22] m`), tọa độ odometry được hiệu chỉnh về chuẩn (kèm nhiễu đo thực tế), buộc Policy kết hợp ảnh thị giác 3D với trạng thái động học để điều hướng an toàn.
- **Không gian quan sát (`Dict` — `MultiInputPolicy`):**
  - `overhead_cam`: Ảnh RGB `84 × 84 × 3` (`uint8`) từ camera trần 3D.
  - `state_vec`: Vector `29` chiều (`float32`) gồm tư thế/vận tốc odometry, vector sai số mục tiêu, cross-track error (`cte`), tiến độ nút thắt, cờ vùng anchor & chỉ báo trượt, vị trí/vận tốc tương đối 3 AGV lân cận, và lệnh điều khiển bước trước.
- **Không gian hành động & Làm mượt cơ học:**
  - Hành động thô `Box(-1.0, 1.0, shape=(2,))` đại diện cho $(\omega_{L,\text{cmd}}, \omega_{R,\text{cmd}})$, đi qua bộ lọc thông thấp **EMA** ($u_{\text{ema}} = 0.42\,u_{\text{raw}} + 0.58\,u_{\text{prev}}$) và bộ giới hạn gia tốc (**Slew-Rate Limiter** $|\Delta u| \le 0.18$) trước khi cấp vào cơ cấu chấp hành MuJoCo.
- **Kiến trúc mạng & Phần cứng huấn luyện:**
  - `ResidualMultiModalExtractor` (`bfloat16` autocast trên GPU): ResNet CNN 4 tầng (`64 → 128 → 256 → 256`, stem `/4`) + Residual MLP 3 tầng (`256 → 512 → 512`), tách nhánh `pi=[512, 512, 256]` và `vf=[512, 512, 256]`.
  - Huấn luyện **10,027,008 timesteps** trên Lenovo Legion R7000P (Ryzen 9 8945HX, RTX 5070 Laptop GPU 8GB VRAM, 32GB RAM) với `48` parallel envs (`FastSubprocVecEnv`), `n_steps=512`, `batch_size=2048`, đạt **`1,014.9 fps`** (`~4.04 GB` allocated / `6.1 GB` `nvidia-smi` VRAM).

---

## 2. Cấu trúc Thư mục

```text
multi_agv_bottleneck_rl/
├── assets/
│   └── warehouse_bottleneck_scene.xml   # Scene MuJoCo 3D tham chiếu
├── configs/
│   └── train_heavy_rtx5070.yaml         # Siêu tham số PPO, môi trường & mạng GPU
├── envs/
│   ├── __init__.py
│   ├── mjcf_generator.py                # Bộ sinh XML MuJoCo động + domain randomization
│   ├── differential_agv_env.py          # Môi trường Gymnasium + EMA/Slew-Rate + UWB reset
│   ├── controllers_baseline.py          # Bộ điều khiển cổ điển Pure Pursuit + PID
│   ├── fast_vec_env.py                  # Multi-process VecEnv tối ưu bộ nhớ Windows
│   └── vec_worker.py                    # Worker thuần MuJoCo/NumPy (không nạp PyTorch DLL)
├── models/
│   ├── __init__.py
│   └── custom_feature_extractor.py      # Mạng Residual CNN + Residual MLP trên CUDA
├── results/
│   ├── benchmark_results.json           # Kết quả định lượng 50 episodes ngẫu nhiên
│   └── benchmark_rl_vs_pid.png          # Biểu đồ đối chứng 4 mô hình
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

## 3. Cài đặt & Hướng dẫn Chạy Nhanh

### Tạo môi trường Conda
```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt
```

### Kiểm tra Unit Test & Vật lý
```bash
python -m pytest tests/test_env_sanity.py -v
python scripts/01_verify_physics_and_baseline.py --n-envs 32
```

### Huấn luyện PPO Phân tán (hoặc `--resume`)
```bash
# Huấn luyện từ đầu 10,000,000 timesteps
python scripts/02_train_distributed_ppo.py --total-timesteps 10000000 --n-envs 48

# Huấn luyện nối tiếp từ checkpoint
python scripts/02_train_distributed_ppo.py --resume <path_to_checkpoint.zip> --total-timesteps 5000000 --n-envs 48
```

### Đánh giá 50 Episodes & Xuất Video 3D
```bash
python scripts/03_evaluate_and_benchmark.py --n-episodes 50
python scripts/04_render_3d_showcase.py
python scripts/04_render_3d_showcase.py --live3d
```

---

## 4. Kết quả Thực nghiệm (50 Randomized Episodes)

| Chỉ số đánh giá | PID Baseline | RL `2.13M` (Ablation 1)\* | RL `5.0M` (Ablation 2)\* | RL `10.0M` (Proposed) |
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

*\*Ghi chú: `RL 2.13M` và `RL 5.0M` là hai mốc Ablation được lưu ở cấu hình reward/môi trường của từng giai đoạn trước; `PID Baseline` và `RL 10.0M` cùng đánh giá trên cấu hình môi trường cuối.*

![Benchmark Results](results/benchmark_rl_vs_pid.png)
