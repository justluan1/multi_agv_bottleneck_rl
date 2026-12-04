"""Sanity unit tests for DifferentialAGVBottleneckEnv and GPU ResidualMultiModalExtractor."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.differential_agv_env import DifferentialAGVBottleneckEnv
from models.custom_feature_extractor import ResidualMultiModalExtractor


def test_observation_and_action_spaces() -> None:
    """Verify Dict observation shapes/dtypes and action bounds."""
    env = DifferentialAGVBottleneckEnv(seed=42)
    try:
        obs, info = env.reset(seed=42)
        assert set(obs.keys()) == {"overhead_cam", "state_vec"}
        assert obs["overhead_cam"].shape == (84, 84, 3)
        assert obs["overhead_cam"].dtype == np.uint8
        assert obs["state_vec"].shape == (29,)
        assert obs["state_vec"].dtype == np.float32
        assert np.all(np.isfinite(obs["state_vec"]))
        assert env.action_space.shape == (2,)
        assert np.allclose(env.action_space.low, -1.0)
        assert np.allclose(env.action_space.high, 1.0)
        assert "ego_mass" in info and "slip_mu" in info

        next_obs, rew, term, trunc, step_info = env.step(np.array([0.8, 0.8], dtype=np.float32))
        assert next_obs["overhead_cam"].dtype == np.uint8
        assert np.isfinite(rew)
        assert isinstance(term, bool) and isinstance(trunc, bool)
        assert "odom_drift" in step_info
    finally:
        env.close()


def test_gpu_feature_extractor_forward() -> None:
    """Verify ResidualMultiModalExtractor handles uint8->float32 GPU forward cleanly."""
    env = DifferentialAGVBottleneckEnv(seed=7)
    try:
        from gymnasium import spaces

        obs_space = spaces.Dict(
            {
                "overhead_cam": spaces.Box(0, 255, shape=(3, 84, 84), dtype=np.uint8),
                "state_vec": env.observation_space.spaces["state_vec"],
            }
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extractor = ResidualMultiModalExtractor(obs_space).to(device)
        batch = {
            "overhead_cam": torch.randint(0, 256, (16, 3, 84, 84), dtype=torch.uint8, device=device),
            "state_vec": torch.randn((16, 29), dtype=torch.float32, device=device),
        }
        with torch.no_grad():
            feat = extractor(batch)
        assert feat.shape == (16, 512)
        assert torch.all(torch.isfinite(feat))
    finally:
        env.close()


def test_slip_zone_and_uwb_anchor_logic() -> None:
    """Verify slip zone friction overrides and UWB anchor zone boundaries."""
    env = DifferentialAGVBottleneckEnv(seed=11)
    try:
        env.reset(seed=11)
        assert env._in_slip_zone(-2.8, 0.0) is True
        assert env._in_slip_zone(1.7, 0.0) is True
        assert env._in_slip_zone(-0.5, 0.0) is False
        assert env._in_anchor_zone(-0.5, 0.0) is True
        assert env._in_anchor_zone(-2.8, 0.0) is False
        assert 0.15 <= env._current_slip_mu <= 0.25
        assert 15.0 <= env._current_ego_mass <= 60.0
    finally:
        env.close()
