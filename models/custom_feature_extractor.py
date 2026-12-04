"""Custom GPU-accelerated multi-modal Residual CNN + Residual MLP feature extractor."""

from typing import Dict, Sequence

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class _ResConvBlock(nn.Module):
    """2D residual convolutional block with BatchNorm2d and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class _ResMlpBlock(nn.Module):
    """Residual MLP block with LayerNorm and SiLU."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ResidualMultiModalExtractor(BaseFeaturesExtractor):
    """Fuses 84x84 uint8 overhead RGB camera and kinematic state_vec on GPU.

    Expects Dict observation with:
      - "overhead_cam": uint8 tensor of shape (B, C, H, W) after SB3 VecTransposeImage
      - "state_vec": float32 tensor of shape (B, state_dim)
    Converts image to float32 / 255.0 directly on GPU to minimize CPU/RAM overhead.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        img_channels: Sequence[int] = (64, 128, 256, 256),
        img_embed_dim: int = 512,
        state_hidden_dims: Sequence[int] = (256, 512, 512),
        features_dim: int = 512,
    ) -> None:
        super().__init__(observation_space, features_dim=features_dim)

        cam_space = observation_space.spaces["overhead_cam"]
        state_space = observation_space.spaces["state_vec"]
        in_channels = cam_space.shape[0]
        state_dim = state_space.shape[0]

        # Deep 4-stage Residual CNN for overhead camera (ResNet stem /4 before heavy blocks)
        c1, c2, c3, c4 = img_channels
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            _ResConvBlock(c1),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            _ResConvBlock(c2),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.SiLU(inplace=True),
            _ResConvBlock(c3),
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(c4 * 4, img_embed_dim),
            nn.LayerNorm(img_embed_dim),
            nn.SiLU(inplace=True),
        )

        # Deep 3-layer Residual MLP for state_vec
        s1, s2, s3 = state_hidden_dims
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, s1),
            nn.LayerNorm(s1),
            nn.SiLU(inplace=True),
            nn.Linear(s1, s2),
            nn.LayerNorm(s2),
            nn.SiLU(inplace=True),
            _ResMlpBlock(s2),
            nn.Linear(s2, s3),
            nn.LayerNorm(s3),
            nn.SiLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Linear(img_embed_dim + s3, features_dim),
            nn.LayerNorm(features_dim),
            nn.SiLU(inplace=True),
            _ResMlpBlock(features_dim),
        )

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        if observations["overhead_cam"].is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                img = observations["overhead_cam"].float() * (1.0 / 255.0)
                state = observations["state_vec"].float()
                img_feat = self.cnn(img)
                state_feat = self.state_mlp(state)
                out = self.fusion(torch.cat([img_feat, state_feat], dim=-1))
            return out.float()
        img = observations["overhead_cam"].float() * (1.0 / 255.0)
        state = observations["state_vec"].float()
        img_feat = self.cnn(img)
        state_feat = self.state_mlp(state)
        return self.fusion(torch.cat([img_feat, state_feat], dim=-1))
