"""RL Agent implementation for Minecraft.

Provides a configurable PPO agent with CNN feature extraction,
designed for visual Minecraft observations.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

logger = logging.getLogger(__name__)


class MinecraftCNN(BaseFeaturesExtractor):
    """Custom CNN feature extractor for Minecraft observations.

    Uses a deeper architecture than the default NatureCNN to better
    capture the visual complexity of Minecraft's 3D world.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 512):
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[2]  # HWC format

        self.cnn = nn.Sequential(
            # Block 1: 128x128 -> 32x32
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(32),

            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),

            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),

            # Block 4: 8x8 -> 4x4
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Flatten(),
        )

        # Compute the flattened size
        with torch.no_grad():
            sample = torch.zeros(1, n_input_channels, *observation_space.shape[:2])
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # SB3 provides observations in (B, H, W, C) format, convert to (B, C, H, W)
        if observations.dim() == 4 and observations.shape[-1] in (1, 3):
            observations = observations.permute(0, 3, 1, 2)
        # Normalize to [0, 1]
        observations = observations.float() / 255.0
        return self.linear(self.cnn(observations))


class ImpalaCNN(BaseFeaturesExtractor):
    """IMPALA-style CNN with residual blocks.

    More powerful than NatureCNN, used in OpenAI's VPT and other
    Minecraft RL papers.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 512):
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[2]

        self.block1 = self._make_block(n_input_channels, 16)
        self.block2 = self._make_block(16, 32)
        self.block3 = self._make_block(32, 64)

        self.flatten = nn.Flatten()

        # Compute flattened size
        with torch.no_grad():
            sample = torch.zeros(1, n_input_channels, *observation_space.shape[:2])
            n_flatten = self.flatten(self.block3(self.block2(self.block1(sample)))).shape[1]

        self.fc = nn.Sequential(
            nn.ReLU(),
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def _make_block(self, in_channels: int, out_channels: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ResidualBlock(out_channels),
            ResidualBlock(out_channels),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.dim() == 4 and observations.shape[-1] in (1, 3):
            observations = observations.permute(0, 3, 1, 2)
        observations = observations.float() / 255.0
        x = self.block1(observations)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flatten(x)
        return self.fc(x)


class ResidualBlock(nn.Module):
    """Residual block for IMPALA CNN."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = nn.functional.relu(x)
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.conv2(x)
        return x + residual


class RewardLoggingCallback(BaseCallback):
    """Callback for logging custom reward statistics during training."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []

    def _on_step(self) -> bool:
        # Log custom info from environment
        for info in self.locals.get("infos", []):
            if "reward_stats" in info:
                stats = info["reward_stats"]
                self.logger.record("custom/total_shaped_reward", stats.get("total_reward", 0))
                self.logger.record("custom/steps_alive", stats.get("steps_alive", 0))
                self.logger.record("custom/cells_explored", stats.get("unique_cells_visited", 0))
        return True


def create_agent(
    env: Any,
    config: dict[str, Any],
    eval_env: Any | None = None,
) -> tuple[PPO, list[BaseCallback]]:
    """Create a PPO agent with the specified configuration.

    Args:
        env: Training environment (Gymnasium compatible).
        config: Training configuration dict.
        eval_env: Optional evaluation environment.

    Returns:
        Tuple of (PPO model, list of callbacks).
    """
    # Select feature extractor
    fe_config = config.get("features_extractor", {})
    architecture = fe_config.get("architecture", "nature_cnn")
    features_dim = fe_config.get("features_dim", 512)

    if architecture == "impala_cnn":
        policy_kwargs = {
            "features_extractor_class": ImpalaCNN,
            "features_extractor_kwargs": {"features_dim": features_dim},
        }
    elif architecture == "custom" or architecture == "nature_cnn":
        policy_kwargs = {
            "features_extractor_class": MinecraftCNN,
            "features_extractor_kwargs": {"features_dim": features_dim},
        }
    else:
        policy_kwargs = {}

    # Configure tensorboard logging
    log_dir = config.get("log_dir", "./logs")
    tensorboard_log = log_dir if config.get("tensorboard", True) else None

    model = PPO(
        policy="CnnPolicy",
        env=env,
        learning_rate=config.get("learning_rate", 3e-4),
        n_steps=config.get("n_steps", 2048),
        batch_size=config.get("batch_size", 64),
        n_epochs=config.get("n_epochs", 10),
        gamma=config.get("gamma", 0.999),
        gae_lambda=config.get("gae_lambda", 0.95),
        clip_range=config.get("clip_range", 0.2),
        ent_coef=config.get("ent_coef", 0.01),
        vf_coef=config.get("vf_coef", 0.5),
        max_grad_norm=config.get("max_grad_norm", 0.5),
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        verbose=1,
        seed=config.get("seed"),
    )

    # Create callbacks
    callbacks: list[BaseCallback] = [RewardLoggingCallback()]

    # Checkpoint callback
    checkpoint_dir = config.get("checkpoint_dir", "./checkpoints")
    save_freq = config.get("save_freq", 50000)
    callbacks.append(
        CheckpointCallback(
            save_freq=save_freq,
            save_path=checkpoint_dir,
            name_prefix="minecraft_agent",
        )
    )

    # Evaluation callback
    if eval_env is not None:
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(Path(checkpoint_dir) / "best"),
                log_path=log_dir,
                eval_freq=save_freq,
                n_eval_episodes=5,
                deterministic=True,
            )
        )

    logger.info(
        f"Created PPO agent with {architecture} CNN, "
        f"lr={config.get('learning_rate', 3e-4)}, "
        f"features_dim={features_dim}"
    )

    return model, callbacks
