"""Custom reward functions for Minecraft RL training.

Provides reward callbacks that integrate with MineStudio's callback system
to shape agent behavior toward useful Minecraft skills.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RewardEvent:
    """A single reward event definition."""

    event: str
    objects: list[str]
    reward: float
    identity: str
    max_reward_times: int
    count: int = 0

    def is_active(self) -> bool:
        return self.count < self.max_reward_times

    def trigger(self) -> float:
        if not self.is_active():
            return 0.0
        self.count += 1
        return self.reward

    def reset(self) -> None:
        self.count = 0


class SurvivalRewardTracker:
    """Tracks survival-related rewards: health, food, time alive."""

    def __init__(
        self,
        survival_reward_per_step: float = 0.001,
        health_loss_penalty: float = -0.5,
        death_penalty: float = -10.0,
    ):
        self.survival_reward_per_step = survival_reward_per_step
        self.health_loss_penalty = health_loss_penalty
        self.death_penalty = death_penalty
        self.prev_health: float = 20.0
        self.prev_food: float = 20.0
        self.steps_alive: int = 0

    def compute(self, obs: dict[str, Any]) -> float:
        """Compute survival reward from current observation."""
        reward = self.survival_reward_per_step
        self.steps_alive += 1

        # Health-based rewards
        current_health = obs.get("life_stats", {}).get("life", self.prev_health)
        if isinstance(current_health, (np.ndarray,)):
            current_health = float(current_health.item())

        health_delta = current_health - self.prev_health
        if health_delta < 0:
            reward += self.health_loss_penalty * abs(health_delta)
            logger.debug(f"Health loss: {health_delta}, penalty: {self.health_loss_penalty * abs(health_delta)}")

        # Death penalty
        if current_health <= 0:
            reward += self.death_penalty
            logger.info(f"Agent died after {self.steps_alive} steps")

        self.prev_health = current_health
        return reward

    def reset(self) -> None:
        self.prev_health = 20.0
        self.prev_food = 20.0
        self.steps_alive = 0


@dataclass
class CuriosityReward:
    """Intrinsic curiosity reward based on visited positions.

    Encourages the agent to explore new areas of the world.
    """

    exploration_bonus: float = 0.1
    grid_size: int = 4  # Discretize positions to this grid
    visited: set = field(default_factory=set)

    def compute(self, obs: dict[str, Any]) -> float:
        """Reward agent for visiting new grid cells."""
        location = obs.get("location_stats", {})
        x = location.get("xpos", 0)
        z = location.get("zpos", 0)

        if isinstance(x, np.ndarray):
            x = float(x.item())
        if isinstance(z, np.ndarray):
            z = float(z.item())

        grid_x = int(x) // self.grid_size
        grid_z = int(z) // self.grid_size
        cell = (grid_x, grid_z)

        if cell not in self.visited:
            self.visited.add(cell)
            return self.exploration_bonus
        return 0.0

    def reset(self) -> None:
        self.visited.clear()


class CompositeRewardManager:
    """Combines multiple reward sources into a single reward signal.

    Manages event-based rewards, survival rewards, and curiosity rewards.
    """

    def __init__(
        self,
        reward_events: list[dict[str, Any]] | None = None,
        survival_reward_per_step: float = 0.001,
        health_loss_penalty: float = -0.5,
        death_penalty: float = -10.0,
        exploration_bonus: float = 0.1,
    ):
        self.event_rewards: list[RewardEvent] = []
        if reward_events:
            for event_cfg in reward_events:
                self.event_rewards.append(RewardEvent(**event_cfg))

        self.survival_tracker = SurvivalRewardTracker(
            survival_reward_per_step=survival_reward_per_step,
            health_loss_penalty=health_loss_penalty,
            death_penalty=death_penalty,
        )

        self.curiosity = CuriosityReward(exploration_bonus=exploration_bonus)
        self.total_reward: float = 0.0
        self.episode_rewards: list[float] = []

    def compute_reward(self, obs: dict[str, Any], info: dict[str, Any]) -> float:
        """Compute total reward from all sources."""
        reward = 0.0

        # Survival reward
        reward += self.survival_tracker.compute(obs)

        # Curiosity reward
        reward += self.curiosity.compute(obs)

        self.total_reward += reward
        return reward

    def reset(self) -> None:
        """Reset all reward trackers for a new episode."""
        self.episode_rewards.append(self.total_reward)
        self.total_reward = 0.0
        for event in self.event_rewards:
            event.reset()
        self.survival_tracker.reset()
        self.curiosity.reset()

    def get_stats(self) -> dict[str, Any]:
        """Get reward statistics."""
        return {
            "total_reward": self.total_reward,
            "steps_alive": self.survival_tracker.steps_alive,
            "unique_cells_visited": len(self.curiosity.visited),
            "episode_rewards": self.episode_rewards[-10:] if self.episode_rewards else [],
        }
