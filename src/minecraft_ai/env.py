"""Minecraft environment wrappers for RL training.

Wraps MineStudio's MinecraftSim with Gymnasium-compatible interfaces
and adds observation/action processing for stable RL training.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

logger = logging.getLogger(__name__)


class MinecraftEnvWrapper(gym.Env):
    """Gymnasium wrapper around MineStudio's MinecraftSim.

    Handles:
    - Image observation preprocessing (resize, normalize)
    - Action space discretization for simpler RL
    - Reward shaping via CompositeRewardManager
    - Episode management and auto-reset
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    # Core discrete actions the agent can take
    ACTION_KEYS = [
        "forward",
        "back",
        "left",
        "right",
        "jump",
        "sneak",
        "sprint",
        "attack",
        "use",
    ]

    # Camera movement presets (pitch, yaw)
    CAMERA_PRESETS = [
        (0, 0),       # no movement
        (-5, 0),      # look up
        (5, 0),       # look down
        (0, -10),     # look left
        (0, 10),      # look right
        (-2, -5),     # look up-left
        (-2, 5),      # look up-right
        (2, -5),      # look down-left
        (2, 5),       # look down-right
    ]

    def __init__(
        self,
        image_width: int = 128,
        image_height: int = 128,
        max_episode_steps: int = 6000,
        action_type: str = "env",
        initial_commands: list[str] | None = None,
        reward_config: dict[str, Any] | None = None,
        seed: int | None = None,
    ):
        super().__init__()

        self.image_width = image_width
        self.image_height = image_height
        self.max_episode_steps = max_episode_steps
        self.action_type = action_type
        self.initial_commands = initial_commands or []
        self.reward_config = reward_config or {}
        self._seed = seed
        self.current_step = 0

        # Observation space: RGB image
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(image_height, image_width, 3),
            dtype=np.uint8,
        )

        # Action space: MultiDiscrete
        # [movement (9 dirs), camera (9 presets), action buttons (attack/use/jump/sneak/sprint)]
        self.action_space = spaces.MultiDiscrete([
            9,   # movement: none, forward, back, left, right, fwd+left, fwd+right, back+left, back+right
            len(self.CAMERA_PRESETS),  # camera preset
            2,   # attack
            2,   # use
            2,   # jump
            2,   # sneak
            2,   # sprint
        ])

        # Reward manager
        from minecraft_ai.rewards import CompositeRewardManager
        self.reward_manager = CompositeRewardManager(
            reward_events=self.reward_config.get("rewards"),
            survival_reward_per_step=self.reward_config.get("survival_reward_per_step", 0.001),
            health_loss_penalty=self.reward_config.get("health_loss_penalty", -0.5),
            death_penalty=self.reward_config.get("death_penalty", -10.0),
        )

        self._sim = None

    def _create_sim(self):
        """Lazily create the MineStudio simulator."""
        from minestudio.simulator import MinecraftSim
        from minestudio.simulator.callbacks import (
            CommandsCallback,
            FastResetCallback,
            RewardsCallback,
        )

        callbacks = [FastResetCallback()]

        if self.initial_commands:
            callbacks.append(CommandsCallback(commands=self.initial_commands))

        if self.reward_config.get("rewards"):
            callbacks.append(RewardsCallback(self.reward_config["rewards"]))

        self._sim = MinecraftSim(
            action_type=self.action_type,
            callbacks=callbacks,
        )

    def _process_obs(self, obs: dict[str, Any]) -> np.ndarray:
        """Extract and preprocess the POV image from observation."""
        pov = obs.get("pov", obs.get("rgb", None))
        if pov is None:
            # Return blank frame if no image
            return np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)

        if isinstance(pov, np.ndarray):
            if pov.shape[:2] != (self.image_height, self.image_width):
                pov = cv2.resize(pov, (self.image_width, self.image_height))
            return pov.astype(np.uint8)
        return np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)

    def _decode_action(self, action: np.ndarray) -> dict[str, Any]:
        """Convert discrete action indices to MineStudio action dict."""
        movement_idx = int(action[0])
        camera_idx = int(action[1])
        attack = int(action[2])
        use = int(action[3])
        jump = int(action[4])
        sneak = int(action[5])
        sprint = int(action[6])

        # Movement mapping
        forward = back = left = right = 0
        movement_map = {
            0: {},                                    # none
            1: {"forward": 1},                        # forward
            2: {"back": 1},                           # back
            3: {"left": 1},                           # left
            4: {"right": 1},                          # right
            5: {"forward": 1, "left": 1},             # forward+left
            6: {"forward": 1, "right": 1},            # forward+right
            7: {"back": 1, "left": 1},                # back+left
            8: {"back": 1, "right": 1},               # back+right
        }
        move = movement_map.get(movement_idx, {})
        forward = move.get("forward", 0)
        back = move.get("back", 0)
        left = move.get("left", 0)
        right = move.get("right", 0)

        camera_pitch, camera_yaw = self.CAMERA_PRESETS[camera_idx]

        env_action = {
            "forward": np.array([forward]),
            "back": np.array([back]),
            "left": np.array([left]),
            "right": np.array([right]),
            "jump": np.array([jump]),
            "sneak": np.array([sneak]),
            "sprint": np.array([sprint]),
            "attack": np.array([attack]),
            "use": np.array([use]),
            "camera": np.array([camera_pitch, camera_yaw], dtype=np.float32),
            "hotbar.1": np.array([0]),
            "hotbar.2": np.array([0]),
            "hotbar.3": np.array([0]),
            "hotbar.4": np.array([0]),
            "hotbar.5": np.array([0]),
            "hotbar.6": np.array([0]),
            "hotbar.7": np.array([0]),
            "hotbar.8": np.array([0]),
            "hotbar.9": np.array([0]),
        }
        return env_action

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reset the environment."""
        if self._sim is None:
            self._create_sim()

        self.current_step = 0
        self.reward_manager.reset()

        obs, info = self._sim.reset()
        processed_obs = self._process_obs(obs)
        return processed_obs, info

    def step(self, action: np.ndarray):
        """Execute one step in the environment."""
        self.current_step += 1
        env_action = self._decode_action(action)

        obs, env_reward, terminated, truncated, info = self._sim.step(env_action)

        # Combine environment reward with shaped rewards
        shaped_reward = self.reward_manager.compute_reward(obs, info)
        total_reward = env_reward + shaped_reward

        # Check episode limits
        if self.current_step >= self.max_episode_steps:
            truncated = True

        processed_obs = self._process_obs(obs)
        info["shaped_reward"] = shaped_reward
        info["env_reward"] = env_reward
        info["reward_stats"] = self.reward_manager.get_stats()

        return processed_obs, total_reward, terminated, truncated, info

    def render(self):
        """Return current frame for video recording."""
        if self._sim is not None and hasattr(self._sim, "render"):
            return self._sim.render()
        return None

    def close(self):
        """Clean up the simulator."""
        if self._sim is not None:
            self._sim.close()
            self._sim = None


class DummyMinecraftEnv(gym.Env):
    """A lightweight dummy environment for testing without Minecraft.

    Mimics the same observation and action spaces as MinecraftEnvWrapper
    so you can test the RL pipeline without running the actual game.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        image_width: int = 128,
        image_height: int = 128,
        max_episode_steps: int = 1000,
        **kwargs,
    ):
        super().__init__()
        self.image_width = image_width
        self.image_height = image_height
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(image_height, image_width, 3),
            dtype=np.uint8,
        )

        self.action_space = spaces.MultiDiscrete([9, 9, 2, 2, 2, 2, 2])

        # Simulated agent state
        self.pos = np.array([0.0, 64.0, 0.0])
        self.health = 20.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self.current_step = 0
        self.pos = np.array([0.0, 64.0, 0.0])
        self.health = 20.0
        obs = self._generate_obs()
        return obs, {}

    def step(self, action: np.ndarray):
        self.current_step += 1

        # Simulate movement
        movement_idx = int(action[0])
        if movement_idx == 1:
            self.pos[2] += 1  # forward
        elif movement_idx == 2:
            self.pos[2] -= 1  # back

        # Random events
        reward = 0.01  # survival reward
        terminated = False

        if np.random.random() < 0.01:
            reward += 1.0  # random "mining" event

        if np.random.random() < 0.005:
            self.health -= 1
            reward -= 0.5
            if self.health <= 0:
                terminated = True
                reward -= 10.0

        truncated = self.current_step >= self.max_episode_steps
        obs = self._generate_obs()
        info = {"pos": self.pos.copy(), "health": self.health}

        return obs, reward, terminated, truncated, info

    def _generate_obs(self) -> np.ndarray:
        """Generate a simple procedural observation."""
        obs = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
        # Sky (top half)
        obs[: self.image_height // 2, :] = [135, 206, 235]
        # Ground (bottom half)
        obs[self.image_height // 2 :, :] = [34, 139, 34]
        # Simple "sun" indicator based on step
        sun_x = int((self.current_step / self.max_episode_steps) * self.image_width)
        sun_y = self.image_height // 4
        r = 8
        y_min = max(0, sun_y - r)
        y_max = min(self.image_height, sun_y + r)
        x_min = max(0, sun_x - r)
        x_max = min(self.image_width, sun_x + r)
        obs[y_min:y_max, x_min:x_max] = [255, 255, 0]
        return obs

    def render(self):
        return self._generate_obs()

    def close(self):
        pass
