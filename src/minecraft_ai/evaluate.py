"""Evaluation script for trained Minecraft RL agents.

Loads a trained model and runs evaluation episodes, optionally
recording video of the agent's gameplay.

Usage:
    # Evaluate with dummy environment
    python -m minecraft_ai.evaluate --model checkpoints/minecraft_agent_final --dummy

    # Evaluate with real Minecraft
    python -m minecraft_ai.evaluate --model checkpoints/minecraft_agent_final

    # Record evaluation videos
    python -m minecraft_ai.evaluate --model checkpoints/minecraft_agent_final --record
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from stable_baselines3 import PPO

from minecraft_ai.env import DummyMinecraftEnv, MinecraftEnvWrapper

console = Console()
logger = logging.getLogger("minecraft_ai")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def evaluate(args: argparse.Namespace) -> None:
    """Run evaluation episodes."""
    model_path = Path(args.model)
    if not model_path.exists() and not model_path.with_suffix(".zip").exists():
        console.print(f"[red]Model not found: {model_path}[/red]")
        return

    console.print(f"\n[bold green]Minecraft RL Agent - Evaluation[/bold green]")
    console.print(f"  Model: {model_path}")
    console.print(f"  Episodes: {args.episodes}")
    console.print(f"  Deterministic: {args.deterministic}\n")

    # Load model
    model = PPO.load(str(model_path))

    # Create environment
    if args.dummy:
        env = DummyMinecraftEnv(max_episode_steps=args.max_steps)
    else:
        env = MinecraftEnvWrapper(max_episode_steps=args.max_steps)

    # Video recording setup
    frames: list[np.ndarray] = []

    # Run episodes
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    episode_stats: list[dict] = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

            if args.record:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        episode_stats.append(info.get("reward_stats", {}))

        console.print(
            f"  Episode {ep + 1}/{args.episodes}: "
            f"reward={total_reward:.2f}, steps={steps}"
        )

    env.close()

    # Print summary
    console.print()
    table = Table(title="Evaluation Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Episodes", str(args.episodes))
    table.add_row("Mean Reward", f"{np.mean(episode_rewards):.2f}")
    table.add_row("Std Reward", f"{np.std(episode_rewards):.2f}")
    table.add_row("Min Reward", f"{np.min(episode_rewards):.2f}")
    table.add_row("Max Reward", f"{np.max(episode_rewards):.2f}")
    table.add_row("Mean Episode Length", f"{np.mean(episode_lengths):.0f}")

    console.print(table)

    # Save video if recorded
    if args.record and frames:
        video_dir = Path(args.video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / "evaluation.mp4"

        try:
            import cv2

            height, width = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 20, (width, height))
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            console.print(f"\n[green]Video saved to: {video_path}[/green]")
        except ImportError:
            console.print("[yellow]opencv-python required for video recording[/yellow]")


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Evaluate a trained Minecraft RL agent")
    parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Path to trained model",
    )
    parser.add_argument(
        "--episodes", "-n",
        type=int,
        default=10,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=6000,
        help="Max steps per episode",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic policy",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Use dummy environment",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record evaluation videos",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="./videos",
        help="Directory to save videos",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args()
    if args.stochastic:
        args.deterministic = False
    setup_logging(verbose=args.verbose)
    evaluate(args)


if __name__ == "__main__":
    main()
