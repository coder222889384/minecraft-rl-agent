"""Training script for the Minecraft RL agent.

Supports training with both the real Minecraft environment (via MineStudio)
and a dummy environment for testing the pipeline.

Usage:
    # Train with dummy environment (no Minecraft needed)
    python -m minecraft_ai.train --dummy

    # Train with real Minecraft environment
    python -m minecraft_ai.train --config configs/train_config.yaml

    # Train with custom parameters
    python -m minecraft_ai.train --dummy --total-timesteps 100000 --lr 0.001
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml
from rich.console import Console
from rich.logging import RichHandler

from minecraft_ai.agent import create_agent
from minecraft_ai.env import DummyMinecraftEnv, MinecraftEnvWrapper

console = Console()
logger = logging.getLogger("minecraft_ai")


def setup_logging(verbose: bool = False) -> None:
    """Configure rich logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def load_config(config_path: str | None) -> dict:
    """Load training configuration from YAML file."""
    if config_path is None:
        return {}

    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Config file not found: {config_path}, using defaults")
        return {}

    with open(path) as f:
        config = yaml.safe_load(f)

    return config or {}


def create_env(config: dict, dummy: bool = False):
    """Create training environment from config."""
    env_config = config.get("env", {})

    if dummy:
        logger.info("Using dummy Minecraft environment (no Minecraft required)")
        return DummyMinecraftEnv(
            image_width=env_config.get("image_width", 128),
            image_height=env_config.get("image_height", 128),
            max_episode_steps=env_config.get("max_episode_steps", 1000),
        )

    logger.info("Creating real Minecraft environment via MineStudio")
    return MinecraftEnvWrapper(
        image_width=env_config.get("image_width", 128),
        image_height=env_config.get("image_height", 128),
        max_episode_steps=env_config.get("max_episode_steps", 6000),
        action_type=env_config.get("action_type", "env"),
        initial_commands=env_config.get("initial_commands"),
        reward_config=env_config,
        seed=env_config.get("seed"),
    )


def train(args: argparse.Namespace) -> None:
    """Main training loop."""
    config = load_config(args.config)

    # Override config with CLI arguments
    train_config = config.get("training", {})
    if args.total_timesteps:
        train_config["total_timesteps"] = args.total_timesteps
    if args.lr:
        train_config["learning_rate"] = args.lr
    if args.batch_size:
        train_config["batch_size"] = args.batch_size

    # Create directories
    checkpoint_dir = Path(train_config.get("checkpoint_dir", "./checkpoints"))
    log_dir = Path(train_config.get("log_dir", "./logs"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create environments
    env = create_env(config, dummy=args.dummy)
    eval_env = create_env(config, dummy=args.dummy) if args.eval else None

    console.print("\n[bold green]Minecraft RL Agent - Training[/bold green]")
    console.print(f"  Environment: {'Dummy' if args.dummy else 'Minecraft (MineStudio)'}")
    console.print(f"  Algorithm: PPO")
    console.print(f"  Total timesteps: {train_config.get('total_timesteps', 1_000_000):,}")
    console.print(f"  Learning rate: {train_config.get('learning_rate', 3e-4)}")
    console.print(f"  Checkpoints: {checkpoint_dir}")
    console.print(f"  Logs: {log_dir}\n")

    # Create agent
    model, callbacks = create_agent(env, train_config, eval_env=eval_env)

    # Setup wandb if configured
    wandb_config = train_config.get("wandb", {})
    if wandb_config.get("enabled", False):
        try:
            import wandb
            wandb.init(
                project=wandb_config.get("project", "minecraft-rl-agent"),
                entity=wandb_config.get("entity"),
                config=config,
                sync_tensorboard=True,
            )
            logger.info("W&B logging enabled")
        except ImportError:
            logger.warning("wandb not installed, skipping W&B logging")

    # Train
    try:
        console.print("[bold]Starting training...[/bold]\n")
        model.learn(
            total_timesteps=train_config.get("total_timesteps", 1_000_000),
            callback=callbacks,
            progress_bar=True,
        )
        console.print("\n[bold green]Training complete![/bold green]")

        # Save final model
        final_path = checkpoint_dir / "minecraft_agent_final"
        model.save(str(final_path))
        console.print(f"Final model saved to: {final_path}")

    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
        interrupt_path = checkpoint_dir / "minecraft_agent_interrupted"
        model.save(str(interrupt_path))
        console.print(f"Interrupted model saved to: {interrupt_path}")

    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Train a Minecraft RL agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training config YAML (default: configs/train_config.yaml)",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Use dummy environment (no Minecraft needed)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Enable evaluation during training",
    )
    parser.add_argument(
        "--total-timesteps", "-t",
        type=int,
        default=None,
        help="Override total training timesteps",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )

    args = parser.parse_args()
    setup_logging(verbose=args.verbose)
    train(args)


if __name__ == "__main__":
    main()
