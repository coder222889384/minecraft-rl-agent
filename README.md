# Minecraft RL Agent

A reinforcement learning AI that learns to play Minecraft autonomously using PPO (Proximal Policy Optimization) and CNN-based visual perception.

Built on [MineStudio](https://github.com/CraftJarvis/MineStudio) for Minecraft simulation and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for RL training.

## Features

- **PPO with CNN Vision**: The agent learns directly from pixel observations using custom CNN architectures (NatureCNN or IMPALA-style residual networks)
- **Reward Shaping**: Composite reward system combining:
  - Task rewards (mining, crafting, combat)
  - Survival rewards (staying alive, health management)
  - Curiosity rewards (exploration bonuses for visiting new areas)
- **Configurable Training**: YAML-based configuration for all hyperparameters
- **Dummy Environment**: Test the full RL pipeline without Minecraft installed
- **TensorBoard & W&B**: Built-in logging for training monitoring
- **Evaluation Tools**: Run evaluation episodes with optional video recording

## Architecture

```
Minecraft World (MineStudio)
        │
        ▼
┌─────────────────────┐
│  MinecraftEnvWrapper │  ← Gym-compatible wrapper
│  - Image processing  │
│  - Action decoding   │
│  - Reward shaping    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   PPO Agent (SB3)    │
│  ┌───────────────┐   │
│  │  CNN Encoder   │   │  ← MinecraftCNN or ImpalaCNN
│  │  (128x128 RGB) │   │
│  └───────┬───────┘   │
│          ▼           │
│  ┌───────────────┐   │
│  │ Policy + Value │   │  ← Actor-Critic heads
│  └───────────────┘   │
└─────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10
- Conda (recommended)
- JDK 8 (for Minecraft, not needed for dummy environment)

### Installation

```bash
# Clone the repo
git clone https://github.com/coder222889384/minecraft-rl-agent.git
cd minecraft-rl-agent

# Create conda environment
conda create -n minecraft-ai python=3.10 -y
conda activate minecraft-ai

# For real Minecraft training, install JDK 8:
# conda install --channel=conda-forge openjdk=8 -y

# Install the package
pip install -e .
```

### Train (Dummy Environment - No Minecraft Needed)

```bash
# Quick training run with dummy environment
python -m minecraft_ai.train --dummy --total-timesteps 50000

# Or use the shell script
chmod +x scripts/train.sh
./scripts/train.sh
```

### Train (Real Minecraft)

```bash
# Install JDK 8 and rendering dependencies first
conda install --channel=conda-forge openjdk=8 -y
sudo apt install -y xvfb mesa-utils libegl1-mesa libgl1-mesa-dev libglu1-mesa-dev

# Train with real Minecraft
xvfb-run python -m minecraft_ai.train --config configs/train_config.yaml
```

### Evaluate

```bash
# Evaluate a trained model
python -m minecraft_ai.evaluate --model checkpoints/minecraft_agent_final --dummy

# Record evaluation video
python -m minecraft_ai.evaluate --model checkpoints/minecraft_agent_final --dummy --record
```

### Monitor Training

```bash
# Launch TensorBoard
tensorboard --logdir logs/
```

## Configuration

All training parameters are in `configs/train_config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training.total_timesteps` | 1,000,000 | Total training steps |
| `training.learning_rate` | 0.0003 | PPO learning rate |
| `training.gamma` | 0.999 | Discount factor |
| `training.n_steps` | 2048 | Steps per rollout |
| `training.batch_size` | 64 | Minibatch size |
| `env.image_width/height` | 128 | Observation resolution |
| `env.max_episode_steps` | 6000 | Max steps per episode |

## Reward System

The agent receives rewards from multiple sources:

| Source | Examples | Reward |
|--------|----------|--------|
| Mining | Wood, stone, ores | +0.5 to +5.0 |
| Crafting | Tools, planks | +2.0 to +10.0 |
| Combat | Kill hostiles | +8.0 |
| Survival | Per step alive | +0.001 |
| Exploration | New grid cell | +0.1 |
| Health loss | Per HP lost | -0.5 |
| Death | Agent dies | -10.0 |

## Project Structure

```
minecraft-rl-agent/
├── configs/
│   └── train_config.yaml      # Training configuration
├── src/minecraft_ai/
│   ├── __init__.py
│   ├── agent.py               # PPO agent + CNN architectures
│   ├── env.py                 # Environment wrappers
│   ├── evaluate.py            # Evaluation script
│   ├── rewards.py             # Reward functions
│   ├── train.py               # Training script
│   └── utils.py               # Utilities
├── scripts/
│   ├── train.sh               # Training shell script
│   └── evaluate.sh            # Evaluation shell script
├── pyproject.toml             # Project config & dependencies
└── README.md
```

## Next Steps

- [ ] Train for 10M+ steps on real Minecraft for meaningful behavior
- [ ] Add imitation learning from human demonstrations (MineRL dataset)
- [ ] Implement hierarchical RL for long-horizon tasks (e.g., obtain diamond)
- [ ] Add multi-task curriculum learning
- [ ] Fine-tune a pre-trained VPT model with RL

## References

- [MineStudio](https://github.com/CraftJarvis/MineStudio) - Minecraft AI development framework
- [MineRL](https://minerl.io/) - Minecraft RL competition & dataset
- [OpenAI VPT](https://openai.com/research/vpt) - Video PreTraining for Minecraft
- [MineDojo](https://minedojo.org/) - Open-ended Minecraft AI framework
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) - RL algorithms

## License

MIT
