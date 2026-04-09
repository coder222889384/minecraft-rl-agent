#!/bin/bash
# Training script for Minecraft RL Agent
#
# Usage:
#   ./scripts/train.sh              # Train with dummy env (quick test)
#   ./scripts/train.sh --real       # Train with real Minecraft
#   ./scripts/train.sh --real -t 5000000  # Train longer

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Default: use dummy environment
USE_DUMMY="--dummy"
EXTRA_ARGS=""

for arg in "$@"; do
    case $arg in
        --real)
            USE_DUMMY=""
            shift
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $arg"
            ;;
    esac
done

echo "================================================"
echo "  Minecraft RL Agent - Training"
echo "================================================"
echo ""

# Create output directories
mkdir -p checkpoints logs videos

# Run training
python -m minecraft_ai.train \
    --config configs/train_config.yaml \
    --eval \
    $USE_DUMMY \
    $EXTRA_ARGS
