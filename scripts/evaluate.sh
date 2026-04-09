#!/bin/bash
# Evaluation script for trained Minecraft RL Agent
#
# Usage:
#   ./scripts/evaluate.sh checkpoints/minecraft_agent_final     # Evaluate
#   ./scripts/evaluate.sh checkpoints/minecraft_agent_final --record  # With video

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

MODEL_PATH="${1:?Error: Please provide model path as first argument}"
shift

echo "================================================"
echo "  Minecraft RL Agent - Evaluation"
echo "================================================"
echo ""

python -m minecraft_ai.evaluate \
    --model "$MODEL_PATH" \
    --dummy \
    "$@"
