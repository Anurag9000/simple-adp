#!/usr/bin/env bash
# Vision suite with the additive CNN(1-5) -> FCN ADP family enabled.
# Runs it alongside the existing V01-V11 vision families.
# Default dataset is the offline toy smoke set; pass --dataset-suites to override,
# e.g. --dataset-suites vision:fashion_mnist
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SIMPLE_ADP_ENABLE_VISION=1
export SIMPLE_ADP_ENABLE_CNN_FCN=1
exec "$SCRIPT_DIR/simple-adp-suite.sh" \
  --set 'tasks=["vision"]' --set 'run_hardness_screen=false' \
  --dataset-suites vision:toy "$@"
