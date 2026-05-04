#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "diffusion_reaction_2d" \
  "wno" \
  "timeconcat" \
  "configs/train/wno/diffusion_reaction_2d_timeconcat.yaml" \
  "" \
  "5"
