#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "diffusion_reaction_2d" \
  "ffno" \
  "timeconcat_no_aug" \
  "configs/train/ffno/diffusion_reaction_2d_timeconcat_no_aug.yaml" \
  "configs/train/ffno/diffusion_reaction_2d_timeconcat_eval.yaml" \
  "1"
