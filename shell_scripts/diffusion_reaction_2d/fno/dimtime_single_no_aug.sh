#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "diffusion_reaction_2d" \
  "fno" \
  "dimtime_single_no_aug" \
  "configs/train/fno/diffusion_reaction_2d_dimtime_single_no_aug.yaml" \
  "configs/train/fno/diffusion_reaction_2d_dimtime_single_eval.yaml" \
  "2"
