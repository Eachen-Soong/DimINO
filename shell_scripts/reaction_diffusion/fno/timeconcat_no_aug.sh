#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "reaction_diffusion" \
  "fno" \
  "timeconcat_no_aug" \
  "configs/train/fno/reaction_diffusion_timeconcat_no_aug.yaml" \
  "configs/train/fno/reaction_diffusion_timeconcat_eval.yaml" \
  "3"
