#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "reaction_diffusion" \
  "fno" \
  "timeconcat" \
  "configs/train/fno/reaction_diffusion_timeconcat.yaml" \
  "configs/train/fno/reaction_diffusion_timeconcat_eval.yaml" \
  "3"
