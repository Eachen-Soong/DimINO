#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "diffusion_reaction_2d" \
  "lsm" \
  "canonical_baseline" \
  "configs/train/lsm/diffusion_reaction_2d_canonical_baseline.yaml" \
  "" \
  "6"
