#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "diffusion_reaction_2d" \
  "fno" \
  "canonical_baseline" \
  "configs/train/fno/diffusion_reaction_2d_canonical_baseline.yaml" \
  "configs/train/fno/diffusion_reaction_2d_canonical_baseline_eval.yaml" \
  "5"
