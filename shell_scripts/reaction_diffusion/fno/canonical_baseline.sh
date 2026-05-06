#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "reaction_diffusion" \
  "fno" \
  "canonical_baseline" \
  "configs/train/fno/reaction_diffusion_canonical_baseline.yaml" \
  "configs/train/fno/reaction_diffusion_canonical_baseline_eval.yaml" \
  "2"
