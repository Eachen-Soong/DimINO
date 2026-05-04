#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "diffusion_reaction_2d" \
  "crop" \
  "dimtime" \
  "configs/train/crop/diffusion_reaction_2d_dimtime.yaml" \
  "" \
  "0"
