#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "burgers" \
  "fno" \
  "dimtime_single" \
  "configs/train/fno/burgers_dimtime_single.yaml" \
  "configs/train/fno/burgers_dimtime_single_eval.yaml" \
  "0"
