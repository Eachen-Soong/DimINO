#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "advection" \
  "fno" \
  "dimtime" \
  "configs/train/fno/advection_dimtime.yaml" \
  "configs/train/fno/advection_dimtime_eval.yaml" \
  "0"
