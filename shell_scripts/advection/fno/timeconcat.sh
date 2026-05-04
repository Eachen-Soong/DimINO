#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "advection" \
  "fno" \
  "timeconcat" \
  "configs/train/fno/advection_timeconcat.yaml" \
  "configs/train/fno/advection_timeconcat_eval.yaml" \
  "1"
