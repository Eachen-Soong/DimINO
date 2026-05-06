#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "ns_random_force" \
  "fno" \
  "timeconcat_single_no_aug" \
  "configs/train/fno/ns_random_force_timeconcat_single_no_aug.yaml" \
  "" \
  "2"
