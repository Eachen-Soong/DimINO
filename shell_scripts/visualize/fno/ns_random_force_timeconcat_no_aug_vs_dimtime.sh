#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-runs/visualizations/fno}"
HORIZON="${HORIZON:-}"
SAMPLE_INDEX="${SAMPLE_INDEX:-0}"
SHOW_ERRORS="${SHOW_ERRORS:-1}"

run_compare_checkpoints \
  "runs_old/ns_random_force/fno/timeconcat_no_aug/latest" \
  "runs_old/ns_contextual/fno/dimtime" \
  "${OUTPUT_DIR}/ns_random_force_timeconcat_no_aug_vs_dimtime.png" \
  "timeconcat_no_aug" \
  "dimtime" \
  "${HORIZON}" \
  "${SAMPLE_INDEX}" \
  "${SHOW_ERRORS}"
