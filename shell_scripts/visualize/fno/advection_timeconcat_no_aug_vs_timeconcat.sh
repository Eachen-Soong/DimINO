#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-runs/visualizations/fno}"
HORIZON="${HORIZON:-}"
SAMPLE_INDEX="${SAMPLE_INDEX:-0}"
SHOW_ERRORS="${SHOW_ERRORS:-1}"

run_compare_checkpoints \
  "runs_old/advection/fno/timeconcat_no_aug/latest" \
  "runs_old/advection/timeconcat_fno/" \
  "${OUTPUT_DIR}/advection_timeconcat_no_aug_vs_timeconcat.png" \
  "timeconcat_no_aug" \
  "timeconcat" \
  "${HORIZON}" \
  "${SAMPLE_INDEX}" \
  "${SHOW_ERRORS}"
