#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

run_train_and_optional_eval \
  "ns_random_force" \
  "crop" \
  "canonical_baseline" \
  "configs/train/crop/ns_random_force_canonical_baseline.yaml" \
  "" \
  "0"
