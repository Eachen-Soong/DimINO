#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

ensure_prepared_dataset \
  "configs/pipeline/advection.yaml" \
  "generated/time/advection_scale1/train.npz" \
  "generated/time/advection_full_eval/train.npz"
