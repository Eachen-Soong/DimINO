#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

ensure_prepared_dataset \
  "configs/pipeline/ns_random_force.yaml" \
  "_generated/time/ns_random_force_scale1/train/x.npy" \
  "_generated/time/ns_random_force_scale1/test/x.npy"
