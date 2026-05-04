#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

ensure_prepared_dataset \
  "configs/pipeline/reaction_diffusion.yaml" \
  "generated/time/reaction_diffusion_scale1/train.npz" \
  "generated/time/reaction_diffusion_full_eval/train.npz"
