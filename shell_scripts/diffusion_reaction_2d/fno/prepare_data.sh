#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../_common.sh"

ensure_prepared_dataset \
  "configs/pipeline/diffusion_reaction_2d.yaml" \
  "generated/time/diffusion_reaction_2d_scale1/train.npz" \
  "generated/time/diffusion_reaction_2d_full_eval/train.npz"
