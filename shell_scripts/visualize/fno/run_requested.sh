#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# bash "${SCRIPT_DIR}/advection_timeconcat_no_aug_vs_timeconcat.sh"
# bash "${SCRIPT_DIR}/burgers_timeconcat_no_aug_vs_dimtime.sh"
# bash "${SCRIPT_DIR}/reaction_diffusion_timeconcat_no_aug_vs_dimtime.sh"
bash "${SCRIPT_DIR}/ns_random_force_timeconcat_no_aug_vs_dimtime.sh"
bash "${SCRIPT_DIR}/diffusion_reaction_2d_timeconcat_no_aug_vs_dimtime.sh"
