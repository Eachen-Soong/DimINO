#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${ROOT_DIR}"

# bash shell_scripts/ns_random_force/crop/timeconcat_no_aug.sh
# bash shell_scripts/ns_random_force/crop/dimtime_no_aug.sh
# bash shell_scripts/ns_random_force/lsm/timeconcat_no_aug.sh
# bash shell_scripts/ns_random_force/lsm/dimtime_no_aug.sh
# bash shell_scripts/ns_random_force/ffno/timeconcat_no_aug.sh
# bash shell_scripts/ns_random_force/ffno/dimtime_no_aug.sh
# bash shell_scripts/ns_random_force/wno/timeconcat_no_aug.sh
# bash shell_scripts/ns_random_force/wno/dimtime_no_aug.sh
# bash shell_scripts/diffusion_reaction_2d/crop/timeconcat_no_aug.sh
# bash shell_scripts/diffusion_reaction_2d/crop/dimtime_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/lsm/timeconcat_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/lsm/dimtime_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/ffno/timeconcat_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/ffno/dimtime_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/wno/timeconcat_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/wno/dimtime_no_aug.sh
