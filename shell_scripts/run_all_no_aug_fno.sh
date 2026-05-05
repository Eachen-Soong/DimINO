#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${ROOT_DIR}"

bash shell_scripts/advection/fno/timeconcat_no_aug.sh
bash shell_scripts/advection/fno/dimtime_no_aug.sh
bash shell_scripts/burgers/fno/timeconcat_no_aug.sh
bash shell_scripts/burgers/fno/dimtime_no_aug.sh
bash shell_scripts/reaction_diffusion/fno/timeconcat_no_aug.sh
bash shell_scripts/reaction_diffusion/fno/dimtime_no_aug.sh
bash shell_scripts/ns_random_force/fno/timeconcat_no_aug.sh
bash shell_scripts/ns_random_force/fno/dimtime_no_aug.sh
bash shell_scripts/ns_random_force/ffno/timeconcat_no_aug.sh
bash shell_scripts/ns_random_force/ffno/dimtime_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/fno/timeconcat_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/fno/dimtime_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/ffno/timeconcat_no_aug.sh
bash shell_scripts/diffusion_reaction_2d/ffno/dimtime_no_aug.sh
