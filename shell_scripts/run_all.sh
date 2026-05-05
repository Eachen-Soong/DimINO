#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${ROOT_DIR}"

bash shell_scripts/advection/fno/timeconcat.sh
bash shell_scripts/advection/fno/dimtime.sh
bash shell_scripts/burgers/fno/timeconcat.sh
bash shell_scripts/burgers/fno/dimtime.sh
bash shell_scripts/reaction_diffusion/fno/timeconcat.sh
bash shell_scripts/reaction_diffusion/fno/dimtime.sh
bash shell_scripts/ns_random_force/fno/timeconcat.sh
bash shell_scripts/ns_random_force/fno/dimtime.sh
bash shell_scripts/ns_random_force/ffno/timeconcat.sh
bash shell_scripts/ns_random_force/ffno/dimtime.sh
bash shell_scripts/diffusion_reaction_2d/fno/timeconcat.sh
bash shell_scripts/diffusion_reaction_2d/fno/dimtime.sh
bash shell_scripts/diffusion_reaction_2d/ffno/timeconcat.sh
bash shell_scripts/diffusion_reaction_2d/ffno/dimtime.sh
