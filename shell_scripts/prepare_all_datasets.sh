#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${ROOT_DIR}"

bash shell_scripts/advection/prepare_data.sh
bash shell_scripts/burgers/prepare_data.sh
bash shell_scripts/reaction_diffusion/prepare_data.sh
bash shell_scripts/ns_random_force/prepare_data.sh
bash shell_scripts/diffusion_reaction_2d/prepare_data.sh
