#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${ROOT_DIR}"

bash shell_scripts/advection/fno/canonical_baseline.sh
bash shell_scripts/burgers/fno/canonical_baseline.sh
bash shell_scripts/reaction_diffusion/fno/canonical_baseline.sh
bash shell_scripts/ns_random_force/fno/canonical_baseline.sh
bash shell_scripts/ns_random_force/crop/canonical_baseline.sh
bash shell_scripts/ns_random_force/lsm/canonical_baseline.sh
bash shell_scripts/diffusion_reaction_2d/fno/canonical_baseline.sh
bash shell_scripts/diffusion_reaction_2d/crop/canonical_baseline.sh
bash shell_scripts/diffusion_reaction_2d/lsm/canonical_baseline.sh
