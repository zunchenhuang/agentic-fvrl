#!/usr/bin/env bash
#SBATCH --job-name=proofrl-stage
#SBATCH --partition=staging
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=runs/slurm/%x-%j.out
# Staging on the `staging` partition (has internet, unlike compute nodes).
# Submit from PROJ_ROOT:   mkdir -p runs/slurm && sbatch slurm/stage.sbatch [step]
# Default step is `all`; every step is idempotent, so resubmitting resumes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PROJ_ONLINE=1
# shellcheck source=../env.sh
source ./env.sh
proj_fake_home
bash scripts/stage.sh "${1:-all}"
