#!/usr/bin/env bash
#SBATCH --job-name=afvrl-cpu
#SBATCH --partition=cbuild
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x-%j.out
# Run CPU-only make targets on cbuild (1 SBU per core-hour; 16 cores x 2 h <= 32 SBU),
# instead of loading the login node. Examples, from PROJ_ROOT:
#   mkdir -p runs/slurm
#   sbatch slurm/cpu.sbatch smoke-checkers
#   sbatch slurm/cpu.sbatch agent-dry-real
#   sbatch slurm/cpu.sbatch test
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# shellcheck source=../env.sh
source ./env.sh
proj_fake_home
target="${1:?usage: sbatch slurm/cpu.sbatch <make-target>}"
echo "[cpu] $(hostname) ${SLURM_CPUS_PER_TASK:-?} cores: make ${target}"
make "${target}"
