#!/bin/bash
#SBATCH --job-name=afvrl-sft
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm/%x-%j.out
# LoRA SFT of a base model on verified agent transcripts, inside rl.sif.
#   DATA=data/sft/c-v2 OUT=sft-c-v2 [MODEL=qwen3-8b] [EPOCHS=3] make sft
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ./env.sh

DATA="${DATA:?DATA not set (e.g. data/sft/c-v2)}"
OUT="${OUT:?OUT not set (e.g. sft-c-v2)}"
MODEL="${MODEL:-qwen3-8b}"
EPOCHS="${EPOCHS:-3}"
echo "[sft] data=${DATA} model=${MODEL} out=${OUT} epochs=${EPOCHS} node=$(hostname)"
bash scripts/audit_home.sh start

ctr rl bash -c \
  "PYTHONPATH=src:\${PYTHONPATH:-} python -m agentic_fvrl.train.sft --data '${DATA}' --model '${MODEL}' --out '${OUT}' --epochs '${EPOCHS}'"
bash scripts/audit_home.sh check
