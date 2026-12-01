#!/bin/bash
#SBATCH --job-name=afvrl-grpo
#SBATCH --partition=gpu_h100
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=runs/slurm/%x-%j.out
# GRPO: vLLM (GPU 0, runtime LoRA) + trainer server (GPU 1) + orchestrator (host).
#   RUN=grpo-c-v1 BASE=sft/sft-c-v2/merged STEPS=30 make grpo
# Resubmitting the same RUN continues from the last finished step.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ./env.sh

RUN="${RUN:?RUN not set (e.g. grpo-c-v1)}"
BASE="${BASE:?BASE not set (path under models/, e.g. sft/sft-c-v2/merged)}"
STEPS="${STEPS:-30}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
LORA_R="${LORA_R:-32}"
EXTRA="${GRPO_ARGS:-}"               # any other orchestrator flags, e.g. "--beta 0 --lr 1e-5"

base_dir="${PROJ_MODELS}/${BASE}"
[[ -f "${base_dir}/config.json" ]] || { echo "missing ${base_dir}" >&2; exit 1; }
py="${PROJ_VENVS}/gateway/bin/python"
run_dir="${PROJ_RUNS}/grpo/${RUN}"
mkdir -p "${run_dir}"
echo "[grpo] run=${RUN} base=${BASE} steps=${STEPS} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?}"
bash scripts/audit_home.sh start

IFS=',' read -r -a gpu <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
vport="$(free_port)"; tport="$(free_port)"

CUDA_VISIBLE_DEVICES="${gpu[0]}" ctr rl env VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
  vllm serve "${base_dir}" --served-model-name base \
    --host 127.0.0.1 --port "${vport}" --max-model-len "${MAX_MODEL_LEN}" --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --max-num-seqs 64 \
    --enable-lora --max-lora-rank "${LORA_R}" --max-loras 2 \
    >> "${run_dir}/vllm.log" 2>&1 &
vllm_pid=$!
CUDA_VISIBLE_DEVICES="${gpu[1]}" ctr rl bash -c \
  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src:\${PYTHONPATH:-} python -m agentic_fvrl.train.grpo_trainer --port ${tport}" \
  >> "${run_dir}/trainer.log" 2>&1 &
trainer_pid=$!
cleanup() { kill "${vllm_pid}" "${trainer_pid}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT

t0=$(date +%s)
until curl -sf "http://127.0.0.1:${vport}/health" >/dev/null && curl -sf "http://127.0.0.1:${tport}/health" >/dev/null; do
  kill -0 "${vllm_pid}" 2>/dev/null || { echo "vLLM died:"; tail -40 "${run_dir}/vllm.log"; exit 1; }
  kill -0 "${trainer_pid}" 2>/dev/null || { echo "trainer died:"; tail -40 "${run_dir}/trainer.log"; exit 1; }
  (( $(date +%s) - t0 < 1200 )) || { echo "servers not ready after 20 min"; exit 1; }
  sleep 5
done
echo "[grpo] servers ready after $(( $(date +%s) - t0 )) s"

# shellcheck disable=SC2086
PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.train.grpo --run "${RUN}" --base "${BASE}" \
  --vllm "http://127.0.0.1:${vport}/v1" --trainer "http://127.0.0.1:${tport}" \
  --steps "${STEPS}" --lora-r "${LORA_R}" --lora-alpha "$(( LORA_R * 2 ))" ${EXTRA} 2>&1 | tee -a "${run_dir}/orchestrator.log"

bash scripts/audit_home.sh check
