#!/usr/bin/env bash
#SBATCH --job-name=afvrl-agent-eval
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm/%x-%j.out
# Agent evaluation on one GPU, fully offline:
#   * vLLM (rl.sif) serves an open-weight model from models/base/<MODEL> on localhost;
#   * the agent harness runs many episodes in parallel on this node's CPU cores,
#     calling Lean (host, elan) and Frama-C (framac.sif) as tools;
#   * results: runs/<RUN_ID>/episodes.jsonl + summary.json; nothing outside PROJ_ROOT.
#
# Submit from PROJ_ROOT (all settings are environment variables):
#   mkdir -p runs/slurm
#   FAMILY=lean MODEL=qwen3-8b LIMIT=20 SAMPLES=2 sbatch slurm/agent_eval.sbatch
#   FAMILY=c    MODEL=qwen3-8b                   sbatch slurm/agent_eval.sbatch
# SBU: gpu_a100 bills max(128 per GPU, 7.11 per core) per hour: 1 GPU + 18 cores = 128 SBU/h,
#      so at most 4 h x 128 = 512 SBU per job. More than 18 cores per GPU costs extra.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# shellcheck source=../env.sh
source ./env.sh
proj_fake_home

# No silent default: if the submit shell's variables did not reach the job (e.g. a site
# default of SBATCH_EXPORT=NONE), stop instead of evaluating the wrong family.
FAMILY="${FAMILY:?FAMILY not set in the job; submit with: FAMILY=c make agent-eval}"
MODEL="${MODEL:-qwen3-8b}"
RUN_ID="${RUN_ID:-eval-${FAMILY}-${MODEL//\//-}-${SLURM_JOB_ID}}"
LIMIT="${LIMIT:-}"
TASK_PREFIX="${TASK_PREFIX:-}"       # e.g. verina/verina_basic (LIMIT then applies within it)
SAMPLES="${SAMPLES:-1}"
WORKERS="${WORKERS:-16}"
LEAN_JOBS="${LEAN_JOBS:-6}"          # each Lean process maps Mathlib (~ a few GB RAM)
FRAMAC_JOBS="${FRAMAC_JOBS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
THINKING="${THINKING:-0}"
MAX_TOKENS="${MAX_TOKENS:-4096}"     # per reply; raise (e.g. 8192) with THINKING=1
TP="${SLURM_GPUS:-1}"
MAX_TURNS="${MAX_TURNS:-24}"; MAX_TOOL_CALLS="${MAX_TOOL_CALLS:-20}"; MAX_CHECKS="${MAX_CHECKS:-8}"   # per episode                # vLLM tensor parallelism = GPUs given to the job

echo "[eval] family=${FAMILY} model=${MODEL} limit=${LIMIT:-all} prefix=${TASK_PREFIX:-none} split=${SPLIT:-all} samples=${SAMPLES} thinking=${THINKING} max_tokens=${MAX_TOKENS} workers=${WORKERS} gpus=${TP} budget=${MAX_TURNS}/${MAX_TOOL_CALLS}/${MAX_CHECKS} run=${RUN_ID}"

# MODEL is an alias under models/base, or a path under models/ (e.g. sft/sft-c-v2/merged)
if [[ "${MODEL}" == */* ]]; then model_dir="${PROJ_MODELS}/${MODEL}"; else model_dir="${PROJ_MODELS}/base/${MODEL}"; fi
[[ -f "${model_dir}/config.json" ]] || { echo "missing ${model_dir}; run: scripts/stage.sh models ${MODEL}" >&2; exit 1; }
py="${PROJ_VENVS}/gateway/bin/python"
[[ -x "${py}" ]] || { echo "missing gateway venv; run: scripts/stage.sh python" >&2; exit 1; }

run_dir="${PROJ_RUNS}/${RUN_ID}"
mkdir -p "${run_dir}"
port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"

# Prefix caching matters for agents: every turn re-sends the growing transcript.
ctr rl vllm serve "${model_dir}" --served-model-name policy \
    --host 127.0.0.1 --port "${port}" \
    --max-model-len "${MAX_MODEL_LEN}" --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --max-num-seqs 64 --tensor-parallel-size "${TP}" \
    > "${run_dir}/vllm.log" 2>&1 &
server_pid=$!
cleanup() { kill "${server_pid}" 2>/dev/null || true; wait "${server_pid}" 2>/dev/null || true; }
trap cleanup EXIT

t0=$(date +%s)
until curl -sf "http://127.0.0.1:${port}/health" >/dev/null; do
  kill -0 "${server_pid}" 2>/dev/null || { echo "vLLM died:"; tail -40 "${run_dir}/vllm.log"; exit 1; }
  (( $(date +%s) - t0 < 1200 )) || { echo "vLLM not ready after 20 min"; exit 1; }
  sleep 5
done
echo "vLLM ready after $(( $(date +%s) - t0 )) s (port ${port})"

args=(--run-id "${RUN_ID}" --family "${FAMILY}" --policy vllm
      --endpoint "http://127.0.0.1:${port}/v1" --model policy
      --samples "${SAMPLES}" --workers "${WORKERS}" --max-tokens "${MAX_TOKENS}"
      --max-turns "${MAX_TURNS}" --max-tool-calls "${MAX_TOOL_CALLS}" --max-checks "${MAX_CHECKS}"
      --lean-jobs "${LEAN_JOBS}" --framac-jobs "${FRAMAC_JOBS}")
[[ -n "${LIMIT}" ]] && args+=(--limit "${LIMIT}")
[[ -n "${TASK_PREFIX}" ]] && args+=(--task-prefix "${TASK_PREFIX}")
args+=(--split "${SPLIT:-all}")
[[ "${THINKING}" == "1" ]] && args+=(--thinking)

PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.agent.run "${args[@]}" 2>&1 | tee "${run_dir}/harness.log"

# vLLM's own throughput counters, for the systems report.
curl -sf "http://127.0.0.1:${port}/metrics" > "${run_dir}/vllm-metrics.txt" || true
echo "done: ${run_dir#"${PROJ_ROOT}"/}"
