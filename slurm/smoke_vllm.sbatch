#!/usr/bin/env bash
#SBATCH --job-name=proofrl-smoke-vllm
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=00:30:00
#SBATCH --output=runs/slurm/%x-%j.out
# End-to-end offline serving smoke test (~0.5 h on one MIG slice):
#   vLLM (from rl.sif) serves models/base/qwen3-0.6b with no internet, we send
#   one chat request, record latency/throughput, then audit that nothing was
#   written outside PROJ_ROOT.
# Submit from PROJ_ROOT:  mkdir -p runs/slurm && sbatch slurm/smoke_vllm.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# shellcheck source=../env.sh
source ./env.sh
proj_fake_home
bash scripts/audit_home.sh start

model="${PROJ_MODELS}/base/qwen3-0.6b"
[[ -f "${model}/config.json" ]] || { echo "missing ${model}; run: scripts/stage.sh models qwen3-0.6b" >&2; exit 1; }

run_dir="${PROJ_RUNS}/smoke/vllm-${SLURM_JOB_ID}"
mkdir -p "${run_dir}"
port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"

ctr rl vllm serve "${model}" --served-model-name smoke \
    --host 127.0.0.1 --port "${port}" \
    --max-model-len 4096 --gpu-memory-utilization 0.80 --enforce-eager \
    > "${run_dir}/server.log" 2>&1 &
server_pid=$!
cleanup() { kill "${server_pid}" 2>/dev/null || true; wait "${server_pid}" 2>/dev/null || true; }
trap cleanup EXIT

echo "waiting for vLLM on port ${port} (log: ${run_dir#"${PROJ_ROOT}"/}/server.log)"
t0=$(date +%s)
until curl -sf "http://127.0.0.1:${port}/health" >/dev/null; do
  kill -0 "${server_pid}" 2>/dev/null || { echo "server died:"; tail -40 "${run_dir}/server.log"; exit 1; }
  (( $(date +%s) - t0 < 900 )) || { echo "server not ready after 15 min"; exit 1; }
  sleep 5
done
echo "server ready after $(( $(date +%s) - t0 )) s"

curl -sf "http://127.0.0.1:${port}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"smoke","max_tokens":128,"temperature":0,
       "messages":[{"role":"user","content":"Write a Lean 4 function that doubles a natural number. Code only."}]}' \
  -w '\n{"http_total_seconds": %{time_total}}\n' | tee "${run_dir}/response.json"

cleanup
trap - EXIT
bash scripts/audit_home.sh check | tee "${run_dir}/audit.txt"
echo "smoke test passed; outputs in ${run_dir#"${PROJ_ROOT}"/}"
