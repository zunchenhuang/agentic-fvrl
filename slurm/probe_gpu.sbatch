#!/usr/bin/env bash
#SBATCH --job-name=proofrl-probe-gpu
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=00:15:00
#SBATCH --output=runs/slurm/%x-%j.out
# GPU node probe (~0.25 h on one MIG slice). Answers:
#   * NVIDIA driver version and the CUDA version it supports
#   * whether rl.sif's CUDA/torch/vLLM/verl actually work on this driver
#   * that the node is offline and the folder contract holds
# Submit from PROJ_ROOT:  mkdir -p runs/slurm && sbatch slurm/probe_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# shellcheck source=../env.sh
source ./env.sh
proj_fake_home
bash scripts/audit_home.sh start

out="${PROJ_RUNS}/probe/gpu-${SLURM_JOB_ID}.txt"
mkdir -p "$(dirname "${out}")"
{
  echo "===== node"; hostname; date -Is
  echo "===== nvidia-smi"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  nvidia-smi | grep -E 'CUDA Version' || true
  echo "===== internet (expected: none)"
  if curl -s -o /dev/null --max-time 8 https://github.com; then echo "  ONLINE (unexpected)"; else echo "  offline, as assumed"; fi
  echo "===== rl.sif"
  ctr rl python - <<'PY'
import importlib, os
import torch
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
ok = torch.cuda.is_available()
print("cuda available:", ok)
if ok:
    print("device:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    print("matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
for mod in ("vllm", "verl", "ray", "transformers", "flash_attn"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod:13s}", getattr(m, "__version__", "?"))
    except Exception as e:  # report, do not stop the probe
        print(f"{mod:13s} IMPORT FAILED: {type(e).__name__}: {e}")
print("HF_HUB_OFFLINE =", os.environ.get("HF_HUB_OFFLINE"), "| HOME =", os.environ.get("HOME"))
PY
} 2>&1 | tee "${out}"

bash scripts/audit_home.sh check | tee -a "${out}"
echo "saved: ${out#"${PROJ_ROOT}"/}"
