#!/usr/bin/env bash
# probe_cluster.sh -- answer the open infrastructure questions from a login node:
#   * what is `cbuild` (cores, memory, walltime, GPUs, billing)?
#   * walltime limits of the GPU partitions (main run needs checkpoint/resume)
#   * remaining budget, quotas, Apptainer version and fakeroot support
#   * internet here (login) -- compute nodes are assumed offline
# Writes runs/probe/login-<timestamp>.txt and prints it.
set -uo pipefail   # no -e: a missing command must not stop the probe
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=../env.sh
source "${here}/../env.sh"

out="${PROJ_RUNS}/probe/login-$(date +%Y%m%d-%H%M%S).txt"
mkdir -p "$(dirname "${out}")"

section() { printf '\n===== %s =====\n' "$*"; }
try() { printf '$ %s\n' "$*"; if command -v "$1" >/dev/null 2>&1; then "$@" 2>&1; else echo "(not available)"; fi; }

{
  section "host"
  date -Is; hostname; uname -r
  section "partitions you can submit to"
  try sacctmgr -nP show assoc user="${USER}" format=Account,Partition,QOS
  for p in cbuild staging interactive gpu_mig gpu_a100 gpu_h100; do
    section "partition ${p}"
    try sinfo -p "${p}" -o "%P|avail=%a|timelimit=%l|nodes=%D|cpus/node=%c|mem/node(MB)=%m|gres=%G"
    if command -v scontrol >/dev/null; then
      scontrol show partition "${p}" 2>&1 | tr ' ' '\n' \
        | grep -E '^(MaxTime|DefaultTime|MaxNodes|MaxCPUsPerNode|DefMemPerCPU|DefMemPerGPU|DefCpuPerGPU|TRESBillingWeights|AllowAccounts|AllowQos|QoS)=' || true
    fi
  done
  section "budget"
  try accinfo
  try budget-overview
  section "quota"
  try myquota
  section "apptainer"
  try apptainer --version
  if command -v apptainer >/dev/null; then
    echo "fakeroot test (build a 1-file image):"
    tdir="$(mktemp -d "${PROJ_TMP}/fakeroot-test.XXXX")"
    printf 'Bootstrap: docker\nFrom: busybox:latest\n%%post\n  touch /ok\n' > "${tdir}/t.def"
    if timeout 300 apptainer build --fakeroot "${tdir}/t.sif" "${tdir}/t.def" >"${tdir}/log" 2>&1; then
      echo "  fakeroot build: OK  -> framac.sif can be built here"
    else
      echo "  fakeroot build: NOT available -> build framac.sif off-cluster (see stage.sh)"
      tail -3 "${tdir}/log"
    fi
    rm -rf "${tdir}"
  fi
  section "internet from this node"
  for u in https://github.com https://huggingface.co https://registry-1.docker.io/v2/; do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${u}")"
    echo "  ${u} -> HTTP ${code}"
  done
  section "paths"
  echo "PROJ_ROOT=${PROJ_ROOT} (${#PROJ_ROOT} chars)"
  df -h "${PROJ_ROOT}" | tail -1
} | tee "${out}"

echo
echo "saved: ${out#"${PROJ_ROOT}"/}"
