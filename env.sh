# shellcheck shell=bash
# ---------------------------------------------------------------------------
# env.sh -- the folder contract.
#
# Everything this project reads or writes (code, containers, toolchains,
# models, data, caches, temp files, logs, outputs) lives under PROJ_ROOT,
# the directory that contains this file. Source it in every shell and job:
#
#     source /path/to/PROJ_ROOT/env.sh            # offline (default)
#     PROJ_ONLINE=1 source /path/to/PROJ_ROOT/env.sh   # staging only
#
# Safe to source more than once and under `set -euo pipefail`.
# ---------------------------------------------------------------------------

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "env.sh must be sourced, not executed: source ${0}" >&2
  exit 1
fi

PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export PROJ_ROOT

# Pinned versions (KEY=VALUE file).
set -a
# shellcheck source=configs/versions.env
source "${PROJ_ROOT}/configs/versions.env"
set +a

# --- Layout -----------------------------------------------------------------
export PROJ_CACHE="${PROJ_ROOT}/cache"
export PROJ_TMP="${PROJ_ROOT}/tmp"
export PROJ_DATA="${PROJ_ROOT}/data"
export PROJ_MODELS="${PROJ_ROOT}/models"
export PROJ_RUNS="${PROJ_ROOT}/runs"
export PROJ_VENVS="${PROJ_ROOT}/venvs"
export PROJ_CONTAINERS="${PROJ_ROOT}/containers"
export PROJ_THIRD_PARTY="${PROJ_ROOT}/third_party"
export PROJ_FAKE_HOME="${PROJ_CACHE}/home"

# Per-job scratch inside the project (Slurm job id, else the shell pid).
PROJ_JOB_TAG="${SLURM_JOB_ID:-local-$$}"
export PROJ_JOB_TAG
export PROJ_JOB_TMP="${PROJ_TMP}/jobs/${PROJ_JOB_TAG}"

mkdir -p "${PROJ_CACHE}" "${PROJ_TMP}/jobs" "${PROJ_JOB_TMP}" \
         "${PROJ_DATA}/raw" "${PROJ_DATA}/processed" \
         "${PROJ_MODELS}/base" "${PROJ_MODELS}/ckpt" \
         "${PROJ_RUNS}" "${PROJ_VENVS}" "${PROJ_THIRD_PARTY}" \
         "${PROJ_FAKE_HOME}"

# --- Temp files ---------------------------------------------------------------
export TMPDIR="${PROJ_JOB_TMP}"
# Inside a container started by bin/ctr, the same directory is mounted at a short
# path (Unix-socket paths must stay under ~107 characters; vLLM and Ray use them).
if [[ -n "${PROJ_CTR_TMP:-}" && -d "${PROJ_CTR_TMP}" ]]; then
  export TMPDIR="${PROJ_CTR_TMP}"
fi
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
export VLLM_RPC_BASE_PATH="${TMPDIR}"

# --- Python / uv / pip ----------------------------------------------------------
export UV_CACHE_DIR="${PROJ_CACHE}/uv"
export UV_PYTHON_INSTALL_DIR="${PROJ_VENVS}/python"
export UV_TOOL_DIR="${PROJ_VENVS}/tools"
export UV_TOOL_BIN_DIR="${PROJ_VENVS}/tools/bin"
export UV_NO_MODIFY_PATH=1
export PIP_CACHE_DIR="${PROJ_CACHE}/pip"
export PYTHONPYCACHEPREFIX="${PROJ_CACHE}/pycache"
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="${PROJ_CACHE}/matplotlib"

# --- Catch-all for XDG-aware tools ------------------------------------------------
export XDG_CACHE_HOME="${PROJ_CACHE}/xdg/cache"
export XDG_CONFIG_HOME="${PROJ_CACHE}/xdg/config"
export XDG_DATA_HOME="${PROJ_CACHE}/xdg/data"
export XDG_STATE_HOME="${PROJ_CACHE}/xdg/state"

# --- Hugging Face / ML runtimes ----------------------------------------------------
export HF_HOME="${PROJ_CACHE}/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="${PROJ_CACHE}/torch"
export TORCHINDUCTOR_CACHE_DIR="${PROJ_CACHE}/torchinductor"
export TRITON_CACHE_DIR="${PROJ_CACHE}/triton"
export CUDA_CACHE_PATH="${PROJ_CACHE}/nv"
export VLLM_CACHE_ROOT="${PROJ_CACHE}/vllm"
export VLLM_CONFIG_ROOT="${PROJ_CACHE}/vllm-config"
export VLLM_NO_USAGE_STATS=1
export VLLM_DO_NOT_TRACK=1
export DO_NOT_TRACK=1
export NUMBA_CACHE_DIR="${PROJ_CACHE}/numba"
export WANDB_MODE=offline
export WANDB_DIR="${PROJ_RUNS}/wandb"
export WANDB_CACHE_DIR="${PROJ_CACHE}/wandb"
export WANDB_CONFIG_DIR="${PROJ_CACHE}/wandb-config"
export WANDB_DATA_DIR="${PROJ_CACHE}/wandb-data"
export RAY_TMPDIR="${PROJ_TMP}/ray"
[[ -n "${PROJ_CTR_TMP:-}" && -d "${PROJ_CTR_TMP}" ]] && export RAY_TMPDIR="${PROJ_CTR_TMP}/ray"
export RAY_USAGE_STATS_ENABLED=0

# --- Lean -------------------------------------------------------------------------
export ELAN_HOME="${PROJ_CACHE}/elan"
export MATHLIB_CACHE_DIR="${PROJ_CACHE}/mathlib"

# --- cvc5 + Why3 (used inside framac.sif) -------------------------------------
# Pinned static cvc5 from third_party (pull mode), and a Why3 prover config kept
# in the project instead of ~/.why3.conf.
if [[ -f "${PROJ_CACHE}/why3/why3.conf" ]]; then
  export WHY3CONFIG="${PROJ_CACHE}/why3/why3.conf"
fi

# --- Containers --------------------------------------------------------------------
export APPTAINER_CACHEDIR="${PROJ_CACHE}/apptainer"
export APPTAINER_TMPDIR="${PROJ_TMP}/apptainer-build"
mkdir -p "${APPTAINER_TMPDIR}"

# --- PATH ------------------------------------------------------------------------
_proj_prepend_path() {
  case ":${PATH}:" in *":$1:"*) ;; *) PATH="$1:${PATH}" ;; esac
}
_proj_prepend_path "${ELAN_HOME}/bin"
if [[ -d "${PROJ_THIRD_PARTY}/cvc5/bin" ]]; then _proj_prepend_path "${PROJ_THIRD_PARTY}/cvc5/bin"; fi
# Inside a container only: verl is not installed in the verl vLLM image (the image
# ships its dependencies; verl itself is meant to be added). Use the pinned source.
if [[ -n "${APPTAINER_CONTAINER:-${SINGULARITY_CONTAINER:-}}" && -d "${PROJ_THIRD_PARTY}/verl/verl" ]]; then
  case ":${PYTHONPATH:-}:" in
    *":${PROJ_THIRD_PARTY}/verl:"*) ;;
    *) export PYTHONPATH="${PROJ_THIRD_PARTY}/verl${PYTHONPATH:+:${PYTHONPATH}}" ;;
  esac
fi
if [[ -n "${APPTAINER_CONTAINER:-${SINGULARITY_CONTAINER:-}}" && -d "${PROJ_THIRD_PARTY}/pydeps" ]]; then
  case ":${PYTHONPATH:-}:" in
    *":${PROJ_THIRD_PARTY}/pydeps:"*) ;;
    *) export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}${PROJ_THIRD_PARTY}/pydeps" ;;   # PYTHONPATH precedes site-packages
  esac
fi
# Inside a container only: tool directories of framac.sif found by `stage.sh containers`.
if [[ -n "${APPTAINER_CONTAINER:-${SINGULARITY_CONTAINER:-}}" && -f "${PROJ_CACHE}/stage/framac.env" ]]; then
  _proj_fc_dirs="$(sed -n 's/^FRAMAC_PATH_DIRS=//p' "${PROJ_CACHE}/stage/framac.env")"
  IFS=: read -r -a _proj_fc_arr <<<"${_proj_fc_dirs}"
  for _d in "${_proj_fc_arr[@]}"; do [[ -n "${_d}" ]] && _proj_prepend_path "${_d}"; done
  unset _proj_fc_dirs _proj_fc_arr _d
fi
_proj_prepend_path "${UV_TOOL_BIN_DIR}"
_proj_prepend_path "${PROJ_ROOT}/bin"
export PATH
unset -f _proj_prepend_path

# Gateway / tooling venv (CPU side) if it exists.
if [[ -x "${PROJ_VENVS}/gateway/bin/python" ]]; then
  export PROJ_PY="${PROJ_VENVS}/gateway/bin/python"
fi

# --- Online / offline ----------------------------------------------------------------
# Compute nodes have no internet: default to hard offline so nothing silently
# tries to download. Staging sets PROJ_ONLINE=1.
if [[ "${PROJ_ONLINE:-0}" == "1" ]]; then
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE UV_OFFLINE PIP_NO_INDEX
else
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export UV_OFFLINE=1 PIP_NO_INDEX=1
fi

# --- Helpers ----------------------------------------------------------------------

# proj_fake_home: point HOME into the project for the rest of this shell.
# Use in Slurm jobs, so tools that write ~/.something write inside PROJ_ROOT.
proj_fake_home() {
  export PROJ_REAL_HOME="${PROJ_REAL_HOME:-${HOME}}"
  export HOME="${PROJ_FAKE_HOME}"
}

# proj_ray_tmp: Ray creates Unix sockets under its temp dir, and socket paths
# are limited to ~107 bytes. Ray appends ~63 bytes
# (session_<date>_<time>_<us>_<pid>/sockets/plasma_store), so the base must be
# <= 44 bytes. If RAY_TMPDIR is longer, create a short symlink in /tmp that
# points back into the project (the only object outside PROJ_ROOT; files stay
# inside) and remove it with proj_ray_tmp_cleanup.
proj_ray_tmp() {
  local target="${PROJ_TMP}/ray/${PROJ_JOB_TAG}"
  mkdir -p "${target}"
  if (( ${#target} <= 44 )); then
    export RAY_TMPDIR="${target}"
  else
    local link="/tmp/afv-${USER:-u}-${PROJ_JOB_TAG}"
    ln -sfn "${target}" "${link}"
    export RAY_TMPDIR="${link}"
    export PROJ_RAY_LINK="${link}"
  fi
}
proj_ray_tmp_cleanup() {
  if [[ -n "${PROJ_RAY_LINK:-}" && -L "${PROJ_RAY_LINK}" ]]; then
    rm -f "${PROJ_RAY_LINK}"
  fi
}

# proj_die: print an error and return non-zero (does not kill the login shell).
proj_die() { echo "ERROR: $*" >&2; return 1; }
