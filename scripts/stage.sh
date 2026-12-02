#!/usr/bin/env bash
# stage.sh <step> [args]  --  make PROJ_ROOT fully offline-ready.
#
# Run on a node WITH internet (Snellius login node, or the `staging`
# partition via slurm/stage.sbatch). Every step is idempotent: a step whose
# pins have not changed is skipped (delete cache/stage/<step>.done to force).
#
# Steps, in `all` order:
#   check       tools, network, disk, path lengths
#   uv          uv (pinned) into venvs/tools
#   python      Python + venvs/gateway with this package [gateway,dev]
#   data        VERINA and ACSL by Example at pinned commits -> data/raw
#   lean        elan + Lean toolchain, lean/ workspace (Mathlib cache, lean-smt), REPL
#   kimina      Kimina Lean Server at pinned commit -> venvs/kimina
#   verl        verl source at pinned tag -> third_party/verl
#   models      Hugging Face weights from configs/models.tsv (optional: aliases...)
#   containers  rl.sif (pulled) and framac.sif (built)
#   lock        write LOCK.json (every version, commit, digest actually staged)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export PROJ_ONLINE="${PROJ_ONLINE:-1}"
# shellcheck source=../env.sh
source "${here}/../env.sh"

STAGE_DIR="${PROJ_CACHE}/stage"
LOG_DIR="${PROJ_RUNS}/staging"
mkdir -p "${STAGE_DIR}" "${LOG_DIR}"

log()  { printf '[stage %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die()  { printf '[stage] ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' not found on PATH"; }

# step_done <step> <fingerprint>: true if the step already ran with these pins.
step_done() { [[ -f "${STAGE_DIR}/$1.done" ]] && [[ "$(cat "${STAGE_DIR}/$1.done")" == "$2" ]]; }
mark_done() { printf '%s' "$2" > "${STAGE_DIR}/$1.done"; log "$1: done"; }

# fetch_git <url> <rev> <dest>: shallow checkout of an exact commit or tag.
fetch_git() {
  local url="$1" rev="$2" dest="$3"
  if [[ -d "${dest}/.git" ]] && [[ "$(git -C "${dest}" rev-parse HEAD)" == "$(git -C "${dest}" rev-parse "${rev}^{commit}" 2>/dev/null || echo none)" ]]; then
    log "  ${dest#"${PROJ_ROOT}"/} already at ${rev}"
    return 0
  fi
  mkdir -p "${dest}"
  git -C "${dest}" init -q
  git -C "${dest}" remote remove origin 2>/dev/null || true
  git -C "${dest}" remote add origin "${url}"
  git -C "${dest}" fetch -q --depth 1 origin "${rev}"
  git -C "${dest}" checkout -q --force FETCH_HEAD
  log "  ${dest#"${PROJ_ROOT}"/} -> $(git -C "${dest}" rev-parse --short HEAD)"
}

# use_system_ca_bundle: make every curl/OpenSSL (incl. static binaries downloaded by
# tools, e.g. Mathlib's cache) use the host's CA bundle.
use_system_ca_bundle() {
  local f
  for f in /etc/pki/tls/certs/ca-bundle.crt /etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem \
           /etc/ssl/certs/ca-certificates.crt /etc/ssl/cert.pem; do
    if [[ -f "${f}" ]]; then
      export CURL_CA_BUNDLE="${f}" SSL_CERT_FILE="${f}"
      SSL_CERT_DIR="$(dirname "${f}")"
      export SSL_CERT_DIR
      log "  CA bundle: ${f}"
      return 0
    fi
  done
  log "  WARN: no system CA bundle found; HTTPS downloads by static tools may fail"
}

# ---------------------------------------------------------------------------
step_check() {
  log "check: tools"
  for t in git curl unzip sha256sum; do need "$t"; done
  if command -v apptainer >/dev/null; then log "  $(apptainer --version)"; else log "  WARN: apptainer missing (needed for containers)"; fi
  log "check: network"
  curl -fsS -o /dev/null --max-time 15 https://github.com || die "no internet here: run staging on a login node or the staging partition"
  log "check: disk (need ~250 GB: models ~100, containers ~30, Lean/Mathlib ~15, caches)"
  df -h "${PROJ_ROOT}" | tail -1
  command -v myquota >/dev/null && myquota || true
  log "check: path lengths"
  local ray_base="${PROJ_TMP}/ray/${PROJ_JOB_TAG}"
  if (( ${#ray_base} > 44 )); then
    log "  Ray temp base is ${#ray_base} chars (>44): jobs will use a short /tmp symlink into the project (see proj_ray_tmp)"
  else
    log "  Ray temp base OK (${#ray_base} chars)"
  fi
}

step_uv() {
  local fp="uv=${UV_VERSION}"
  if step_done uv "$fp" && [[ -x "${UV_TOOL_BIN_DIR}/uv" ]]; then log "uv: up to date"; return; fi
  mkdir -p "${UV_TOOL_BIN_DIR}"
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" \
    | env UV_INSTALL_DIR="${UV_TOOL_BIN_DIR}" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh
  "${UV_TOOL_BIN_DIR}/uv" --version
  mark_done uv "$fp"
}

step_python() {
  need uv
  local fp; fp="py=${PYTHON_VERSION};pyproject=$(sha256sum "${PROJ_ROOT}/pyproject.toml" | cut -c1-16)"
  if step_done python "$fp"; then log "python: up to date"; return; fi
  uv python install "${PYTHON_VERSION}"
  [[ -x "${PROJ_VENVS}/gateway/bin/python" ]] || uv venv "${PROJ_VENVS}/gateway" --python "${PYTHON_VERSION}"
  uv pip install --python "${PROJ_VENVS}/gateway/bin/python" -e "${PROJ_ROOT}[gateway,dev]"
  "${PROJ_VENVS}/gateway/bin/python" -c "import cvc5, fastapi, pyarrow, duckdb; print('gateway venv ok; cvc5', cvc5.__version__ if hasattr(cvc5,'__version__') else '')"
  mark_done python "$fp"
}

step_data() {
  local fp="verina=${VERINA_REV};acsl=${ACSL_BY_EXAMPLE_REV}"
  if step_done data "$fp"; then log "data: up to date"; return; fi
  fetch_git https://github.com/sunblaze-ucb/verina.git "${VERINA_REV}" "${PROJ_DATA}/raw/verina"
  fetch_git https://github.com/fraunhoferfokus/acsl-by-example.git "${ACSL_BY_EXAMPLE_REV}" "${PROJ_DATA}/raw/acsl-by-example"
  log "  VERINA tasks: $(find "${PROJ_DATA}/raw/verina/datasets/verina" -name task.lean | wc -l)"
  log "  ACSL by Example .c files: $(find "${PROJ_DATA}/raw/acsl-by-example/StandardAlgorithms" -name '*.c' | wc -l)"
  mark_done data "$fp"
}

step_lean() {
  local lakefile_hash fp
  lakefile_hash="$(sha256sum "${PROJ_ROOT}/lean/lakefile.lean" | cut -c1-16)"
  fp="v2-smt-ffi;tc=${LEAN_TOOLCHAIN};mathlib=${MATHLIB_REV};smt=${LEAN_SMT_REV};repl=${REPL_REV};lakefile=${lakefile_hash}"
  if step_done lean "$fp"; then log "lean: up to date"; return; fi
  if [[ ! -x "${ELAN_HOME}/bin/elan" ]]; then
    log "lean: installing elan into ${ELAN_HOME#"${PROJ_ROOT}"/}"
    curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      | sh -s -- -y --no-modify-path --default-toolchain none
  fi
  elan toolchain install "${LEAN_TOOLCHAIN}"
  elan default "${LEAN_TOOLCHAIN}"

  log "lean: workspace (lake update / Mathlib cache / build) -- can take 20-40 min"
  use_system_ca_bundle
  (
    cd "${PROJ_ROOT}/lean"
    lake update
    # Mathlib's cache tool may download its own static curl, which looks for CA
    # certificates in the Debian location; use_system_ca_bundle points it at the
    # host's bundle (RHEL: /etc/pki/...). Never fall back to building Mathlib
    # from source by accident: stop if the cache is incomplete.
    lake exe cache get || lake exe cache get || true
    # The top-level Mathlib module is the last thing unpacked; if it is missing
    # the download failed and `lake build` would compile Mathlib for hours.
    if [[ ! -f .lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean ]]; then
      echo "[stage] Mathlib cache incomplete (no Mathlib.olean); not building Mathlib from source." >&2
      echo "        Check: curl -sI https://github.com ; and see docs/runbook-day1.md" >&2
      exit 1
    fi
    lake build
  )

  # lean-smt and its cvc5 FFI library are not needed by plain proofs, so they are
  # built separately and failure is not fatal. This step downloads cvc5 release
  # files (internet) and compiles a small C++ shim (clang).
  log "lean: lean-smt + cvc5 FFI (optional; enables the smt tactic)"
  local smt_ok=0
  if ( cd "${PROJ_ROOT}/lean" && lake build Smt cvc5:shared ); then
    smt_ok=1
  else
    log "  WARN: lean-smt build failed; plain Lean checks are unaffected, smt tactic disabled"
  fi

  log "lean: REPL ${REPL_REV}"
  fetch_git https://github.com/leanprover-community/repl.git "${REPL_REV}" "${PROJ_THIRD_PARTY}/repl"
  ( cd "${PROJ_THIRD_PARTY}/repl" && lake build )

  # lean-smt loads cvc5 through a Lean plugin; record its path for the gateway.
  local plugin
  plugin="$(find "${PROJ_ROOT}/lean/.lake/packages/cvc5/.lake/build" -name '*.so' -path '*lib*' 2>/dev/null \
            | grep -E '/lib(cvc5|cvc5_cvc5)[^/]*\.so$' | head -1 || true)"
  if (( smt_ok )) && [[ -z "${plugin}" ]]; then
    log "  WARN: lean-smt built but no cvc5 shared library found under lean/.lake/packages/cvc5/.lake/build"
    find "${PROJ_ROOT}/lean/.lake/packages/cvc5/.lake/build" -name '*.so' 2>/dev/null | head -5
    smt_ok=0
  fi
  {
    echo "LEAN_WORKSPACE=${PROJ_ROOT}/lean"
    echo "LEAN_REPL_BIN=${PROJ_THIRD_PARTY}/repl/.lake/build/bin/repl"
    echo "LEAN_SMT_OK=${smt_ok}"
    echo "LEAN_CVC5_PLUGIN=${plugin}"
  } > "${STAGE_DIR}/lean.env"
  log "  smt tactic: $([[ ${smt_ok} == 1 ]] && echo "enabled (plugin ${plugin#"${PROJ_ROOT}"/})" || echo disabled)"
  mark_done lean "$fp"
}

step_kimina() {
  need uv
  local fp="kimina=${KIMINA_REV};py=${PYTHON_VERSION}"
  if step_done kimina "$fp"; then log "kimina: up to date"; return; fi
  fetch_git https://github.com/project-numina/kimina-lean-server.git "${KIMINA_REV}" "${PROJ_THIRD_PARTY}/kimina-lean-server"
  [[ -x "${PROJ_VENVS}/kimina/bin/python" ]] || uv venv "${PROJ_VENVS}/kimina" --python "${PYTHON_VERSION}"
  uv pip install --python "${PROJ_VENVS}/kimina/bin/python" -e "${PROJ_THIRD_PARTY}/kimina-lean-server[server]"
  mark_done kimina "$fp"
}

step_verl() {
  local fp="verl=${VERL_REV}"
  if step_done verl "$fp"; then log "verl: up to date"; return; fi
  fetch_git https://github.com/volcengine/verl.git "${VERL_REV}" "${PROJ_THIRD_PARTY}/verl"
  mark_done verl "$fp"
}

# Python packages the rl.sif image lacks (e.g. peft for LoRA SFT), installed with the
# container's own pip into third_party/pydeps; env.sh puts that on PYTHONPATH in containers.
step_pydeps() {
  local fp="pydeps=${PYDEPS}"
  if step_done pydeps "$fp"; then log "pydeps: up to date"; return; fi
  [[ -f "${PROJ_CONTAINERS}/rl.sif" ]] || die "rl.sif missing: run the containers step first"
  local missing=()
  for spec in ${PYDEPS}; do
    local mod="${spec%%[<>=!]*}" want="" have
    [[ "${spec}" == *"=="* ]] && want="${spec##*==}"
    have="$("${PROJ_ROOT}/bin/ctr" rl python -c "import importlib.metadata as m; print(m.version('${mod}'))" 2>/dev/null | tail -1 || true)"
    if [[ -n "${have}" && ( -z "${want}" || "${have}" == "${want}" ) ]]; then
      log "pydeps: ${mod} ${have} available"
    else
      log "pydeps: ${mod}: have '${have:-none}', want '${want:-any}'"
      missing+=("${spec}")
    fi
  done
  if (( ${#missing[@]} )); then
    log "pydeps: installing ${missing[*]} into third_party/pydeps (no dependencies pulled: the image has them)"
    PROJ_ONLINE=1 "${PROJ_ROOT}/bin/ctr" rl \
      python -m pip install --no-deps --target "${PROJ_THIRD_PARTY}/pydeps" "${missing[@]}"
  fi
  mark_done pydeps "$fp"
}

step_containers() {
  need apptainer
  mkdir -p "${PROJ_CONTAINERS}"
  local fp_rl="image=${VERL_IMAGE}"
  if step_done container-rl "$fp_rl" && [[ -f "${PROJ_CONTAINERS}/rl.sif" ]]; then
    log "containers: rl.sif up to date"
  else
    log "containers: pulling ${VERL_IMAGE} -> rl.sif (~20-30 GB, slow)"
    if ! apptainer pull --force "${PROJ_CONTAINERS}/rl.sif" "${VERL_IMAGE}"; then
      cat >&2 <<EOF
[stage] could not pull ${VERL_IMAGE}. List the published vLLM tags on the login node:
          curl -s 'https://hub.docker.com/v2/repositories/verlai/verl/tags?page_size=100&name=vllm' | grep -o '"name":"[^"]*"'
        set VERL_IMAGE in configs/versions.env to one of them (vllm024.* preferred), then re-run.
EOF
      return 1
    fi
    mark_done container-rl "$fp_rl"
  fi

  if [[ "${FRAMAC_SOURCE:-pull}" == "pull" ]]; then
    stage_framac_pull
  else
    stage_framac_build
  fi
}

# Pull mode: official Frama-C image + pinned cvc5 static binary + project-local Why3 config.
stage_framac_pull() {
  local fp="image=${FRAMAC_IMAGE};cvc5=${CVC5_VERSION}"
  if step_done container-framac "$fp" && [[ -f "${PROJ_CONTAINERS}/framac.sif" ]]; then
    log "containers: framac.sif up to date"
    return
  fi
  # The pull itself is marked separately, so a later failure does not re-pull ~2 GB.
  local fp_pull="image=${FRAMAC_IMAGE}"
  if { step_done container-framac-pull "$fp_pull" || step_done container-framac-pull "$fp"; } \
       && [[ -f "${PROJ_CONTAINERS}/framac.sif" ]]; then
    log "containers: framac.sif already pulled"
  else
    log "containers: pulling ${FRAMAC_IMAGE} -> framac.sif"
    if ! apptainer pull --force "${PROJ_CONTAINERS}/framac.sif" "${FRAMAC_IMAGE}"; then
      cat >&2 <<EOF
[stage] could not pull ${FRAMAC_IMAGE}. List the available tags on the login node:
          curl -s 'https://hub.docker.com/v2/repositories/framac/frama-c/tags?page_size=50' | grep -o '"name":"[^"]*"'
        set FRAMAC_IMAGE in configs/versions.env to one of them (33.x preferred), then re-run.
EOF
      return 1
    fi
    mark_done container-framac-pull "$fp_pull"
  fi

  log "containers: cvc5 ${CVC5_VERSION} static binary -> third_party/cvc5"
  local dest="${PROJ_THIRD_PARTY}/cvc5-${CVC5_VERSION}" zip="${PROJ_TMP}/cvc5-${CVC5_VERSION}.zip"
  if [[ ! -x "${dest}/bin/cvc5" ]]; then
    curl -fsSL -o "${zip}" "https://github.com/cvc5/cvc5/releases/download/cvc5-${CVC5_VERSION}/cvc5-Linux-x86_64-static.zip"
    rm -rf "${PROJ_TMP}/cvc5-unzip" && mkdir -p "${PROJ_TMP}/cvc5-unzip" "${dest}/bin"
    unzip -q "${zip}" -d "${PROJ_TMP}/cvc5-unzip"
    install -m 0755 "$(find "${PROJ_TMP}/cvc5-unzip" -type f -path '*/bin/cvc5' | head -1)" "${dest}/bin/cvc5"
    rm -rf "${zip}" "${PROJ_TMP}/cvc5-unzip"
  fi
  ln -sfn "cvc5-${CVC5_VERSION}" "${PROJ_THIRD_PARTY}/cvc5"
  "${dest}/bin/cvc5" --version | head -1

  # The official image may not put its tools on PATH (opam/dune install trees).
  # Find frama-c and why3 inside the image once, record their directories in
  # cache/stage/framac.env; env.sh prepends them when running inside a container.
  log "containers: locating frama-c / why3 inside framac.sif"
  rm -f "${STAGE_DIR}/framac.env"
  local found
  # shellcheck disable=SC2016  # expanded inside the container
  found="$(ctr framac sh -c '
    for t in frama-c why3; do
      p=$(command -v "$t" 2>/dev/null)
      if [ -z "$p" ]; then
        p=$(find / -xdev \( -path /proc -o -path /sys \) -prune -o -type f -name "$t" -perm -u+x -print 2>/dev/null | head -1)
      fi
      echo "$t=$p"
    done')"
  echo "${found}"
  local fc_bin why3_bin dirs=""
  fc_bin="$(sed -n 's/^frama-c=//p' <<<"${found}")"
  why3_bin="$(sed -n 's/^why3=//p' <<<"${found}")"
  [[ -n "${fc_bin}" ]] || { log "  ERROR: no frama-c binary found inside ${FRAMAC_IMAGE}"; return 1; }
  dirs="$(dirname "${fc_bin}")"
  [[ -n "${why3_bin}" && "$(dirname "${why3_bin}")" != "${dirs}" ]] && dirs="${dirs}:$(dirname "${why3_bin}")"
  echo "FRAMAC_PATH_DIRS=${dirs}" > "${STAGE_DIR}/framac.env"
  log "  inside-container PATH additions: ${dirs}"

  ctr framac frama-c -version
  mkdir -p "${PROJ_CACHE}/why3"
  if [[ -n "${why3_bin}" ]]; then
    log "containers: Why3 prover detection -> cache/why3/why3.conf"
    ctr framac why3 --version || true
    rm -f "${PROJ_CACHE}/why3/why3.conf"     # re-detect from scratch (e.g. after a cvc5 change)
    ctr framac why3 config detect -C "${PROJ_CACHE}/why3/why3.conf" || true
  else
    log "  no why3 binary in the image; relying on Why3's automatic prover detection at startup"
  fi
  # What matters is whether WP can discharge a goal with cvc5. Prove a small lemma with
  # Qed simplification off, so the goal must reach the prover.
  local tdir="${PROJ_TMP}/wp-cvc5-check"
  rm -rf "${tdir}" && mkdir -p "${tdir}"
  cat > "${tdir}/check.c" <<'CEOF'
/*@ requires 0 <= n <= 1000;
    ensures \result == n * (n + 1);
*/
int twice_tri(int n) { return n * n + n; }
CEOF
  if ctr framac frama-c "${tdir}/check.c" -wp -wp-no-simpl -wp-prover CVC5 -wp-timeout 20 \
       -wp-out "${tdir}/session" 2>&1 | tee "${PROJ_TMP}/wp-cvc5-check.log" \
     | grep -E 'Proved goals|CVC5'; then
    if grep -qE 'Proved goals:\s*([0-9]+)\s*/\s*\1\b' "${PROJ_TMP}/wp-cvc5-check.log" \
       && grep -qE '^\s*CVC5' "${PROJ_TMP}/wp-cvc5-check.log"; then
      log "  WP + cvc5: OK"
      mark_done container-framac "$fp"
      return 0
    fi
  fi
  tail -20 "${PROJ_TMP}/wp-cvc5-check.log"
  log "  WARN: WP could not prove the check goal with cvc5 ${CVC5_VERSION} (see above). Send this output."
  return 1
}

# Build mode: containers/framac.def (needs root or fakeroot -- not available on Snellius).
stage_framac_build() {
  local fp_fc; fp_fc="def=$(sha256sum "${PROJ_CONTAINERS}/framac.def" | cut -c1-16);fc=${FRAMAC_VERSION};cvc5=${CVC5_VERSION}"
  if step_done container-framac "$fp_fc" && [[ -f "${PROJ_CONTAINERS}/framac.sif" ]]; then
    log "containers: framac.sif up to date"
    return
  fi
  log "containers: building framac.sif (opam build, ~30-60 min)"
  local args=(--build-arg "FRAMAC_VERSION=${FRAMAC_VERSION}" --build-arg "WHY3_VERSION=${WHY3_VERSION}"
              --build-arg "ALTERGO_VERSION=${ALTERGO_VERSION}" --build-arg "CVC5_VERSION=${CVC5_VERSION}"
              --build-arg "OCAML_VERSION=${OCAML_VERSION}")
  if apptainer build --force --fakeroot "${args[@]}" "${PROJ_CONTAINERS}/framac.sif" "${PROJ_CONTAINERS}/framac.def"; then
    mark_done container-framac "$fp_fc"
  else
    cat >&2 <<EOF
[stage] framac.sif could not be built here (fakeroot is not allowed on Snellius).
        Either set FRAMAC_SOURCE=pull in configs/versions.env (default), or build on a
        Linux machine where you have root and copy the image over:
          sudo apptainer build $(printf '%q ' "${args[@]}")framac.sif containers/framac.def
          scp framac.sif <snellius>:${PROJ_CONTAINERS}/framac.sif
EOF
    return 1
  fi
}

step_models() {
  local py="${PROJ_VENVS}/gateway/bin/python"
  [[ -x "${py}" ]] || die "run 'stage.sh python' first"
  local want=("$@")
  while IFS=$'\t' read -r alias repo rev _role; do
    [[ -z "${alias}" || "${alias}" == \#* ]] && continue
    if (( ${#want[@]} )) && [[ ! " ${want[*]} " == *" ${alias} "* ]]; then continue; fi
    local dest="${PROJ_MODELS}/base/${alias}"
    if [[ -f "${dest}/.afvrl_revision" ]]; then log "models: ${alias} present ($(cat "${dest}/.afvrl_revision"))"; continue; fi
    log "models: ${repo}@${rev} -> models/base/${alias}"
    "${py}" - "${repo}" "${rev}" "${dest}" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
repo, rev, dest = sys.argv[1:4]
sha = HfApi().model_info(repo, revision=rev).sha
snapshot_download(repo_id=repo, revision=sha, local_dir=dest,
                  allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja", "*.tiktoken", "*.md"])
open(f"{dest}/.afvrl_revision", "w").write(f"{repo}@{sha}\n")
print(f"  {repo}@{sha}")
PY
  done < "${PROJ_ROOT}/configs/models.tsv"
}

step_lock() {
  local py="${PROJ_VENVS}/gateway/bin/python"
  [[ -x "${py}" ]] || py=python3
  PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.lock --out "${PROJ_ROOT}/LOCK.json"
}

# ---------------------------------------------------------------------------
main() {
  local step="${1:-}"; shift || true
  local log_file
  log_file="${LOG_DIR}/${step:-help}-$(date +%Y%m%d-%H%M%S).log"
  case "${step}" in
    check|uv|python|data|lean|kimina|verl|containers|pydeps|models|lock)
      "step_${step}" "$@" 2>&1 | tee -a "${log_file}" ;;
    all)
      # Containers last but one: a framac.sif that needs an off-cluster build
      # must not block models or the lock file.
      {
        step_check; step_uv; step_python; step_data; step_lean; step_kimina
        step_verl; step_models "$@"
        rc=0
        step_containers || rc=$?
        step_lock
        (( rc == 0 )) || { log "containers incomplete (see above)"; exit "${rc}"; }
      } 2>&1 | tee -a "${log_file}" ;;
    *)
      sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 2 ;;
  esac
  log "log: ${log_file#"${PROJ_ROOT}"/}"
}
main "$@"
