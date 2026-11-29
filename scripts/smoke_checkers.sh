#!/usr/bin/env bash
# smoke_checkers.sh -- prove that all three formal tools work offline, end to end.
#   1. Lean 4 + Mathlib + lean-smt (cvc5): lean/smoke/Smoke.lean elaborates, and
#      the axiom gate accepts `#print axioms` for every theorem.
#   2. Frama-C WP + cvc5: every goal of ACSL by Example `find` is proved.
#   3. Frama-C Eva: `find` analysed as a library entry point; alarms reported.
#   4. Gates on real data: every reference ACSL by Example .c passes the ACSL
#      gate, every VERINA template passes the Lean frozen-region gate.
# CPU only, a few minutes; run on a login node or inside any job.
# Results: runs/smoke/checkers-<tag>/ ; exit code != 0 if any check fails.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=../env.sh
source "${here}/../env.sh"

run_dir="${PROJ_RUNS}/smoke/checkers-${PROJ_JOB_TAG}"
mkdir -p "${run_dir}"
py="${PROJ_PY:-python3}"
fail=0
pass() { echo "PASS  $*"; }
bad()  { echo "FAIL  $*"; fail=1; }

# ---------------------------------------------------------------- 1. Lean
lean_env="${PROJ_CACHE}/stage/lean.env"
if [[ -f "${lean_env}" ]]; then
  # shellcheck disable=SC1090
  source "${lean_env}"
  t0=$(date +%s)
  if ( cd "${PROJ_ROOT}/lean" && lake env lean smoke/Smoke.lean ) > "${run_dir}/lean.out" 2>&1; then
    pass "lean: Smoke.lean elaborated in $(( $(date +%s) - t0 )) s"
  else
    bad "lean: Smoke.lean failed (see ${run_dir#"${PROJ_ROOT}"/}/lean.out)"; tail -20 "${run_dir}/lean.out"
  fi
  if PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.gates.lean axioms "${run_dir}/lean.out" \
       --theorems smoke_omega,smoke_list > "${run_dir}/lean-axioms.json"; then
    pass "lean: axiom gate accepts the smoke theorems"
  else
    bad "lean: axiom gate rejected (see lean-axioms.json)"; cat "${run_dir}/lean-axioms.json"
  fi
  # Optional: lean-smt. Reported, but does not fail the run (plain proofs don't need it).
  if [[ "${LEAN_SMT_OK:-0}" == "1" && -n "${LEAN_CVC5_PLUGIN:-}" ]]; then
    t0=$(date +%s)
    if ( cd "${PROJ_ROOT}/lean" && lake env lean "--plugin=${LEAN_CVC5_PLUGIN}" smoke/SmokeSmt.lean ) \
         > "${run_dir}/lean-smt.out" 2>&1 \
       && PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.gates.lean axioms "${run_dir}/lean-smt.out" \
            --theorems smoke_smt,smoke_smt_int > "${run_dir}/lean-smt-axioms.json"; then
      echo "PASS  lean-smt: smt tactic + kernel check + axiom gate in $(( $(date +%s) - t0 )) s"
    else
      echo "WARN  lean-smt: failed (see lean-smt.out / lean-smt-axioms.json); plain Lean unaffected"
      tail -15 "${run_dir}/lean-smt.out"
    fi
  else
    echo "SKIP  lean-smt: not built (LEAN_SMT_OK=${LEAN_SMT_OK:-0}); re-run scripts/stage.sh lean online"
  fi
else
  bad "lean: not staged (run scripts/stage.sh lean)"
fi

# ---------------------------------------------------------------- 2+3. Frama-C
sa="${PROJ_DATA}/raw/acsl-by-example/StandardAlgorithms"
if [[ -f "${PROJ_CONTAINERS}/framac.sif" && -d "${sa}" ]]; then
  cpp="-I${sa} -I${sa}/Nonmutating"
  if ctr framac frama-c -cpp-extra-args="${cpp}" "${sa}/Nonmutating/find.c" \
       -wp -wp-rte -wp-model Typed -wp-split -wp-prover CVC5 -wp-timeout 10 \
       -wp-out "${run_dir}/wp-find" -wp-report-json "${run_dir}/wp-find.json" \
       > "${run_dir}/wp.out" 2>&1; then
    summary="$(grep -E 'Proved goals' "${run_dir}/wp.out" | tail -1 || true)"
    if [[ "${summary}" =~ Proved\ goals:\ *([0-9]+)\ */\ *([0-9]+) ]] && [[ "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
      pass "wp+cvc5: find.c ${summary## }"
    else
      bad "wp+cvc5: not all goals proved: ${summary:-no summary} (see wp.out)"
    fi
  else
    bad "wp+cvc5: frama-c failed (see wp.out)"; tail -20 "${run_dir}/wp.out"
  fi
  if ctr framac frama-c -cpp-extra-args="${cpp}" "${sa}/Nonmutating/find.c" \
       -eva -main find -lib-entry \
       > "${run_dir}/eva.out" 2>&1; then
    pass "eva: find.c analysed ($(grep -ciE 'alarm' "${run_dir}/eva.out" || true) alarm lines; details in eva.out)"
  else
    bad "eva: frama-c failed (see eva.out)"; tail -20 "${run_dir}/eva.out"
  fi
else
  bad "frama-c: framac.sif or ACSL by Example missing (stage.sh containers / data)"
fi

# ---------------------------------------------------------------- 4. gates on data
if [[ -d "${sa}" ]]; then
  if PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.gates.acsl corpus "${sa}" > "${run_dir}/acsl-gate.json"; then
    pass "acsl gate: all reference implementations accepted"
  else
    bad "acsl gate: some reference implementations rejected (see acsl-gate.json)"
  fi
fi
verina="${PROJ_DATA}/raw/verina/datasets/verina"
if [[ -d "${verina}" ]]; then
  if PYTHONPATH="${PROJ_ROOT}/src" "${py}" -m agentic_fvrl.gates.lean corpus "${verina}" > "${run_dir}/lean-gate.json"; then
    pass "lean gate: all VERINA templates parse and pass the frozen-region check"
  else
    bad "lean gate: some VERINA templates failed (see lean-gate.json)"
  fi
fi

echo "results: ${run_dir#"${PROJ_ROOT}"/}"
exit "${fail}"
