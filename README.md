# proofrl

**An offline, Slurm-native RL environment for verified code.** The rewards
come from three complementary formal tools rather than from tests alone:

| Tool | Role | Strength / cost |
|---|---|---|
| **Frama-C Eva** (abstract interpretation) | Proves the absence of runtime errors in C: no out-of-bounds access, overflow or uninitialised read. | Sound, whole-program, needs no spec. Cheapest. |
| **cvc5** (SMT), through Frama-C WP and through lean-smt | Proves first-order functional contracts automatically. | Automatic; first-order only. |
| **Lean 4** (proof assistant) | Kernel-checked proofs of what SMT cannot do (induction, recursion), and re-checks every cvc5 proof. | Highest assurance. Most expensive. |

Around the verifiers sit **deterministic gates** that make reward hacking
worth zero (see the [threat model](docs/gates.md)). There is also an
**LLM-based training monitor** whose labels are calibrated against the gates'
ground truth. The pipeline runs fully offline on an HPC cluster (Snellius):
open-weight models only, Apptainer containers, and every byte inside one
project folder.

> **Status: day 1 of 7.** In place: the folder contract, pinned versions,
> offline staging, the container recipes, cluster/GPU/checker smoke tests,
> and the Lean + ACSL gates with tests. Next: the verifier gateway, the RL
> environments, GRPO with verl, and the observability component.

## Design rule: one folder

Everything this project reads or writes lives under `PROJ_ROOT`: code,
containers, toolchains, models, data, caches, temp files and outputs.

- `env.sh` points every cache and temp variable into the project (Hugging
  Face, pip/uv, Triton, Torch, vLLM, Ray, elan/Mathlib, Apptainer, W&B, XDG)
  and defaults to **hard offline mode**.
- `bin/ctr` runs containers with `--containall`, only `PROJ_ROOT` bound, and a
  project-local `HOME`.
- `make audit-start` / `make audit` prove that nothing was written to `$HOME`
  or `/tmp`. The Slurm smoke jobs run this audit automatically.
- CI fails if any cache variable points outside the project.

```
PROJ_ROOT/
├── env.sh  Makefile  pyproject.toml  LOCK.json (after staging)
├── bin/ctr                 container runner (folder contract enforced)
├── configs/                versions.env (all pins), models.tsv
├── containers/             framac.def  (+ rl.sif, framac.sif after staging)
├── lean/                   Lean workspace: Lean v4.24.0, Mathlib, lean-smt
├── scripts/                stage.sh, probe_cluster.sh, smoke_checkers.sh, audit_home.sh
├── slurm/                  stage / probe_gpu / smoke_vllm job scripts
├── src/proofrl/            gates/ (lean, acsl), lock.py, paths.py
├── tests/                  71 unit tests
├── docs/                   gates.md, runbook-day1.md, risks.md
└── (gitignored) cache/ tmp/ venvs/ models/ data/ runs/ third_party/
```

## Quick start

```bash
source env.sh
make probe          # cluster facts: cbuild, walltimes, budget, apptainer
make stage          # or: make stage-job   (internet needed; idempotent)
make smoke-checkers # Lean+lean-smt, WP+cvc5, Eva, gates on real data
make probe-gpu      # driver/CUDA vs container
make smoke-gpu      # offline vLLM serving + home audit
```

The full sequence is in [docs/runbook-day1.md](docs/runbook-day1.md), and
the fallbacks in [docs/risks.md](docs/risks.md).

## Pinned stack

These are resolved against upstream and recorded in `configs/versions.env`;
what was actually staged goes into `LOCK.json`.

- **Lean v4.24.0**, the one release that VERINA, Mathlib, the Lean REPL and
  lean-smt all support. Mathlib `v4.24.0`; lean-smt `a62ff46`; Kimina Lean
  Server `fb2393d`.
- **Frama-C 33.0**, Why3 1.8.2, cvc5 1.3.4, Alt-Ergo 2.6.3. This matches the
  toolchain ACSL by Example 33.0.1 was verified with.
- **verl v0.9.1** and the verl vLLM 0.24 image.
- **Data**: VERINA `66b3ce5` (189 Lean tasks); ACSL by Example `3e8cd9a`
  (99 C implementations).

## Gates, checked against the real data

| Corpus | Result |
|---|---|
| VERINA | All 189 templates parse and pass the frozen-region check. The reference code, and the 46 reference proofs, trip no forbidden rule. |
| ACSL by Example | All 99 reference implementations pass, including the 18 that ship frozen helper contracts. |

CI re-checks both on every push. The unit tests cover the attacks: a
weakened theorem statement, `sorry` hidden in tactic combinators,
`decide +native`, instance and notation redefinition before a frozen
statement, `requires \false` merged into a definition, `admit` clauses,
`Frama_C_*` builtins, and more.

## Licence

Apache-2.0. Third-party components keep their own licences: VERINA
(Apache-2.0), ACSL by Example (MIT), lean-smt (Apache-2.0), Kimina Lean
Server (MIT), verl (Apache-2.0).
