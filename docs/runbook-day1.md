# Day 1 runbook: from an empty folder to offline-ready

Every command is run from `PROJ_ROOT`, the folder that contains `env.sh`.
Compute nodes have no internet. Only steps 1–2 run where there is internet:
the login node or the `staging` partition.

## 0. Put the project in place

```bash
cd xxx/phil && tar xzf PROJ_ROOT-day1.tar.gz && cd PROJ_ROOT
source env.sh             # in every shell; offline by default
```

(`make test` needs pytest, which comes with `make stage-python` in step 2.)

## 1. Probe the cluster (login node, ~5 min, no SBU)

```bash
make probe                # -> runs/probe/login-<ts>.txt
```

What to read in the report:

- **`partition cbuild`**: cores per node, memory, walltime and billing. This
  decides whether the verifier service (Lean, Eva, WP) can run on cheap CPU
  cores, or has to share the CPU cores of the GPU jobs.
- **`gpu_h100` MaxTime**: the main training run must checkpoint and resume
  within this limit.
- **`apptainer`**: version (≥ 1.2 is needed for `framac.def`) and whether
  fakeroot builds work. If they don't, build `framac.sif` on your desktop
  (see step 2).
- **budget / quota**: staging needs about 250 GB in the project space.

## 2. Stage everything (internet; idempotent)

Either interactively on the login node, step by step:

```bash
make stage-check
make stage-uv stage-python stage-data      # minutes
make test lint                             # 71 unit tests + ruff/shellcheck, in the new venv
make stage-lean                            # 20–40 min: Mathlib cache, lean-smt, REPL
make stage-kimina stage-verl
make stage-models                          # ~100 GB; or e.g. `bash scripts/stage.sh models qwen3-0.6b`
make stage-containers                      # rl.sif pull (~25 GB) + framac.sif build (30–60 min)
make stage-lock                            # -> LOCK.json (commit it)
```

or as one batch job on the `staging` partition (it resumes where it stopped
if resubmitted):

```bash
make stage-job            # sbatch slurm/stage.sbatch all
```

Snellius has no fakeroot, so by default (`FRAMAC_SOURCE=pull`) staging
**pulls** the official Frama-C image instead of building it, adds the pinned
cvc5 static binary under `third_party/cvc5`, and writes the Why3 prover
config to `cache/why3/why3.conf`. The step fails loudly if that Why3 does not
register cvc5. If the tag `framac/frama-c:33.0` does not exist, the script
prints how to list the available tags.

`FRAMAC_SOURCE=build` uses `containers/framac.def` instead. That needs root,
so build on your desktop with the printed `sudo apptainer build` command and
`scp` the image over.

If the Mathlib download fails with `OpenSSL ... unregistered scheme`, a static
curl (downloaded by Mathlib's cache tool because the system curl is old) can't
find the CA certificates. `stage.sh` now points it at the host bundle
(`CURL_CA_BUNDLE`). The step stops, instead of compiling Mathlib from source,
if `Mathlib.olean` is still missing after the download.

Logs: `runs/staging/<step>-<ts>.log`. A step re-runs only when its pins in
`configs/versions.env` change. Delete `cache/stage/<step>.done` to force it.

## 3. Check the formal tools (CPU, minutes, no SBU on the login node)

```bash
make cpu-smoke-checkers   # as a cbuild job (16 cores, <= 32 SBU); or `make smoke-checkers` directly
                          # -> runs/smoke/checkers-<tag>/
```

Expected output: `PASS` for Lean + lean-smt + the axiom gate, WP + cvc5 on
`find.c` (all goals proved), Eva on `find.c`, and the gate corpus checks on
the staged VERINA and ACSL by Example. If the lean-smt line fails on the
plugin, look at `lean.out`; the fallback is noted in `docs/risks.md`.

## 4. Check GPUs and offline serving (gpu_mig, ~0.75 h total)

```bash
make probe-gpu            # 15 min: driver/CUDA vs rl.sif, torch/vllm/verl imports
make smoke-gpu            # 30 min: vLLM serves qwen3-0.6b offline, 1 request, home audit
```

- **`runs/probe/gpu-<job>.txt`**: if the driver's CUDA version is lower than
  the one `torch` was built for, change `VERL_IMAGE` in
  `configs/versions.env` to a CUDA-12 verl image and re-run
  `make stage-containers`.
- **`runs/smoke/vllm-<job>/`**: `response.json` must contain a completion,
  and `audit.txt` must say `OK: nothing written outside PROJ_ROOT`.

**Day 1 is done when** steps 3 and 4 pass and `LOCK.json` is committed.

## 4b. Calibrate the C tasks (cbuild, once per toolchain change)

```bash
make cpu-calibrate-c      # WP (Alt-Ergo+cvc5) and Eva (generated harness) on every reference .c
```

Writes `data/processed/calibration_c.json`. From then on, C tasks whose
reference solution WP cannot fully prove are dropped, and Eva is used only
where the reference is alarm-free, so reward 1.0 is reachable on every task.
The per-task table is in `runs/calibration/c-<ts>/report.md`.

## 5. Agent loop against the real tools (day 2)

```bash
make agent-dry            # seconds: scripted episodes, fake verifiers, real gates
make agent-dry-real       # minutes, CPU: the same episodes with real Lean, WP + cvc5, Eva
```

Both must end with `"solve_rate": 1.0`. The scripted Lean episode submits
VERINA's own reference proof, and the scripted C episode submits ACSL by
Example's reference annotations for `find`. If `agent-dry-real` fails, the
verifier output parsers are the first suspect: compare
`runs/dry-real-*/work/*/` with the patterns in
`src/agentic_fvrl/verifiers/`.

Then a first real agent evaluation (gpu_a100, at most 512 SBU each):

```bash
FAMILY=c    MODEL=qwen3-8b LIMIT=20 make agent-eval
FAMILY=lean MODEL=qwen3-8b LIMIT=20 make agent-eval
```

Results go to `runs/eval-<family>-<model>-<job>/summary.json`, plus the
vLLM log and metrics for the systems report.
