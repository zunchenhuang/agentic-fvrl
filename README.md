# agentic-fvrl

**Agentic RL for formally verified code.** An LLM agent works on
verification tasks *with tools*: it reads files, edits only the regions it
is allowed to, runs formal verifiers, reads their counterexamples and
errors, and tries again. Its reward is a proof, not a passing test. The
same episodes drive evaluation, RL training and an AI observability layer.
Everything runs **offline on an HPC cluster (Snellius) with open-weight
models only**: no hosted API anywhere.

| Verifier (an agent tool) | Role | Strength / cost |
|---|---|---|
| **Frama-C Eva** (abstract interpretation) | Proves the absence of runtime errors in C. | Sound, needs no spec. Cheapest. |
| **cvc5** (SMT), through Frama-C WP and through lean-smt | Proves first-order functional contracts automatically. | Automatic; first-order only. |
| **Lean 4** (proof assistant) | Kernel-checked proofs of what SMT cannot do, and re-checks every cvc5 proof. | Highest assurance. |

Deterministic **gates** make reward hacking worth zero
([threat model](docs/gates.md)). They run after every edit, so the agent
sees the warning immediately, and again at submit.

> **Status (day 2 of 7).** Done: the agent loop (protocol, tools, budgeted
> environment, reward), 189 Lean and 58 C tasks, Lean/WP/Eva verifier
> backends, a parallel resumable runner, the Snellius evaluation job, gates,
> offline staging, and the one-folder rule. Next: the Kimina REPL pool,
> verl multi-turn GRPO, the observability monitor, and an MCP server.
> Details: [docs/agent.md](docs/agent.md).

## An episode (illustrative)

```
<tool_call>{"name": "read_file", "arguments": {"path": "find.c"}}</tool_call>
<tool_call>{"name": "write_region", "arguments": {"region": "impl", "content": "...loop invariant ..."}}</tool_call>
   → Region 'impl' updated.                     (or: gate warning, e.g. `requires \false` added)
<tool_call>{"name": "check", "arguments": {"verifier": "wp"}}</tool_call>
   → [wp] FAILED: proved 11/12 goals  — Timeout: typed_find_loop_invariant_2_preserved
<tool_call>{"name": "write_region", ...strengthened invariant...}</tool_call>
<tool_call>{"name": "check", "arguments": {"verifier": "wp"}}</tool_call>
   → [wp] OK: proved 12/12 goals
<tool_call>{"name": "submit", "arguments": {}}</tool_call>
   → gate ✓, Eva ✓, WP 12/12 → reward 1.0
```

## Quick start

```bash
source env.sh                 # every cache/tmp path inside this folder; offline by default
make probe && make stage      # cluster facts; stage models/data/toolchains (needs internet)
make smoke-checkers           # Lean + lean-smt, WP + cvc5, Eva, gates on real data
make agent-dry-real           # scripted agent episodes against the real verifiers
FAMILY=c MODEL=qwen3-8b LIMIT=20 make agent-eval    # vLLM + parallel agent episodes on gpu_a100
```

Each run writes `runs/<id>/episodes.jsonl` (full transcripts, tool events,
rewards) and `summary.json` (solve rate, pass@k, tool use, gate violations,
tokens, time). The full sequence is in
[docs/runbook-day1.md](docs/runbook-day1.md).

## Layout

```
PROJ_ROOT/
├── src/agentic_fvrl/
│   ├── agent/        protocol, tools, env (budgets, reward), policy (vLLM, scripted), loop, run
│   ├── tasks/        VERINA proof tasks, ACSL-by-Example loop-annotation tasks
│   ├── verifiers/    Lean (lake env lean), Frama-C WP (cvc5) and Eva, fake (CI)
│   ├── gates/        Lean + ACSL anti-cheating gates
│   └── rewards.py  paths.py  lock.py
├── slurm/            agent_eval, stage, probe_gpu, smoke_vllm
├── scripts/          stage.sh (offline staging), probe, smoke_checkers, audit_home
├── configs/          versions.env (all pins), models.tsv, dryrun/ scripted episodes
├── containers/       framac.def (+ rl.sif = verl/vLLM, framac.sif after staging)
├── lean/             Lean v4.24.0 workspace: Mathlib + lean-smt
├── tests/            96 tests: agent loop, protocol, vLLM client (fake server), tasks, parsers, gates
└── docs/             agent.md, gates.md, runbook-day1.md, risks.md
```

## One folder

Everything this project reads or writes lives under `PROJ_ROOT`.

- `env.sh` points every cache and temp variable inside it (Hugging Face,
  pip/uv, Triton, Torch, vLLM, Ray, elan/Mathlib, Apptainer, W&B, XDG) and
  defaults to hard offline mode.
- `bin/ctr` runs containers with `--containall`, only `PROJ_ROOT` bound, and
  a project-local `HOME`.
- `make audit` proves nothing was written to `$HOME` or `/tmp`.
- Python code writes files only through `paths.ensure_inside`.

## Pinned stack

- **Lean**: Lean v4.24.0, Mathlib `v4.24.0`, lean-smt `a62ff46`, Kimina Lean
  Server `fb2393d`.
- **C verification**: Frama-C 33.0, Why3 1.8.2, cvc5 1.2.1, Alt-Ergo 2.6.3.
- **RL stack**: verl v0.9.1, vLLM 0.24 (verl image).
- **Models**: Qwen3 0.6B/1.7B/8B, Goedel-Code-Prover-8B (Lean baseline),
  Qwen3-30B-A3B (monitor).
- **Data**: VERINA `66b3ce5`, ACSL by Example `3e8cd9a`.

Exact staged versions go into `LOCK.json`.

## Licence

Apache-2.0. Third-party components keep their own licences: VERINA
(Apache-2.0), ACSL by Example (MIT), lean-smt (Apache-2.0), Kimina Lean
Server (MIT), verl (Apache-2.0).
