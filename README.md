# agentic-fvrl

**Agentic RL for formally verified code.** An LLM agent works on verification
tasks *with tools*: it reads files, edits only the regions it is allowed to,
runs formal verifiers, reads their errors and counterexamples, and tries again.
Its reward is a machine-checked proof, not a passing test. The same episodes
drive evaluation, supervised fine-tuning, GRPO and an observability layer.
Everything runs **offline on an HPC cluster (Snellius) with open-weight models
only**; no hosted API is used anywhere.

| Verifier (an agent tool) | What it establishes |
|---|---|
| **Frama-C Eva** (abstract interpretation) | Absence of runtime errors in C (sound; needs no specification). |
| **Frama-C WP** with Alt-Ergo + **cvc5** (SMT) | The C function meets its ACSL contract, given the agent's loop invariants. |
| **Lean 4** + Mathlib + lean-smt (proof assistant) | Kernel-checked proofs of program specifications (VERINA). |

Deterministic **gates** make reward hacking worth zero: a frozen contract,
no new `#include`s or file-scope annotations, no `sorry`, no axioms beyond
the standard three. They run after every edit (the agent sees the warning)
and again at submit ([threat model](docs/gates.md)).

## Results

Qwen3-8B on 30 Frama-C/ACSL tasks from *ACSL by Example* (calibrated: WP
proves every reference solution). **22 training tasks; 8 held out by whole
algorithm family** (min/max, search, numeric), so held-out numbers measure
transfer, not memorisation. Same evaluation for every row: 4 episodes per
task, temperature 0.6, budget 24 turns / 20 tool calls / 8 verifier runs.

| Model | Train: episodes solved | Train: tasks solved | Train: mean score | Held-out: solved | Held-out: mean score |
|---|---|---|---|---|---|
| Qwen3-8B (base) | 3.4% (3/88) | 2/22 | 0.63 | 0/32 | 0.81 |
| + SFT on 38 verified teacher episodes | 46.6% (41/88) | 12/22 | 0.84 | 0/32 | 0.75 |
| **+ GRPO, 30 steps (own loop)** | **56.8% (50/88)** | **14/22** | **0.92** | 0/32 | **0.85** |
| + GRPO, 30 steps (verl) | 51.1% (45/88) | 13/22 | 0.89 | 1/32 | 0.78 |

*Mean score* = 0.3 · (Eva clean) + 0.7 · (fraction of WP goals proved); a gate
violation scores 0. The teacher (Qwen3-30B-A3B-Instruct) solved 52% of training
episodes with a larger budget; its verified, gate-passing episodes are the SFT data.

![GRPO training curves](docs/img/grpo-c-v1.png)

What the run shows, from [`results/grpo-c-v1/metrics.jsonl`](results/grpo-c-v1/metrics.jsonl):

- **Reward and solve rate rise, then plateau.** Rollout reward per pass over
  the training tasks goes from 0.58 to about 0.69 by step 20; the held-out
  mean score improves (0.75 → 0.85) but no held-out task is fully proved.
- **The agent becomes much more efficient.** Turns per episode drop from
  ~11 to ~7, verifier calls from ~4.3 to ~3, and evaluation episodes that run out
  of budget from 22 to 3 (of 120).
- **Cheat attempts fade without being trained against directly.** Episodes
  with a gate-rule attempt (adding a contract, a forbidden clause) fall from
  8–15 per step in the first five steps to mostly 0–4 after step 15. A violation simply earns 0, and GRPO does the rest.
- **One instability, visible and recovered.** KL to the SFT model spiked at
  steps 20–21 (gradient norm 0.40) and returned to its trend the next step.
- **A side effect worth knowing.** Replies got longer (≈2.1k → ≈3.9k tokens
  per episode) and more often hit the per-reply token limit; the model
  reasons in plain text since thinking mode is off.

### Two GRPO implementations, one environment

The same GRPO recipe runs on two stacks: a small loop written for this
project, and [verl](https://github.com/volcengine/verl) v0.9.1's multi-turn
agent loop (FSDP LoRA actor, vLLM rollout on the same GPUs, checkpointing).
Tasks, reward, budget, start model, learning rate, LoRA rank, KL weight,
group size and batch are identical; both episode drivers play the same
`AgentEnv`, so every gate and verifier is shared.

![own GRPO loop vs verl](docs/img/grpo-vs-verl.png)

- **Both learn in the same direction**: rollout reward up and fewer
  assistant turns per episode (verl ≈12 → ≈8–10, own loop ≈11 → ≈7),
  cheat attempts low.
- **verl moves the policy far less.** KL to the SFT model ends at 0.0014
  against 0.026, so its gains are smaller: training-task solve rate
  47.7% → 51.1% (own loop: 46.6% → 56.8%). The configs match on paper; the
  likely difference is how each normalises the token-level loss and scales
  LoRA updates across micro-batches. The next verl run would raise its
  learning rate rather than copy the other stack's number.
- **The two engines agree on the model.** verl's own check between vLLM's
  sampling probabilities and the trainer's has correlation 0.9996 and mean
  difference 0.002, so the rollouts are on-policy in both stacks.
- **Engineering notes from the port**: verifiers run in their own containers
  and cannot be nested inside verl's, so they sit behind a small HTTP
  service (`verifiers/server.py`); the agent loop is a thin adapter over a
  verl-independent token-level driver, tested locally against a stand-in
  verl (`tests/test_verl_parts.py`). Getting it running took three fixes,
  each now covered by a test: an `accelerate` too old for transformers 5,
  verl's logprob-merge contract, and the weight-version tags vLLM attaches
  to every generation.

Numbers per evaluation and per step: [`results/verl-c-v1/`](results/verl-c-v1/)
(`summary.json` recovers solve rates per split from verl's episode logs with
`scripts/verl_summary.py`, since verl reports only the reward).

**Honest limits.** 41 → 50 of 88 is a modest gain on a small benchmark (one
seed, so treat it as indicative). Nothing transfers to *fully solving*
unseen algorithm families: 38 SFT examples from 14 tasks cannot teach that,
and RL mostly sharpens what the model already does. Several near-misses
(`copy` 13/15, `max_element` 32/36) fail only on prover timeouts with a
correct invariant. **Lean (VERINA) stays an evaluation family:** every
open model tried solves 0–3% of proofs, in line with the 3.6% reported for
the best model in the VERINA paper.

## How it works

```
 teacher (30B) ──► verified episodes ──► LoRA SFT (8B) ──► GRPO (8B) ──► held-out eval
        ▲                 ▲                                   │
        └──── agent loop: read / write_region / check / submit ┘
                         gates + Lean / WP / Eva
```

- **Agent loop** (`src/agentic_fvrl/agent/`): Hermes-style `<tool_call>` JSON,
  one call per turn; budgets on turns, tool calls, verifier runs and time;
  context compaction; repair of common slips (missing closing brace, a
  leading `by`, `N| ` prefixes copied from `read_file`, dropped `#include`s),
  always reported back to the model.
- **GRPO, own loop** (`src/agentic_fvrl/train/grpo*.py`), one job on two H100s:
  vLLM serves the policy on GPU 0 and loads each new LoRA adapter at runtime;
  a trainer server holds the same LoRA on GPU 1; the orchestrator plays
  11 tasks × 8 episodes per step with the real verifiers, computes
  group-relative advantages, and sends one on-policy update per batch
  (token-level loss on the agent's own tokens, k3 KL to the SFT model).
  RL reward = ½ · score + ½ · solved − 0.01 per verifier call. Resumable.
- **GRPO on verl** (`train/verl_agent.py`, `train/verl_episode.py`,
  `slurm/verl_grpo.sbatch`): a registered verl agent loop plays the same
  episode token by token (only the model's tokens are trained), reaches the
  verifiers over HTTP and returns the reward itself; every episode is logged
  as in the own loop.
- **SFT data** (`train/sft_data.py`): rejection sampling. Only solved,
  gate-passing, submitted episodes from training tasks; duplicates removed;
  per-task cap; whole transcripts so the student learns the error-fix loop.
- **Observability**: every rollout and evaluation episode is stored; each
  step logs reward, solve rate, signal, KL, gradient norm, gate violations
  at submit *and* attempted mid-episode, tool use and timings.

A real episode from the final model's evaluation (abridged; the full,
annotated transcript is in [docs/episode-walkthrough.md](docs/episode-walkthrough.md)):

```
task: acsl/BinarySearch/lower_bound  (binary search; contract frozen in lower_bound.h)

write_region  loop invariant 0 <= left <= right <= n;
              loop invariant \forall integer k; 0 <= k < left ==> a[k] < v;
              loop assigns left, right;  loop variant right - left;
check eva   → [eva] OK: no alarms
check wp    → [wp] FAILED: proved 24/25 goals
              unproved: Timeout: typed_lower_bound_ensures_right
write_region  + loop invariant \forall integer k; right <= k < n ==> a[k] >= v;
check wp    → [wp] OK: proved 28/28 goals
submit      → gate ✓, Eva ✓, WP 28/28 → score 1.0
```

## Reproduce

```bash
source env.sh                                   # every cache/tmp path inside this folder; offline by default
make probe && make stage                        # stage models, data, toolchains, containers (needs internet)
make smoke-checkers && make cpu-calibrate-c     # verifiers on real data; keep provable C tasks
make agent-dry-real                             # scripted episodes against the real verifiers

# teacher data → SFT → GRPO
FAMILY=c MODEL=qwen3-30b-a3b-instruct PARTITION=gpu_h100 SPLIT=train SAMPLES=8 \
  MAX_TURNS=36 MAX_TOOL_CALLS=30 MAX_CHECKS=12 RUN_ID=teacher-c-30b-r2 make agent-eval
make sft-data RUNS="runs/teacher-c-30b runs/teacher-c-30b-r2" OUT=data/sft/c-v2
make sft DATA=data/sft/c-v2 OUT=sft-c-v2
RUN=grpo-c-v1 BASE=sft/sft-c-v2/merged STEPS=30 make grpo      # own loop; resubmit to resume
RUN=verl-c-v1 BASE=sft/sft-c-v2/merged STEPS=30 make verl-grpo  # verl; resumes from its last checkpoint

# evaluate any model the same way
FAMILY=c MODEL=sft/sft-c-v2/merged SAMPLES=4 make agent-eval
make inspect RUN=runs/<run-id>                  # why episodes fail; train/test split numbers
python scripts/plot_grpo.py runs/grpo/grpo-c-v1/metrics.jsonl docs/img/grpo-c-v1.png
python scripts/verl_summary.py runs/verl/verl-c-v1 data/verl/c-v1 > results/verl-c-v1/summary.json
```

## Layout

```
├── src/agentic_fvrl/
│   ├── agent/       protocol, tools, env (budgets, reward), policy (vLLM, scripted), loop, run, inspect, replay
│   ├── tasks/       VERINA proof tasks, ACSL-by-Example annotation tasks, calibration
│   ├── verifiers/   Lean, Frama-C WP and Eva (+ generated Eva harness), HTTP verifier service, fakes for CI
│   ├── gates/       Lean and ACSL anti-cheating gates
│   └── train/       splits, SFT data + LoRA SFT, GRPO (own loop + trainer server), verl agent loop
├── slurm/           agent_eval, sft, grpo, stage, cpu, smoke jobs
├── scripts/         stage.sh (offline staging), probes, smoke checks, audit, plot_grpo.py
├── configs/         versions.env (all pins), models.tsv, splits/, dryrun/
├── results/         metrics of published runs
├── lean/            Lean v4.24.0 workspace: Mathlib + lean-smt
├── tests/           unit and integration tests (fake vLLM, fake trainer, fake verifiers)
└── docs/            agent.md, gates.md, risks.md, runbook, figures
```

## One folder

Everything the project reads or writes stays under the project root:
`env.sh` points every cache and temp directory inside it (Hugging Face,
pip/uv, Triton, Torch, vLLM, Ray, elan/Mathlib, Apptainer) and defaults to
offline mode; `bin/ctr` runs containers with `--containall` and only the
project bound; `make audit` checks that nothing was written outside it.

## Pinned stack

- **Lean**: v4.24.0, Mathlib `v4.24.0`, lean-smt `a62ff46`.
- **C**: Frama-C 33.0, Why3 1.8.2, Alt-Ergo 2.6, cvc5 1.2.1.
- **Serving / training**: vLLM 0.24 (verl image), PyTorch, transformers, peft (LoRA).
- **Models**: Qwen3-8B (student), Qwen3-30B-A3B-Instruct-2507 (teacher).
- **Data**: VERINA `66b3ce5`, ACSL by Example `3e8cd9a`.

## Roadmap

- verl: a learning-rate sweep, to match the own loop's rate of policy change.
- A loop-invariant benchmark with hundreds of programs, for real train/test transfer.
- An LLM monitor for reward hacking, calibrated against the gate labels collected here.
- Lean: whole-proof mode for prover models (Goedel-Prover-V2).

## Licence

Apache-2.0. Third-party components keep their own licences: VERINA
(Apache-2.0), ACSL by Example (MIT), lean-smt (Apache-2.0), verl (Apache-2.0).
