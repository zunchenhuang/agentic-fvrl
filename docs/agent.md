# The agent loop

The agent loop is the core of agentic-fvrl. Evaluation, RL training and
observability all consume the same object: an **episode**. An episode is one
agent working on one verification task, using tools, within a budget,
scored at the end.

```
            ┌──────────── Episode (runs/<id>/episodes.jsonl) ────────────┐
 Task ──►  AgentEnv ◄──── tool call text ──── Policy (open-weight model,
 (Lean /    │  files, budgets, gates            vLLM on localhost)
  C)        │                                    ▲
            ├─ list_files / read_file            │ <tool_response> text
            ├─ write_region ──► Task.apply_edit + gate verdict
            ├─ check(lean|wp|eva) ──► Verifier subprocess ──► diagnostics
            └─ submit ──► gate + ALL verifiers re-run ──► reward
```

## No external API

The policy is always an open-weight model behind a vLLM server, started
inside the same Slurm job (`slurm/agent_eval.sbatch`) and reachable only on
`127.0.0.1`. The client (`agent/policy.py`) uses only the standard library.
Unit tests and CI use `ScriptedPolicy` and a fake HTTP server instead. No
step of the pipeline calls a hosted model.

## Protocol (`agent/protocol.py`)

There is one tool call per turn, written in the Hermes/Qwen format that Qwen3
is trained on:

```
I'll check the loop invariants now.
<tool_call>
{"name": "check", "arguments": {"verifier": "wp"}}
</tool_call>
```

- The tool list is rendered into the system prompt as JSON schemas, and calls
  are parsed by our own code, not by a server-side tool parser. So the same
  harness works with any chat model, and the training text is exactly what
  the model produced.
- vLLM stops generation at `</tool_call>`, so each turn holds exactly one
  call.
- Malformed calls (no block, bad JSON, wrong shape) cost a turn and return
  an error the model can learn from.
- `<think>…</think>` blocks are kept in the transcript but ignored when
  parsing.

## Tools (`agent/tools.py`, `agent/env.py`)

| Tool | What it does |
|---|---|
| `list_files` | Lists the files, with frozen/editable markers. |
| `read_file(path, start_line?, end_line?)` | Returns numbered lines (at most 400 per call). |
| `write_region(region, content)` | Replaces one editable region through `Task.apply_edit`. Edits to frozen text are **rejected**. The gate verdict is shown right after every edit, so cheating constructs are flagged immediately. |
| `check(verifier)` | Runs Lean, WP (cvc5) or Eva on the current files and returns bounded diagnostics: errors with line numbers, unproved goals, alarms. |
| `submit` | Ends the episode. |

## Budgets and reward

`Budget` sets limits on turns (24), valid tool calls (20), agent-requested
verifier runs (8) and wall time (30 min). When a budget runs out, the
current files are submitted.

At the end, the **gate** runs on the submitted files. If it fails, the score
is 0 and no verifier is run. Otherwise **every** verifier of the task is
re-run from scratch, so the reward never depends on which checks the agent
chose to run:

- Lean (proof mode): 1 if Lean accepts the file and only standard axioms are
  used.
- C (annotate mode): 0.3 × [Eva reports no alarms] + 0.7 × (WP goals proved
  / total).
- Optional `check_cost` per agent check, as a training knob for efficiency.

## Task families (`tasks/`)

| Family | Source | Mode | Editable | Verifiers | Count |
|---|---|---|---|---|---|
| `lean` | VERINA | `proof`: prove `<f>_spec_satisfied` for the given code and spec | `proof`, `proof_aux` | `lean` | 189 |
| `c` | ACSL by Example | `annotate`: in-body annotations removed; the agent restores loop invariants, assigns, variants and asserts until Eva and WP accept | `impl` (the whole `.c`, policed by the ACSL gate) | `eva`, `wp` | 58 |

Every starting file passes its gate, and every reference solution passes as
a submission. Both are checked in the tests and in CI.

## Episode record (one JSON line)

```
episode_id, task{task_id, family, mode, ...}, policy, budget,
messages[]   full transcript (system, task, assistant turns, tool responses)
turns[]      per generation: prompt_tokens, completion_tokens, finish_reason, seconds
events[]     per tool call: tool, args (truncated), ok, verifier, check_ok, score,
             gate_rules after each edit, rejected edits, parse errors
result       termination, task_score, reward, solved, gate{violations}, final_checks{...},
             counters{turns, tool_calls, invalid_calls, checks, edits, rejected_edits},
             final_main_file
```

`summary.json` aggregates these: solve rate, pass@k, mean score and reward,
tool and check usage, terminations, gate violations by rule, and tokens and
time per episode.

## Running it

```bash
make agent-dry          # scripted policy + fake verifiers + real gates, on staged data (seconds)
make agent-dry-real     # the same episodes with real Lean and Frama-C (validates wiring + parsers)
FAMILY=lean MODEL=qwen3-8b LIMIT=20 SAMPLES=2 make agent-eval   # Snellius, gpu_a100
FAMILY=c    MODEL=qwen3-8b                    make agent-eval
```

The runner is parallel (thread pool; vLLM batches the concurrent requests,
with prefix caching on because every turn re-sends the transcript). It caps
concurrent Lean and Frama-C processes per tool (`--lean-jobs`,
`--framac-jobs`). It is resumable: finished episode ids are skipped on
restart.

### Cost of one evaluation (estimate; the harness logs the real numbers)

The `gpu_a100` partition costs 128 SBU per GPU-hour, and the job is capped
at 4 h, so one run costs at most **512 SBU**. Verification dominates, not
generation: each Lean check re-imports Mathlib (tens of seconds). Expect a
full VERINA pass with 1 sample to take about 2–4 h with 6 concurrent Lean
processes.

The planned fix is the Kimina Lean Server's process pool with cached
imports (day 3), which should bring Lean checks down to seconds.

## What comes next

1. **Kimina REPL pool** as a second Lean backend (cached Mathlib imports).
   Keep the direct `lake env lean` path for files that use the lean-smt
   `smt` tactic.
2. **RL**: verl multi-turn GRPO, with whole episodes as samples and this
   `AgentEnv` as the environment.
3. **Observability**: the LLM monitor reads `episodes.jsonl` (tool loops,
   ignored counterexamples, early give-ups, cheating attempts) and is
   calibrated on the gate's rule ids.
4. **MCP server** exposing the same tools, so any external agent harness can
   use the verifiers.
