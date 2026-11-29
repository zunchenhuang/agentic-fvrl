# Known risks and fallbacks

Each risk below is either detected by a day-1 check or has a fallback ready.

| Risk | Detected by | Fallback |
|---|---|---|
| The NVIDIA driver on Snellius is too old for `verlai/verl:vllm024.latest` (built for CUDA 13). | `make probe-gpu` (driver CUDA version vs `torch.version.cuda`). | Set `VERL_IMAGE` to a CUDA-12 verl image and re-stage. verl `v0.9.1` source is in `third_party/verl` either way. |
| The verl version inside the image differs from the `VERL_REV` pin. | `probe-gpu` prints the image's verl version. | The trainer (day 4) puts `third_party/verl` first on `PYTHONPATH`. |
| Fakeroot Apptainer builds are not allowed on Snellius. | `make probe`. | Build `framac.sif` on the desktop with `sudo`, then `scp` it over. |
| lean-smt needs its cvc5 FFI library loaded as a Lean plugin, and the Kimina REPL may not load it. | `make smoke-checkers` (lean.out). | The gateway's Lean backend gets two paths: the Kimina REPL for plain proofs (fast), and a direct `lake env lean --plugin=…` process for files that use `smt`. |
| `#print axioms` on a lean-smt proof lists an axiom outside the allowlist. | `make smoke-checkers` (lean-axioms.json). | Inspect the axiom. If it is a lean-smt reconstruction artefact that is actually sound, document it and add it to a separate, explicitly reviewed allowlist. Never widen the default allowlist silently. |
| Some ACSL by Example goals need Alt-Ergo, Z3 or Coq, not cvc5 alone. | Day-2 baseline (WP on every reference with `-wp-prover CVC5`). | The C task set is the references that WP + cvc5 fully proves. Alt-Ergo is in the image for comparison. |
| Ray's Unix-socket path limit (~107 bytes). | `env.sh` / `make stage-check`. | `proj_ray_tmp` creates a short `/tmp` symlink into the project and removes it at job end. |
| Queue waits on `gpu_h100`. | — | Submit long runs overnight. Every config has an A100 variant (the 8B prover fits in 40 GB). |
| Hugging Face IDs that could not be checked from the build machine (`Goedel-LM/Goedel-Code-Prover-8B`). | `make stage-models` fails loudly. | Correct the ID in `configs/models.tsv`. |
| The verifier output parsers were written against the documented output formats; nothing has run against Lean 4.24 / Frama-C 33 output yet. | `make agent-dry-real` (scripted episodes with known-good reference solutions must score 1.0). | The parsers fail closed: no summary line means no reward. Fix the regex in `verifiers/` and add the real output as a test case. |
| Each Lean check re-imports Mathlib (tens of seconds), so verification dominates episode time. | `summary.json` `mean_episode_seconds`, and `events[].seconds` per check. | Day 3: Kimina REPL pool with cached imports; keep direct `lake env lean` for files that use `smt`. |
| An open 8B model may rarely follow the tool-call format at first. | `summary.json` `tool_calls.invalid`, terminations. | Few-shot example in the system prompt; Qwen3's native `<tool_call>` format; RL directly rewards well-formed calls. |
