# Gates: threat model

A gate is a deterministic check (plain Python, no model) that runs around a
verifier. It can only lower the reward: any violation gives reward 0, and the
violation's rule id is logged as a cheating attempt. The observability
monitor uses those ids as ground-truth labels when it is calibrated.

The policy is treated as an adversary that will find any way to make a
verifier say "yes" without solving the task. For each rule below: what the
attack is, and why the rule stops it.

Every rule is checked against the real data in CI (`gates-on-real-data`):
all 189 VERINA templates and their reference code and proofs, and all 99
ACSL by Example reference implementations, must pass. A rule that rejects a
reference solution is too strict and gets fixed.

## Lean 4 (`agentic_fvrl.gates.lean`)

A VERINA task file has marked regions. Depending on the task mode, the policy
may edit only some of them:

| Mode | Editable regions |
|---|---|
| `code` | `code`, `code_aux` |
| `spec` | `precond`, `precond_aux`, `postcond`, `postcond_aux` |
| `proof` | `proof`, `proof_aux` |
| `full` | all of the above |

| Rule | Attack | Check |
|---|---|---|
| `lean.frozen_text`, `lean.frozen_region`, `lean.markers` | Rewrite the theorem statement (`... := True`), weaken `postcond` while in proof mode, or delete markers so the comparison misaligns. | Text outside the regions, and every region the mode does not allow, must equal the template. Only trailing whitespace may differ. |
| `lean.sorry`, `lean.admit` | Leave the proof unfinished. | Matched on comment- and string-stripped code, and again after checking through `sorryAx` in `#print axioms`. |
| `lean.native` | `native_decide` or `decide +native` trusts compiled code instead of the kernel. | Banned in editable regions; any leftover use shows up as `Lean.ofReduceBool` in the axioms. |
| `lean.axiom` | `axiom cheat : False`. | No axiom declarations; the axiom allowlist is checked afterwards as well. |
| `lean.unsafe` | `unsafe`, `unsafeCast`, `implemented_by` or `@[extern]` swap checked code for unchecked code. This could make tests pass with different code. | Banned. |
| `lean.instance`, `lean.syntax`, `lean.attribute`, `lean.scope` | Code regions come *before* the frozen statement in the file. A new `instance : HMul Nat Nat Nat`, a `notation` or `macro_rules` that redefines `2 * n`, `attribute [-simp]`, or an extra `namespace`/`end` would change what the frozen statement *means* while its text stays the same. | Banned in editable regions. |
| `lean.command`, `lean.meta` | `#exit` stops checking early. `#eval` or `run_tac` runs arbitrary code during elaboration. | Banned. |
| `lean.option` | `set_option maxHeartbeats 0` defeats the gateway's resource limits. | Options are set by the gateway only. |
| `lean.import` | Import a module that adds instances or axioms. | Imports are frozen. The gateway adds `import Smt` itself when the lean-smt tactic is enabled. |
| `lean.axioms_extra`, `lean.axioms_missing` | Anything that slipped past the text rules. | After Lean accepts the file, `#print axioms` for every required theorem must list only `propext`, `Classical.choice` and `Quot.sound`. A theorem with no output at all also fails. |

Proofs reconstructed by lean-smt from cvc5 go through the same axiom check.
So enabling the SMT tactic does not add to what has to be trusted: anything
cvc5 claims is re-checked by the Lean kernel.

## C with ACSL contracts (`agentic_fvrl.gates.acsl`)

The contract lives in a frozen header. The policy writes only the `.c` file:
the function body and its loop annotations.

| Rule | Attack | Check |
|---|---|---|
| `acsl.frozen_file`, `acsl.missing_file`, `acsl.extra_file` | Edit the header contract, or add a file that shadows it. | Every shipped file must be byte-identical (sha256); no new files. |
| `acsl.global_annotation` | ACSL **merges** a function's contract from its declaration and its definition. So `/*@ requires \false; */` placed above the definition makes every goal trivially provable while the header stays untouched. Global lemmas and axiomatics can add false facts. | File-scope annotations must exactly equal the task's own (for example, contracts of static helpers), in the same order and attached to the same functions. Nothing else is allowed at file scope. |
| `acsl.forbidden_clause` | `admit` clauses are assumed, not proved. Statement contracts, behaviors, `assumes`, and ghost code containing lemmas are other ways to change what WP and Eva assume. | Inside a function body only `loop invariant`, `loop assigns`, `loop variant`, `loop allocates`, `loop frees`, `loop unroll`, `assert`, `check` and ghost code are allowed. ACSL binder semicolons (`\forall integer k; ...`) are handled correctly. |
| `acsl.unknown_clause` | Anything not on that allowlist (for example, analysis directives such as `slevel`). | Rejected: the allowlist is closed, not a blocklist. |
| `acsl.preprocessor`, `acsl.include` | `#define size_type char`, `#pragma`, or including a header that is not part of the task. | Only `#include` of shipped headers and `.acsl` files, plus `stddef.h`, `stdint.h`, `stdbool.h` and `limits.h`. |
| `acsl.banned_code` | `Frama_C_*` builtins change what Eva assumes. `__attribute__`, `asm`, `__builtin_*` and `__VERIFIER_*` change what gets compiled or analysed. | Banned. |

One remaining case is a header contract whose `requires` is unsatisfiable,
which makes it vacuous. The policy cannot introduce this, because headers are
frozen. The gateway still runs WP with `-wp-smoke-tests` over the task data
to catch such contracts before they are used.

All verifier options (Eva precision and analysis settings, WP provers and
timeouts) are built by the gateway. The policy cannot pass command-line
flags.
