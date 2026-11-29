import Lake
open Lake DSL

/-!
Lean workspace used by the verifier gateway.

* Toolchain, Mathlib and lean-smt are pinned together (see configs/versions.env):
  Lean v4.24.0 is the one release that VERINA, Mathlib, the Lean REPL and
  lean-smt all support.
* Batteries and Plausible (needed by VERINA tasks) come in through Mathlib.
* `scripts/stage.sh lean` runs `lake update`, `lake exe cache get` and
  `lake build` once, online; afterwards the workspace is used fully offline.
-/

package agentic_fvrl_lean where
  leanOptions := #[⟨`pp.unicode.fun, true⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.24.0"

-- lean-smt: `smt` tactic backed by cvc5; proofs are reconstructed and
-- re-checked by the Lean kernel.
require smt from git
  "https://github.com/ufmg-smite/lean-smt.git" @ "a62ff46dd0a9d2505c74f3160ec67c3e6d5e8adc"

@[default_target]
lean_lib AgenticFVRL
