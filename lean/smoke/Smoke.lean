/-
Smoke test for the Lean side of the verifier (run by scripts/smoke_checkers.sh).
Checks, offline:
  1. Mathlib imports resolve from the prebuilt cache;
  2. the lean-smt `smt` tactic reaches cvc5 and its proof is kernel-checked;
  3. `#print axioms` reports only the standard axioms (what the gate parses).
-/
import Mathlib
import Smt
import AgenticFVRL

#eval AgenticFVRL.workspaceVersion

theorem smoke_omega (a b : Nat) (h : a < b) : a + 1 ≤ b := by
  omega

theorem smoke_smt (p q : Prop) (hp : p) (hq : q) : p ∧ q := by
  smt [hp, hq]

theorem smoke_list (xs : List Int) : (xs ++ []).length = xs.length := by
  simp

#print axioms smoke_omega
#print axioms smoke_smt
#print axioms smoke_list
