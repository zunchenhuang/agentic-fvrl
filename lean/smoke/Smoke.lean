/-
Plain Lean smoke test (run by scripts/smoke_checkers.sh): Mathlib imports
resolve offline from the prebuilt cache, and `#print axioms` shows only the
standard axioms (the output the axiom gate parses). No lean-smt here, so this
check is independent of the optional cvc5 bridge.
-/
import Mathlib
import AgenticFVRL

#eval AgenticFVRL.workspaceVersion

theorem smoke_omega (a b : Nat) (h : a < b) : a + 1 ≤ b := by
  omega

theorem smoke_list (xs : List Int) : (xs ++ []).length = xs.length := by
  simp

#print axioms smoke_omega
#print axioms smoke_list
