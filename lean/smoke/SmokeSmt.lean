/-
lean-smt smoke test: the `smt` tactic reaches cvc5 through the FFI plugin and
the reconstructed proof is checked by the Lean kernel. Run with
`lake env lean --plugin=<cvc5 shared lib> smoke/SmokeSmt.lean`.
-/
import Smt

theorem smoke_smt (p q : Prop) (hp : p) (hq : q) : p ∧ q := by
  smt [hp, hq]

theorem smoke_smt_int (x y : Int) (h : x < y) : x + 1 ≤ y := by
  smt [h]

#print axioms smoke_smt
#print axioms smoke_smt_int
