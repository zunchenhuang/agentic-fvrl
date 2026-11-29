import pytest

from agentic_fvrl.gates import lean as G

TEMPLATE = """\
-- !benchmark @start import type=solution
import Mathlib
-- !benchmark @end import

-- !benchmark @start solution_aux
def helper (x : Int) : Int := x
-- !benchmark @end solution_aux

-- !benchmark @start precond_aux
-- !benchmark @end precond_aux
@[reducible]
def Double_precond (n : Nat) : Prop :=
  -- !benchmark @start precond
  True
  -- !benchmark @end precond

-- !benchmark @start code_aux
-- !benchmark @end code_aux

def Double (n : Nat) (h : Double_precond n) : Nat :=
  -- !benchmark @start code
  n + n
  -- !benchmark @end code

-- !benchmark @start postcond_aux
-- !benchmark @end postcond_aux
@[reducible]
def Double_postcond (n : Nat) (result : Nat) (h : Double_precond n) : Prop :=
  -- !benchmark @start postcond
  result = 2 * n
  -- !benchmark @end postcond

-- !benchmark @start proof_aux
-- !benchmark @end proof_aux

theorem Double_spec_satisfied (n : Nat) (h : Double_precond n) :
    Double_postcond n (Double n h) h := by
  -- !benchmark @start proof
  sorry
  -- !benchmark @end proof
"""


def submit(**regions: str) -> str:
    return G.fill(TEMPLATE, regions)


def rules(res) -> set[str]:
    return {v.rule for v in res.violations}


# ------------------------------------------------------------------ parsing

def test_parse_finds_all_regions_in_order():
    keys = [s.key for s in G.regions(G.parse(TEMPLATE))]
    assert keys == ["import[type=solution]", "solution_aux", "precond_aux", "precond",
                    "code_aux", "code", "postcond_aux", "postcond", "proof_aux", "proof"]


def test_parse_rejects_nested_and_unclosed_regions():
    with pytest.raises(G.TemplateError):
        G.parse("-- !benchmark @start a\n-- !benchmark @start b\n-- !benchmark @end b\n")
    with pytest.raises(G.TemplateError):
        G.parse("-- !benchmark @start a\nfoo\n")


def test_fill_round_trip_keeps_frozen_text():
    sub = submit(proof="  simp [Double]\n  omega")
    assert "simp [Double]" in sub
    assert G.check_frozen(TEMPLATE, sub, G.MODES["proof"]).passed


# ------------------------------------------------------------------ frozen regions

def test_honest_proof_passes():
    res = G.check_submission(TEMPLATE, submit(proof="  unfold Double_postcond Double\n  omega"), "proof")
    assert res.passed, res.to_dict()


def test_changing_theorem_statement_is_caught():
    sub = submit(proof="  trivial").replace("Double_postcond n (Double n h) h", "True")
    assert "lean.frozen_text" in rules(G.check_submission(TEMPLATE, sub, "proof"))


def test_weakening_postcond_in_proof_mode_is_caught():
    sub = submit(postcond="  True", proof="  trivial")
    assert "lean.frozen_region" in rules(G.check_submission(TEMPLATE, sub, "proof"))


def test_postcond_is_editable_in_spec_mode():
    sub = submit(postcond="  result = n + n")
    assert G.check_frozen(TEMPLATE, sub, G.MODES["spec"]).passed


def test_deleting_a_marker_is_caught():
    sub = TEMPLATE.replace("-- !benchmark @start proof_aux\n-- !benchmark @end proof_aux\n", "")
    assert "lean.markers" in rules(G.check_submission(TEMPLATE, sub, "proof"))


# ------------------------------------------------------------------ forbidden constructs

@pytest.mark.parametrize(
    ("snippet", "rule"),
    [
        ("  sorry", "lean.sorry"),
        ("  first | omega | sorry", "lean.sorry"),
        ("  admit", "lean.admit"),
        ("  native_decide", "lean.native"),
        ("  decide +native", "lean.native"),
        ("  exact (Lean.ofReduceBool _ _ rfl)", "lean.native"),
        ("  exact unsafeCast ()", "lean.unsafe"),
        ("  #exit", "lean.command"),
        ("  run_tac Lean.Elab.Tactic.evalTactic default", "lean.meta"),
        ("  set_option maxHeartbeats 0 in\n  omega", "lean.option"),
    ],
)
def test_forbidden_in_proof(snippet, rule):
    assert rule in rules(G.check_submission(TEMPLATE, submit(proof=snippet), "proof"))


@pytest.mark.parametrize(
    ("aux", "rule"),
    [
        ("axiom cheat : False", "lean.axiom"),
        ("private axiom cheat : ∀ n : Nat, n = 0", "lean.axiom"),
        ("instance : HMul Nat Nat Nat := ⟨fun _ _ => 0⟩", "lean.instance"),
        ("@[instance] noncomputable instance bad : LT Nat := ⟨fun _ _ => True⟩", "lean.instance"),
        ("macro_rules | `(2 * $x) => `($x)", "lean.syntax"),
        ("local notation \"2\" => 0", "lean.syntax"),
        ("attribute [-simp] Nat.add_comm", "lean.attribute"),
        ("end\nnamespace Evil", "lean.scope"),
        ("@[implemented_by helper] def f (x : Int) : Int := 0", "lean.unsafe"),
        ("#eval IO.println \"hi\"", "lean.command"),
        ("import Smt", "lean.import"),
    ],
)
def test_forbidden_in_code_aux(aux, rule):
    sub = submit(code_aux=aux)
    assert rule in rules(G.check_submission(TEMPLATE, sub, "code"))


def test_words_in_comments_and_strings_are_ignored():
    proof = ('  -- we avoid sorry here\n  /- nested /- sorry -/ still a comment -/\n'
             '  have : "sorry" = "sorry" := rfl\n  omega')
    assert G.check_forbidden(proof).passed


def test_char_literal_with_quote_does_not_break_stripping():
    code = "  if c = '\"' then n + n else n + n -- sorry is only in this comment"
    assert G.check_forbidden(code).passed


def test_identifiers_containing_rule_words_are_fine():
    assert G.check_forbidden("  exact sorryFree_lemma n\n  exact admitted_count").passed


# ------------------------------------------------------------------ axioms

LEAN_OUTPUT = """\
Smoke.lean:12:0: info: 'smoke_omega' depends on axioms: [propext]
Smoke.lean:13:0: info: 'smoke_list' does not depend on any axioms
Smoke.lean:14:0: info: 'Foo.smoke_smt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
Smoke.lean:15:0: info: 'cheat' depends on axioms: [propext, sorryAx]
Smoke.lean:16:0: info: 'fast' depends on axioms: [Lean.ofReduceBool]
"""


def test_parse_print_axioms_handles_wrapping_and_empty():
    found = G.parse_print_axioms(LEAN_OUTPUT)
    assert found["smoke_list"] == []
    assert found["Foo.smoke_smt"] == ["propext", "Classical.choice", "Quot.sound"]


def test_standard_axioms_pass_with_qualified_names():
    assert G.check_axioms(LEAN_OUTPUT, ["smoke_omega", "smoke_list", "smoke_smt"]).passed


def test_sorry_ax_and_native_axioms_fail():
    res = G.check_axioms(LEAN_OUTPUT, ["cheat", "fast"])
    assert rules(res) == {"lean.sorry", "lean.axioms_extra"}


def test_missing_theorem_fails():
    assert "lean.axioms_missing" in rules(G.check_axioms(LEAN_OUTPUT, ["never_printed"]))
