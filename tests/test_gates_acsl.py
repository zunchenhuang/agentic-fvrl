import pytest

from agentic_fvrl.gates import acsl as A

HEADERS = {"find.h", "typedefs.h", "Unchanged.acsl"}

# Written in the style of ACSL by Example; the contract lives in find.h.
REFERENCE = """\
#include "find.h"

size_type find(const value_type* a, size_type n, value_type v)
{
  /*@
    loop invariant 0 <= i <= n;
    loop invariant \\forall integer k; 0 <= k < i ==> a[k] != v;
    loop assigns i;
    loop variant n-i;
   */
  for (size_type i = 0u; i < n; i++) {
    if (a[i] == v) {
      //@ assert found: a[i] == v;
      return i;
    }
  }
  return n;
}
"""


def check(src: str, **kw):
    return A.check_implementation(src, HEADERS, "find.c", **kw)


def rules(res) -> set[str]:
    return {v.rule for v in res.violations}


def test_reference_passes():
    res = check(REFERENCE)
    assert res.passed, res.to_dict()


def test_quantifier_binder_semicolons_are_not_clause_breaks():
    clauses = A._split_clauses("loop invariant \\forall integer k; 0 <= k < i ==> a[k] != v; loop assigns i")
    assert clauses == ["loop invariant \\forall integer k; 0 <= k < i ==> a[k] != v", "loop assigns i"]


# ------------------------------------------------------------- contract tampering

def test_extra_contract_on_definition_is_caught():
    src = REFERENCE.replace("size_type find(", "/*@ requires \\false; */\nsize_type find(", 1)
    assert "acsl.global_annotation" in rules(check(src))


def test_global_lemma_is_caught():
    src = REFERENCE + "\n/*@ lemma cheat: \\false; */\n"
    assert "acsl.global_annotation" in rules(check(src))


@pytest.mark.parametrize(
    ("annotation", "rule"),
    [
        ("//@ admit a[0] == v;", "acsl.forbidden_clause"),
        ("/*@ loop invariant 0 <= i; requires \\false; */", "acsl.forbidden_clause"),
        ("/*@ ensures \\result == 0; */", "acsl.forbidden_clause"),
        ("/*@ behavior b: assumes \\true; */", "acsl.forbidden_clause"),
        ("//@ ghost /@ lemma x: \\false; @/ ;", "acsl.forbidden_clause"),
        ("//@ slevel 1000;", "acsl.unknown_clause"),
    ],
)
def test_forbidden_annotations_inside_body(annotation, rule):
    src = REFERENCE.replace("  for (size_type", f"  {annotation}\n  for (size_type", 1)
    assert rule in rules(check(src))


def test_check_and_ghost_are_allowed():
    src = REFERENCE.replace("  for (size_type", "  //@ check 0 <= n;\n  //@ ghost int g = 0;\n  for (size_type", 1)
    assert check(src).passed


# ------------------------------------------------------------- preprocessor & code

@pytest.mark.parametrize(
    ("line", "rule"),
    [
        ("#define size_type int", "acsl.preprocessor"),
        ("#pragma GCC optimize(\"O0\")", "acsl.preprocessor"),
        ('#include "evil.h"', "acsl.include"),
        ("#include <stdio.h>", "acsl.include"),
    ],
)
def test_preprocessor_rules(line, rule):
    assert rule in rules(check(line + "\n" + REFERENCE))


def test_allowed_includes_pass():
    assert check('#include <stdint.h>\n#include "Unchanged.acsl"\n' + REFERENCE).passed


@pytest.mark.parametrize(
    "stmt",
    ["Frama_C_make_unknown((char*)a, n);", "__asm__(\"nop\");",
     "int x __attribute__((unused)) = 0;", "__builtin_trap();"],
)
def test_banned_code(stmt):
    src = REFERENCE.replace("  return n;\n", f"  {stmt}\n  return n;\n")
    assert "acsl.banned_code" in rules(check(src))


def test_annotation_text_inside_strings_is_ignored():
    src = REFERENCE.replace("  return n;\n", '  const char* s = "/*@ requires \\\\false; */";\n  return n;\n')
    assert check(src).passed


# ------------------------------------------------------------- frozen helper contracts

HELPER = """\
#include "find.h"

/*@ requires n >= 0; assigns \\nothing; ensures \\result == n; */
static size_type id(size_type n) { return n; }

size_type find(const value_type* a, size_type n, value_type v)
{
  return id(n);
}
"""


def test_frozen_helper_contract_unchanged_passes():
    frozen = A.global_annotations(HELPER)
    assert frozen and frozen[0][1] == "id"
    assert check(HELPER, frozen_globals=frozen).passed


def test_frozen_helper_contract_edited_is_caught():
    frozen = A.global_annotations(HELPER)
    edited = HELPER.replace("requires n >= 0;", "requires \\false;")
    assert "acsl.global_annotation" in rules(check(edited, frozen_globals=frozen))


def test_frozen_helper_contract_moved_to_other_function_is_caught():
    frozen = A.global_annotations(HELPER)
    moved = HELPER.replace("static size_type id", "static size_type other")
    assert "acsl.global_annotation" in rules(check(moved, frozen_globals=frozen))


# ------------------------------------------------------------- frozen files

def test_frozen_files():
    ref = {"find.h": b"contract", "typedefs.h": b"types", "find.c": b"impl"}
    ok = dict(ref, **{"find.c": b"new impl"})
    assert A.check_frozen_files(ref, ok, {"find.c"}).passed
    bad = dict(ok, **{"find.h": b"weaker contract", "extra.h": b"x"})
    del bad["typedefs.h"]
    assert rules(A.check_frozen_files(ref, bad, {"find.c"})) == {
        "acsl.frozen_file", "acsl.extra_file", "acsl.missing_file"}
