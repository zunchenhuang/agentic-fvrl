"""Shared fixtures: a tiny project root with VERINA- and ACSL-by-Example-shaped data."""

from __future__ import annotations

from pathlib import Path

import pytest

LEAN_TASK = """\
-- !benchmark @start import type=solution
-- !benchmark @end import

-- !benchmark @start solution_aux
-- !benchmark @end solution_aux

-- !benchmark @start precond_aux
-- !benchmark @end precond_aux

@[reducible, simp]
def double_precond (n : Nat) : Prop :=
  -- !benchmark @start precond
  True
  -- !benchmark @end precond

-- !benchmark @start code_aux
-- !benchmark @end code_aux

def double (n : Nat) (h_precond : double_precond (n)) : Nat :=
  -- !benchmark @start code
  n + n
  -- !benchmark @end code

-- !benchmark @start postcond_aux
-- !benchmark @end postcond_aux

@[reducible, simp]
def double_postcond (n : Nat) (result : Nat) (h_precond : double_precond (n)) :=
  -- !benchmark @start postcond
  result = 2 * n
  -- !benchmark @end postcond

-- !benchmark @start proof_aux
-- !benchmark @end proof_aux

theorem double_spec_satisfied (n : Nat) (h_precond : double_precond (n)) :
    double_postcond (n) (double (n) h_precond) h_precond := by
  -- !benchmark @start proof
  sorry
  -- !benchmark @end proof
"""

TYPEDEFS_H = """\
#ifndef TYPEDEFS_H
#define TYPEDEFS_H
typedef int value_type;
typedef unsigned int size_type;
#endif
"""

FIND_H = """\
#ifndef FIND_H
#define FIND_H
#include "typedefs.h"
/*@
  requires valid: \\valid_read(a + (0..n-1));
  assigns \\nothing;
  ensures result: 0 <= \\result <= n;
*/
size_type find(const value_type* a, size_type n, value_type v);
#endif
"""

FIND_C = """\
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
      return i;
    }
  }
  return n;
}
"""


@pytest.fixture()
def project(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "PROJ_ROOT"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "versions.env").write_text("LEAN_TOOLCHAIN=leanprover/lean4:v4.24.0\n")
    (root / "env.sh").write_text("# stub\n")
    v = root / "data" / "raw" / "verina" / "datasets" / "verina"
    for name in ("verina_basic_1", "verina_basic_2"):
        (v / name).mkdir(parents=True)
        (v / name / "task.lean").write_text(LEAN_TASK)
        (v / name / "description.txt").write_text("Double a natural number.")
    sa = root / "data" / "raw" / "acsl-by-example" / "StandardAlgorithms"
    (sa / "Nonmutating").mkdir(parents=True)
    (sa / "typedefs.h").write_text(TYPEDEFS_H)
    (sa / "Nonmutating" / "find.h").write_text(FIND_H)
    (sa / "Nonmutating" / "find.c").write_text(FIND_C)
    monkeypatch.setenv("PROJ_ROOT", str(root))
    return root.resolve()
