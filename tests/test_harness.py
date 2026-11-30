from agentic_fvrl.gates.report import GateResult
from agentic_fvrl.rewards import compute_reward
from agentic_fvrl.verifiers import harness
from agentic_fvrl.verifiers.base import CheckResult

from .conftest import FIND_H


def test_prototype_parsing_variants():
    decl = "size_type remove_copy(const value_type *a, size_type n, value_type *b, value_type v);"
    ret, ps = harness.find_prototype([decl], "remove_copy")
    assert ret == "size_type"
    assert [(p.base, p.is_pointer) for p in ps] == [("value_type", True), ("size_type", False),
                                                    ("value_type", True), ("value_type", False)]
    assert harness.find_prototype(["int other(int x);"], "remove_copy") is None


def test_generated_harness_is_bounded_and_well_formed():
    src = harness.generate("find.h", [FIND_H], "find")
    assert '#include "find.h"' in src and '#include "__fc_builtin.h"' in src
    assert f"static value_type afv_arg0[{harness.AFV_W}];" in src
    assert "Frama_C_unsigned_int_interval(0u, 8u)" in src
    assert "//@ split afv_arg1;" in src
    assert "Frama_C_interval(-1000, 1000)" in src
    assert "(void)find(afv_arg0, afv_arg1, afv_arg2);" in src
    assert f"int {harness.HARNESS_MAIN}(void)" in src


def test_unusual_scalars_and_unsupported_signatures():
    src = harness.generate("s.h", ["void shuffle(value_type* a, size_type n, unsigned short* seed);"], "shuffle")
    assert "static unsigned short afv_arg2[8];" in src
    assert harness.generate("p.h", ["void f(value_type** a, size_type n);"], "f") is None


def test_c_tasks_get_a_harness(project):
    from agentic_fvrl.tasks import load_tasks
    t = load_tasks("c", project / "data" / "raw")[0]
    assert t.checks == ("eva", "wp") and "afvrl_eva_main" in t.meta["eva_harness"]
    assert "__afvrl_eva_main.c" not in t.files          # the agent never sees the harness


def test_calibration_filters_tasks_and_drops_eva(project):
    import json

    from agentic_fvrl.tasks import load_tasks
    calib = project / "data" / "processed" / "calibration_c.json"
    calib.parent.mkdir(parents=True, exist_ok=True)
    calib.write_text(json.dumps({"acsl/Nonmutating/find": {"wp": {"ok": True}, "eva": {"ok": False}}}))
    t = load_tasks("c", project / "data" / "raw")[0]
    assert t.checks == ("wp",) and t.meta["calibrated"]
    calib.write_text(json.dumps({"acsl/Nonmutating/find": {"wp": {"ok": False}}}))
    assert load_tasks("c", project / "data" / "raw") == []


def test_reward_renormalizes_without_eva():
    final = {"wp": CheckResult("wp", True, 1.0, "")}
    r = compute_reward("c", GateResult("g"), final, 0)
    assert r.task_score == 1.0 and r.solved


def test_eva_gets_helper_bodies_hidden_from_agent(tmp_path):
    from agentic_fvrl.tasks.c_tasks import load_acsl
    from agentic_fvrl.verifiers.framac import EvaVerifier

    sa = tmp_path / "StandardAlgorithms"
    (sa / "Mutating").mkdir(parents=True)
    (sa / "typedefs.h").write_text("typedef int value_type;\ntypedef unsigned int size_type;\n")
    (sa / "Mutating" / "swap.h").write_text(
        '#include "typedefs.h"\n/*@ requires \\\\valid(p) && \\\\valid(q); assigns *p, *q; */\n'
        "void swap(value_type* p, value_type* q);\n")
    (sa / "Mutating" / "swap.c").write_text(
        '#include "swap.h"\nvoid swap(value_type* p, value_type* q)\n{\n  value_type t = *p; *p = *q; *q = t;\n}\n')
    (sa / "Mutating" / "reverse.h").write_text(
        '#include "swap.h"\n/*@ requires \\\\valid(a + (0..n-1)); assigns a[0..n-1]; */\n'
        "void reverse(value_type* a, size_type n);\n")
    (sa / "Mutating" / "reverse.c").write_text(
        '#include "reverse.h"\nvoid reverse(value_type* a, size_type n)\n{\n  const size_type half = n / 2u;\n'
        "  /*@ loop invariant 0 <= i <= half; loop assigns i, a[0..n-1]; loop variant half - i; */\n"
        "  for (size_type i = 0u; i < half; ++i) {\n    swap(&a[i], &a[n - 1u - i]);\n  }\n}\n")
    tasks = {t.task_id: t for t in load_acsl(sa)}
    t = tasks["acsl/Mutating/reverse"]
    assert t.meta["eva_helpers"] == {"swap.c": (sa / "Mutating" / "swap.c").read_text()}
    assert "swap.c" not in t.files                         # the agent never sees helper bodies
    cmd = EvaVerifier(ctr="ctr").command(tmp_path, t)
    assert str(tmp_path / "swap.c") in cmd and cmd.index(str(tmp_path / "swap.c")) < cmd.index("-eva")
