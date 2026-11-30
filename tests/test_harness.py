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
