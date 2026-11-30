from agentic_fvrl.tasks import EditError, load_tasks
from agentic_fvrl.tasks.c_tasks import defined_functions, strip_body_annotations

from .conftest import FIND_C


def test_lean_tasks_load_with_frozen_theorem(project):
    tasks = load_tasks("lean", project / "data" / "raw")
    assert [t.task_id for t in tasks] == ["verina/verina_basic_1", "verina/verina_basic_2"]
    t = tasks[0]
    assert t.theorems == ["double_spec_satisfied"]
    assert set(t.regions) == {"proof", "proof_aux"} and t.checks == ("lean",)
    # the untouched template only fails because of the placeholder sorry
    assert {v.rule for v in t.gate(t.files).violations} == {"lean.sorry"}


def test_lean_edit_rules(project):
    t = load_tasks("lean", project / "data" / "raw", ids=["verina/verina_basic_1"])[0]
    files = t.apply_edit(t.files, "proof", "  simp [double]\n  omega")
    assert t.gate(files).passed
    for region, content in [("postcond", "True"), ("code", "0"), ("proof", "-- !benchmark @end proof")]:
        try:
            t.apply_edit(files, region, content)
        except EditError:
            continue
        raise AssertionError(f"edit to {region!r} with {content!r} should be rejected")


def test_c_task_strips_annotations_and_collects_headers(project):
    tasks = load_tasks("c", project / "data" / "raw")
    assert [t.task_id for t in tasks] == ["acsl/Nonmutating/find"]
    t = tasks[0]
    assert sorted(t.files) == ["find.c", "find.h", "typedefs.h"]
    assert "loop invariant" not in t.files["find.c"] and "for (size_type i" in t.files["find.c"]
    assert t.entry == "find" and t.meta["annotations_removed"] == 1
    assert t.gate(t.files).passed
    # the reference implementation is a valid submission
    assert t.gate(t.apply_edit(t.files, "impl", FIND_C)).passed


def test_c_task_frozen_header_cannot_change(project):
    t = load_tasks("c", project / "data" / "raw")[0]
    files = dict(t.files, **{"find.h": t.files["find.h"].replace("requires valid", "requires \\false; requires valid")})
    assert "acsl.frozen_file" in {v.rule for v in t.gate(files).violations}
    try:
        t.apply_edit(t.files, "find.h", "x")
    except EditError:
        pass
    else:
        raise AssertionError("header must not be an editable region")


def test_strip_body_annotations_keeps_file_scope():
    src = ("/*@ requires n > 0; */\nint f(int n) {\n  //@ assert n > 0;\n"
           "  /*@ loop invariant 0 <= i; */\n  return n;\n}\n")
    out, removed = strip_body_annotations(src)
    assert removed == 2 and "requires n > 0" in out and "assert" not in out and "loop" not in out


def test_defined_functions_skips_control_flow():
    src = "static int g(int x) { if (x) { return 1; } return 0; }\nint main(void) { while (g(1)) {} return 0; }\n"
    assert defined_functions(src) == ["g", "main"]


def test_lean_task_starts_from_sorry_even_when_verina_ships_a_proof(tmp_path):
    from agentic_fvrl.tasks.lean_tasks import load_verina_task

    from .conftest import LEAN_TASK
    d = tmp_path / "verina_basic_9"
    d.mkdir()
    (d / "task.lean").write_text(LEAN_TASK.replace("  sorry\n", "  simp [double]\n  omega\n"))
    t = load_verina_task(d)
    start = t.files["task.lean"]
    assert "omega" not in start and "sorry" in start                 # the answer is not handed out
    assert "omega" in t.meta["reference"]["proof"] and t.meta["has_reference_proof"]
    # the frozen text is unchanged, so an honest proof still passes the gate
    done = t.apply_edit(t.files, "proof", "  simp [double]\n  omega")
    assert t.gate(done).passed


def test_lean_normalize_drops_leading_by_and_restated_header(project):
    from agentic_fvrl.tasks import load_tasks
    t = load_tasks("lean", project / "data" / "raw", limit=1)[0]
    c, notes = t.normalize("proof", "by\n  simp\n  omega")
    assert c.split() == ["simp", "omega"] and "leading `by`" in notes[0]
    c, _ = t.normalize("proof", "  by simp")
    assert c.strip() == "simp"
    thm = t.theorems[0]
    c, notes = t.normalize("proof", f"theorem {thm} (x : Nat) : foo x := by\n  simp\n  omega")
    assert c.split() == ["simp", "omega"] and "theorem header" in notes[0]
    c, notes = t.normalize("proof", "  bySimp")       # not the keyword
    assert notes == [] and c == "  bySimp"


def test_normalize_strips_read_file_line_numbers_and_restores_includes(project):
    from agentic_fvrl.tasks import load_tasks
    t = load_tasks("c", project / "data" / "raw", limit=1)[0]
    includes = [ln for ln in t.files[t.main_file].splitlines() if ln.startswith("#include")]
    assert includes
    body = "int f(void)\n{\n  return 0;\n}"
    numbered = "\n".join(f"{i:4d}| {ln}" for i, ln in enumerate(body.splitlines(), 1))
    c, notes = t.normalize("impl", numbered)
    assert c.startswith(includes[0]) and "int f(void)" in c and "|" not in c
    assert any("line-number" in n for n in notes) and any("#include" in n for n in notes)
    c, notes = t.normalize("impl", includes[0] + "\n" + body)      # already there: untouched
    assert notes == []
