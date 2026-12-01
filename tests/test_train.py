import json

from agentic_fvrl.train.sft_data import build
from agentic_fvrl.train.sft_data import main as sft_main
from agentic_fvrl.train.splits import in_split, load_split


def _ep(tid, sample, solved=True, gate=True, term="submitted", final="x", n_turns=2):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"task {tid}"}]
    for i in range(n_turns):
        msgs += [{"role": "assistant", "content": f"<tool_call>{i}</tool_call>"},
                 {"role": "user", "content": "<tool_response>\nok\n</tool_response>"}]
    return {"task": {"task_id": tid, "family": "c"}, "sample": sample, "messages": msgs, "turns": [{}],
            "result": {"solved": solved, "gate_passed": gate, "termination": term, "final_main_file": final}}


def _write_run(root, name, eps):
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    return d


def _write_split(root, test):
    (root / "configs" / "splits").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "splits" / "c.json").write_text(json.dumps({"test_groups": {"g": test}}))


def test_split_helpers(project):
    _write_split(project, ["acsl/A/held"])
    test = load_split(project, "c")["test"]
    assert in_split("acsl/A/held", "test", test) and not in_split("acsl/A/held", "train", test)
    assert in_split("acsl/A/other", "train", test) and in_split("acsl/A/held", "all", test)
    assert load_split(project, "lean")["test"] == set()


def test_sft_keeps_only_verified_submitted_train_episodes(project):
    _write_split(project, ["acsl/T/held"])
    run = _write_run(project, "teacher", [
        _ep("acsl/T/a", 0, final="v1"),
        _ep("acsl/T/a", 1, final="v1"),                    # same final file -> duplicate
        _ep("acsl/T/a", 2, final="v2", n_turns=5),
        _ep("acsl/T/b", 0, solved=False),
        _ep("acsl/T/b", 1, gate=False),                    # verifiers passed but rules broken
        _ep("acsl/T/c", 0, term="tool_budget"),
        _ep("acsl/T/held", 0),                             # test task: never trained on
    ])
    train, val, man = build([run], "c", project, per_task=4, val_frac=0.0, seed=0)
    assert {e["task_id"] for e in train} == {"acsl/T/a"} and len(train) == 2 and val == []
    assert man["rejected"] == {"duplicate_solution": 1, "not_solved": 1, "gate_failed": 1,
                               "ended_tool_budget": 1, "test_task": 1}
    ex = train[0]
    assert ex["messages"][-1]["role"] == "assistant" and ex["messages"][0]["role"] == "system"


def test_sft_per_task_cap_prefers_short_transcripts(project):
    _write_split(project, [])
    run = _write_run(project, "t2", [_ep("acsl/T/a", i, final=f"v{i}", n_turns=6 - i) for i in range(5)])
    train, _, man = build([run], "c", project, per_task=2, val_frac=0.0, seed=0)
    assert sorted(e["turns"] for e in train) == [2, 3] and man["rejected"]["over_per_task_cap"] == 3


def test_sft_cli_writes_files(project):
    _write_split(project, [])
    _write_run(project, "t3", [_ep("acsl/T/a", 0), _ep("acsl/T/b", 0)])
    assert sft_main(["--runs", "runs/t3", "--out", "data/sft/test", "--val-frac", "0"]) == 0
    out = project / "data" / "sft" / "test"
    assert len((out / "train.jsonl").read_text().splitlines()) == 2
    assert json.loads((out / "manifest.json").read_text())["train_examples"] == 2


def test_val_holds_one_example_from_tasks_with_three_or_more(project):
    _write_split(project, [])
    eps = [_ep("acsl/T/a", i, final=f"a{i}") for i in range(3)] + [_ep("acsl/T/b", 0)]
    run = _write_run(project, "t4", eps)
    train, val, man = build([run], "c", project, per_task=4, val_frac=0.1, seed=0)
    assert len(val) == 1 and val[0]["task_id"] == "acsl/T/a" and len(train) == 3
    assert man["tasks"] == {"acsl/T/a": 3, "acsl/T/b": 1}


# --------------------------------------------------------------------- SFT loss mask

CHATML = (
    "<|im_start|>system\nsys<|im_end|>\n"
    "<|im_start|>user\ntask<|im_end|>\n"
    "<|im_start|>assistant\n<tool_call>A</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>B</tool_call><|im_end|>\n"
)


def test_assistant_spans_cover_replies_only():
    from agentic_fvrl.train.sft import assistant_spans
    got = [CHATML[a:b] for a, b in assistant_spans(CHATML)]
    assert got == ["<tool_call>A</tool_call><|im_end|>", "<tool_call>B</tool_call><|im_end|>"]


def test_label_mask_from_token_offsets():
    from agentic_fvrl.train.sft import assistant_spans, label_mask
    # crude "tokenizer": split on '<' boundaries, keep offsets
    offs, i = [], 0
    while i < len(CHATML):
        j = CHATML.find("<", i + 1)
        j = len(CHATML) if j < 0 else j
        offs.append((i, j))
        i = j
    mask = label_mask(offs, assistant_spans(CHATML))
    targets = "".join(CHATML[a:b] for (a, b), m in zip(offs, mask, strict=True) if m)
    assert targets == "<tool_call>A</tool_call><|im_end|>\n<tool_call>B</tool_call><|im_end|>\n"
    assert "task" not in targets and "tool_response" not in targets and "think" not in targets
