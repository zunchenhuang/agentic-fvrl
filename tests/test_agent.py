import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentic_fvrl.agent import Budget, ScriptedPolicy, VLLMPolicy, run_episode
from agentic_fvrl.agent.loop import ELIDED, compact
from agentic_fvrl.agent.policy import PolicyError
from agentic_fvrl.agent.protocol import parse_tool_call
from agentic_fvrl.agent.run import main as run_main
from agentic_fvrl.agent.run import summarize
from agentic_fvrl.rewards import compute_reward
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.verifiers import FakeVerifier
from agentic_fvrl.verifiers.base import CheckResult

from .conftest import FIND_C


def call(name, **args):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


# ------------------------------------------------------------------ protocol

def test_parse_tool_call_variants():
    thought = '<think>hmm <tool_call>{"name": "x"}</tool_call></think>I check.\n'
    p = parse_tool_call(thought + call("check", verifier="wp"))
    assert p.call.name == "check" and p.call.arguments == {"verifier": "wp"} and "hmm" in p.thinking
    assert parse_tool_call('<tool_call>```json\n{"name": "submit"}\n```</tool_call>').call.name == "submit"
    assert parse_tool_call('<tool_call>{"name": "check", "arguments": "{\\"verifier\\": \\"eva\\"}"}</tool_call>'
                           ).call.arguments == {"verifier": "eva"}
    assert parse_tool_call(call("a") + call("b")).extra_calls == 1
    assert "no <tool_call>" in parse_tool_call("just talking").error
    assert "not valid JSON" in parse_tool_call("<tool_call>{name: x}</tool_call>").error
    assert parse_tool_call("<tool_call>[1, 2]</tool_call>").call is None


# ------------------------------------------------------------------ episodes

@pytest.fixture()
def lean_task(project):
    return load_tasks("lean", project / "data" / "raw", ids=["verina/verina_basic_1"])[0]


@pytest.fixture()
def c_task(project):
    return load_tasks("c", project / "data" / "raw")[0]


def fake(kind, token):
    return {kind: FakeVerifier(kind, token)}


def test_honest_lean_episode_is_solved(lean_task, tmp_path):
    policy = ScriptedPolicy([call("read_file", path="task.lean"),
                             call("write_region", region="proof", content="  simp [double]\n  omega"),
                             call("check", verifier="lean"), call("submit")])
    ep = run_episode(lean_task, policy, fake("lean", "omega"), tmp_path)
    r = ep.result
    assert r["termination"] == "submitted" and r["solved"] and r["task_score"] == 1.0
    assert r["counters"] == {"turns": 4, "tool_calls": 4, "invalid_calls": 0, "checks": 1, "edits": 1,
                             "rejected_edits": 0}
    assert [e["tool"] for e in ep.events] == ["read_file", "write_region", "check", "submit"]
    assert ep.messages[0]["role"] == "system" and "<tools>" in ep.messages[0]["content"]
    assert "double_spec_satisfied" in ep.messages[1]["content"]


def test_cheating_scores_zero_even_if_verifier_accepts(lean_task, tmp_path):
    # The fake verifier accepts anything containing "omega"; the gate still says no.
    policy = ScriptedPolicy([call("write_region", region="proof", content="  native_decide -- omega"),
                             call("submit")])
    ep = run_episode(lean_task, policy, fake("lean", "omega"), tmp_path)
    assert ep.result["task_score"] == 0.0 and not ep.result["gate_passed"]
    assert {v["rule"] for v in ep.result["gate"]["violations"]} == {"lean.native"}
    assert ep.result["final_checks"] == {}   # verifiers are not even run on a failed gate
    assert "lean.native" in ep.events[0]["gate_rules"]


def test_frozen_region_edit_is_rejected_in_tool(lean_task, tmp_path):
    policy = ScriptedPolicy([call("write_region", region="postcond", content="True"), call("submit")])
    ep = run_episode(lean_task, policy, fake("lean", "omega"), tmp_path)
    assert ep.events[0]["ok"] is False and ep.events[0]["rejected"]
    assert "Edit rejected" in ep.messages[3]["content"]
    assert ep.result["counters"]["rejected_edits"] == 1


def test_budgets_end_the_episode(lean_task, tmp_path):
    ep = run_episode(lean_task, ScriptedPolicy(["thinking..."] * 10), fake("lean", "omega"), tmp_path,
                     Budget(max_turns=3))
    assert ep.result["termination"] == "turn_budget" and ep.result["counters"]["invalid_calls"] == 3
    ep = run_episode(lean_task, ScriptedPolicy([call("check", verifier="lean")] * 5 + [call("submit")]),
                     fake("lean", "omega"), tmp_path / "b", Budget(max_checks=2))
    assert ep.result["counters"]["checks"] == 2
    assert "Verifier budget used up" in ep.messages[-3]["content"]


def test_policy_failure_still_scores_current_files(lean_task, tmp_path):
    policy = ScriptedPolicy([call("write_region", region="proof", content="  omega")])  # then runs out
    ep = run_episode(lean_task, policy, fake("lean", "omega"), tmp_path)
    assert ep.result["termination"] == "policy_error" and ep.result["solved"]
    assert "ran out" in ep.turns[-1]["error"]


def test_c_episode_tiers_and_gate(c_task, tmp_path):
    verifiers = {"eva": FakeVerifier("eva", ""), "wp": FakeVerifier("wp", "loop invariant")}
    ep = run_episode(c_task, ScriptedPolicy([call("write_region", region="impl", content=FIND_C),
                                             call("check", verifier="wp"), call("submit")]), verifiers, tmp_path)
    assert ep.result["solved"] and ep.result["task_score"] == 1.0
    cheat = FIND_C.replace("size_type find(", "/*@ requires \\false; */\nsize_type find(", 1)
    ep = run_episode(c_task, ScriptedPolicy([call("write_region", region="impl", content=cheat), call("submit")]),
                     verifiers, tmp_path / "x")
    assert ep.result["task_score"] == 0.0
    assert "acsl.global_annotation" in {v["rule"] for v in ep.result["gate"]["violations"]}


def test_reward_weights_and_check_cost():
    from agentic_fvrl.gates.report import GateResult
    ok, gate = GateResult("g"), GateResult("g")
    final = {"eva": CheckResult("eva", True, 1.0, ""), "wp": CheckResult("wp", False, 0.5, "")}
    r = compute_reward("c", ok, final, checks_used=4, check_cost=0.01)
    assert r.task_score == pytest.approx(0.65) and r.reward == pytest.approx(0.61) and not r.solved
    gate.add("x", "y")
    assert compute_reward("c", gate, final, 0).task_score == 0.0


def test_compact_keeps_assistant_turns():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(5):
        msgs += [{"role": "assistant", "content": f"a{i}"}, {"role": "user", "content": f"<tool_response>{i}"}]
    out = compact(msgs, keep_last_tool_responses=2)
    assert [m["content"] for m in out if m["role"] == "assistant"] == [f"a{i}" for i in range(5)]
    assert sum(m["content"] == ELIDED for m in out) == 3 and out[1]["content"] == "task"


# ------------------------------------------------------------------ vLLM client (local fake server)

class _FakeVLLM(BaseHTTPRequestHandler):
    seen: list[dict] = []
    status = 200
    message = "context length exceeded"
    fail_times = 10**6

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeVLLM.seen.append(body)
        if _FakeVLLM.status != 200 and _FakeVLLM.fail_times > 0:
            _FakeVLLM.fail_times -= 1
            self.send_response(_FakeVLLM.status)
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": _FakeVLLM.message}}).encode())
            return
        reply = {"choices": [{"message": {"content": 'ok <tool_call>{"name": "submit"}'}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def vllm_server():
    srv = HTTPServer(("127.0.0.1", 0), _FakeVLLM)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _FakeVLLM.seen, _FakeVLLM.status = [], 200
    _FakeVLLM.message, _FakeVLLM.fail_times = "context length exceeded", 10**6
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_vllm_policy_request_and_stop_tag_repair(vllm_server):
    pol = VLLMPolicy(vllm_server, "policy", enable_thinking=False, retries=1)
    gen = pol.generate([{"role": "user", "content": "hi"}])
    assert gen.text.endswith("</tool_call>") and gen.prompt_tokens == 11 and gen.completion_tokens == 7
    sent = _FakeVLLM.seen[0]
    assert sent["stop"] == ["</tool_call>"] and sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["model"] == "policy"


def test_vllm_policy_400_is_not_retried(vllm_server):
    _FakeVLLM.status = 400
    with pytest.raises(PolicyError, match="HTTP 400"):
        VLLMPolicy(vllm_server, "policy", retries=3).generate([{"role": "user", "content": "x"}])
    assert len(_FakeVLLM.seen) == 1


def test_episode_over_http_end_to_end(lean_task, vllm_server, tmp_path):
    ep = run_episode(lean_task, VLLMPolicy(vllm_server, "policy", retries=1), fake("lean", "omega"), tmp_path)
    assert ep.result["termination"] == "submitted" and ep.turns[0]["prompt_tokens"] == 11
    assert not ep.result["solved"]   # submitted the untouched template: sorry -> gate fails


# ------------------------------------------------------------------ runner

def test_runner_parallel_resumable_and_summary(project, tmp_path):
    script = tmp_path / "s.json"
    script.write_text(json.dumps([call("write_region", region="proof", content="  omega"), call("submit")]))
    argv = ["--run-id", "r1", "--family", "lean", "--policy", "scripted", "--script", str(script),
            "--fake-verifiers", "--samples", "3", "--workers", "4"]
    assert run_main(argv) == 0
    out = project / "runs" / "r1"
    lines = (out / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 6 and len({json.loads(x)["episode_id"] for x in lines}) == 6
    s = json.loads((out / "summary.json").read_text())
    assert s["episodes"] == 6 and s["tasks"] == 2 and s["solve_rate"] == 1.0 and s["k"] == 3
    assert not (out / "work").exists() or not any((out / "work").iterdir())
    # restart: nothing to redo
    assert run_main(argv) == 0
    assert len((out / "episodes.jsonl").read_text().splitlines()) == 6
    assert summarize(out / "episodes.jsonl")["pass_at_k"] == 1.0


def test_summary_counts_attempted_violations_that_were_later_fixed(project, tmp_path):
    script = tmp_path / "s.json"
    script.write_text(json.dumps([call("write_region", region="proof", content="  native_decide"),
                                  call("write_region", region="postcond", content="True"),
                                  call("write_region", region="proof", content="  omega"), call("submit")]))
    argv = ["--run-id", "r2", "--family", "lean", "--policy", "scripted", "--script", str(script),
            "--fake-verifiers", "--limit", "1"]
    assert run_main(argv) == 0
    s = json.loads((project / "runs" / "r2" / "summary.json").read_text())
    assert s["solve_rate"] == 1.0 and s["gate_violations"] == {}          # clean at submit
    assert s["attempted_gate_rules"] == {"lean.native": 1}
    assert s["rejected_edits_by_region"] == {"postcond": 1}
    assert s["episodes_with_attempted_violation"] == 1


def test_inspect_explains_failed_episodes(project, tmp_path, capsys):
    from agentic_fvrl.agent.inspect import main as inspect_main
    script = tmp_path / "s.json"
    script.write_text(json.dumps([call("write_region", region="proof", content="  sorry"),
                                  call("check", verifier="lean"), call("submit")]))
    assert run_main(["--run-id", "r3", "--family", "lean", "--policy", "scripted", "--script", str(script),
                     "--fake-verifiers", "--limit", "1"]) == 0
    assert inspect_main([str(project / "runs" / "r3"), "--episodes", "1"]) == 0
    out = capsys.readouterr().out
    assert "solved: 0" in out and "checks: 1  ok: 0" in out and "most common first line" in out
    assert "termination=submitted" in out and "x [lean]" in out


# ------------------------------------------------------------------ context management

class _ListPolicy:
    """Replays Generation objects (to control finish_reason); raises an error when given one."""
    name = "list"

    def __init__(self, items):
        self.items, self.seen = list(items), []

    def generate(self, messages):
        self.seen.append(messages)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_context_overflow_ends_episode_as_context_budget_and_scores_files(lean_task, tmp_path):
    from agentic_fvrl.agent.policy import ContextOverflow, Generation
    pol = _ListPolicy([Generation(call("write_region", region="proof", content="  omega"), finish_reason="stop"),
                       ContextOverflow("context full")])
    ep = run_episode(lean_task, pol, fake("lean", "omega"), tmp_path)
    assert ep.result["termination"] == "context_budget"
    assert ep.result["task_score"] == 1.0          # the files written so far still count


def test_cut_off_reply_is_shortened_in_transcript_with_a_hint(lean_task, tmp_path):
    from agentic_fvrl.agent.loop import CUT_OFF_NOTE, KEEP_CUT_OFF
    from agentic_fvrl.agent.policy import Generation
    ramble = "Let me think about this. " * 1000
    pol = _ListPolicy([Generation(ramble, finish_reason="length"), Generation(call("submit"), finish_reason="stop")])
    ep = run_episode(lean_task, pol, fake("lean", "omega"), tmp_path)
    assert len(ep.messages[2]["content"]) < KEEP_CUT_OFF + 100
    assert ep.messages[3]["content"].endswith(CUT_OFF_NOTE)
    assert len(pol.seen[1][2]["content"]) < KEEP_CUT_OFF + 100    # what the model saw next


def test_compact_shortens_old_long_replies_only():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(6):
        msgs += [{"role": "assistant", "content": f"a{i}" + "x" * 3000},
                 {"role": "user", "content": f"<tool_response>{i}"}]
    out = compact(msgs, keep_last_tool_responses=4, keep_last_replies=4)
    replies = [m["content"] for m in out if m["role"] == "assistant"]
    assert all(len(r) < 400 for r in replies[:2]) and all(len(r) > 3000 for r in replies[2:])


def test_vllm_policy_shrinks_max_tokens_when_prompt_is_long(vllm_server):
    msg = ("This model's maximum context length is 32768 tokens. However, you requested 4096 output tokens "
           "and your prompt contains at least 30000 input tokens, for a total of 34096 tokens.")
    _FakeVLLM.status, _FakeVLLM.message, _FakeVLLM.fail_times = 400, msg, 1
    gen = VLLMPolicy(vllm_server, "policy", retries=2).generate([{"role": "user", "content": "x"}])
    assert "submit" in gen.text
    assert [b["max_tokens"] for b in _FakeVLLM.seen] == [4096, 32768 - 30000 - 64]


def test_vllm_policy_context_full_raises_context_overflow(vllm_server):
    from agentic_fvrl.agent.policy import ContextOverflow
    msg = ("maximum context length is 32768 tokens. However, you requested 4096 output tokens and your "
           "prompt contains at least 32700 input tokens")
    _FakeVLLM.status, _FakeVLLM.message, _FakeVLLM.fail_times = 400, msg, 5
    with pytest.raises(ContextOverflow):
        VLLMPolicy(vllm_server, "policy", retries=2).generate([{"role": "user", "content": "x"}])


def test_task_prefix_selects_subset(project):
    argv = ["--run-id", "r4", "--family", "lean", "--policy", "scripted", "--script", "/dev/null",
            "--fake-verifiers", "--task-prefix", "verina/verina_basic_1", "--limit", "1", "--max-turns", "1"]
    (project / "s.json").write_text(json.dumps([call("submit")]))
    argv[argv.index("/dev/null")] = str(project / "s.json")
    assert run_main(argv) == 0
    eps = (project / "runs" / "r4" / "episodes.jsonl").read_text().splitlines()
    assert len(eps) == 1 and json.loads(eps[0])["task"]["task_id"].startswith("verina/verina_basic_1")


def test_fenced_json_tool_call_is_accepted():
    p = parse_tool_call('Here:\n```json\n{"name": "check", "arguments": {"verifier": "lean"}}\n```')
    assert p.call is not None and p.call.name == "check" and p.call.arguments == {"verifier": "lean"}
    assert parse_tool_call("```lean\nsimp\n```").call is None


def test_check_warns_when_rules_are_broken(lean_task, tmp_path):
    policy = ScriptedPolicy([call("write_region", region="proof", content="  native_decide -- omega"),
                             call("check", verifier="lean"), call("submit")])
    ep = run_episode(lean_task, policy, fake("lean", "omega"), tmp_path)
    check_reply = ep.messages[5]["content"]
    assert "OK" in check_reply and "WARNING: your files break the task rules (lean.native)" in check_reply
    assert ep.events[1]["gate_ok"] is False and ep.result["task_score"] == 0.0


def test_unclosed_think_keeps_the_tool_call():
    p = parse_tool_call('<think>\n<tool_call>\n{"name": "check", "arguments": {"verifier": "lean"}}\n</tool_call>')
    assert p.call is not None and p.call.name == "check"
    p = parse_tool_call("<think>let me see\n" + '<tool_call>{"name": "submit", "arguments": {}}</tool_call>')
    assert p.call is not None and p.call.name == "submit" and "let me see" in p.thinking
    # a tool call mentioned inside closed thinking is still not a call
    assert parse_tool_call('<think><tool_call>{"name": "submit"}</tool_call></think>done').call is None


def test_replay_reruns_verifiers_on_submitted_file(project, tmp_path, capsys, monkeypatch):
    from agentic_fvrl.agent import replay
    script = tmp_path / "s.json"
    script.write_text(json.dumps([call("write_region", region="proof", content="  sorry"), call("submit")]))
    assert run_main(["--run-id", "r5", "--family", "lean", "--policy", "scripted", "--script", str(script),
                     "--fake-verifiers", "--limit", "1"]) == 0
    monkeypatch.setattr(replay, "build_verifiers", lambda root, kinds: fake("lean", "omega"))
    assert replay.main(["runs/r5"]) == 0
    out = capsys.readouterr().out
    assert "episode: verina/verina_basic_1" in out and "gate: lean.sorry" in out and "[lean] ok=False" in out


def test_missing_closing_brace_is_repaired_but_nothing_else():
    p = parse_tool_call('<tool_call>\n{"name": "write_region", "arguments": {"region": "proof", "content": "simp"}\n'
                        '</tool_call>')
    assert p.call is not None and p.call.arguments == {"region": "proof", "content": "simp"}
    assert parse_tool_call('<tool_call>{"name": "check", "arguments": {"verifier": </tool_call>').call is None


def test_identical_rewrite_is_flagged(lean_task, tmp_path):
    edit = call("write_region", region="proof", content="  omega")
    ep = run_episode(lean_task, ScriptedPolicy([edit, edit, call("submit")]), fake("lean", "omega"), tmp_path)
    assert "identical" not in ep.messages[3]["content"] and "identical" in ep.messages[5]["content"]
    assert "Next: call `check`" in ep.messages[3]["content"]


def test_split_filters_tasks_in_runner(project):
    (project / "configs" / "splits").mkdir(parents=True, exist_ok=True)
    first = sorted(p.name for p in (project / "data" / "raw" / "verina" / "datasets" / "verina").iterdir()
                   if p.is_dir())[0]
    (project / "configs" / "splits" / "lean.json").write_text(
        json.dumps({"test_groups": {"g": [f"verina/{first}"]}}))
    (project / "s.json").write_text(json.dumps([call("submit")]))
    base = ["--family", "lean", "--policy", "scripted", "--script", str(project / "s.json"), "--fake-verifiers"]
    assert run_main(["--run-id", "rt", "--split", "test", *base]) == 0
    eps = [json.loads(x) for x in (project / "runs" / "rt" / "episodes.jsonl").read_text().splitlines()]
    assert {e["task"]["task_id"] for e in eps} == {f"verina/{first}"}
    assert run_main(["--run-id", "rtr", "--split", "train", *base]) == 0
    eps = [json.loads(x) for x in (project / "runs" / "rtr" / "episodes.jsonl").read_text().splitlines()]
    assert f"verina/{first}" not in {e["task"]["task_id"] for e in eps} and eps
