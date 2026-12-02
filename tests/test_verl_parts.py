"""verl option B without verl: the token-level episode driver, the verifier service, the dataset rows."""

import asyncio
import json
import threading
from http.server import ThreadingHTTPServer

from agentic_fvrl.agent.env import Budget
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.train.verl_episode import play
from agentic_fvrl.verifiers import FakeVerifier
from agentic_fvrl.verifiers.remote import RemoteVerifier
from agentic_fvrl.verifiers.server import Service, make_handler


def call(name, **args):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


class ToyTokens:
    """A 'tokenizer' with one token per character, and merge functions like verl's."""

    def __init__(self, replies):
        self.replies = list(replies)

    @staticmethod
    def enc(text):
        return [ord(c) for c in text]

    @staticmethod
    def dec(ids):
        return "".join(chr(i) for i in ids)

    @staticmethod
    def render(msgs):
        return ToyTokens.enc("".join(f"<{m['role']}>{m['content']}" for m in msgs))

    async def build_initial(self, msgs):
        return self.render(msgs)

    async def generate(self, ids):
        new = self.enc(self.replies.pop(0) + "<|im_end|>")
        return new, [-0.5] * len(new)                       # like vLLM: logprobs for every new token

    async def merge_assistant(self, runtime, new, mask, lps, new_lps):
        # verl's rule: running logprobs must be a list whenever new logprobs are given
        if new_lps is not None and lps is None:
            raise ValueError("response_logprobs is required when assistant_logprobs is provided")
        return runtime + new, mask + [1] * len(new), (lps or []) + list(new_lps or [])

    async def merge_context(self, prev, msgs, runtime, mask, lps):
        add = self.render(msgs[len(prev):])
        return runtime + add, mask + [0] * len(add), (lps or []) + [0.0] * len(add)


def test_token_episode_masks_only_model_tokens_and_scores(project, tmp_path):
    task = load_tasks("lean", project / "data" / "raw", ids=["verina/verina_basic_1"])[0]
    replies = [call("write_region", region="proof", content="  omega"), call("check", verifier="lean"), call("submit")]
    tok = ToyTokens(replies)
    ep = asyncio.run(play(task, {"lean": FakeVerifier("lean", "")}, tmp_path, Budget(),
                          build_initial=tok.build_initial, generate=tok.generate,
                          merge_assistant=tok.merge_assistant, merge_context=tok.merge_context,
                          decode=tok.dec, response_length=100_000))
    assert ep.info["solved"] and ep.info["termination"] == "submitted" and ep.turns == 3
    assert ep.reward == 1.0 - 0.01 * ep.info["checks"]
    model_text = "".join(chr(t) for t, m in zip(ep.response_ids, ep.response_mask, strict=True) if m)
    assert model_text == "".join(r + "<|im_end|>" for r in replies)          # exactly what was generated
    ctx_text = "".join(chr(t) for t, m in zip(ep.response_ids, ep.response_mask, strict=True) if not m)
    assert "<tool_response>" in ctx_text and "<user>" in ctx_text
    assert len(ep.response_logprobs) == len(ep.response_ids)                 # aligned with the tokens


def test_token_episode_stops_at_response_budget_and_is_scored(project, tmp_path):
    task = load_tasks("lean", project / "data" / "raw", ids=["verina/verina_basic_1"])[0]
    tok = ToyTokens([call("write_region", region="proof", content="  omega")] + ["thinking..." * 50] * 50)
    ep = asyncio.run(play(task, {"lean": FakeVerifier("lean", "")}, tmp_path, Budget(max_turns=100,
                          max_tool_calls=100), build_initial=tok.build_initial, generate=tok.generate,
                          merge_assistant=tok.merge_assistant, merge_context=tok.merge_context,
                          decode=tok.dec, response_length=1500))
    assert ep.info["termination"] == "context_budget" and ep.info["solved"]     # files written so far still count
    assert len(ep.response_ids) == len(ep.response_mask) <= 1500


def test_verifier_service_round_trip(project, tmp_path):
    svc = Service(["lean"], fake=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}"
        task = svc.tasks["verina/verina_basic_1"]
        rv = RemoteVerifier("lean", url, retries=1)
        good = task.apply_edit(task.files, "proof", "  omega")
        assert rv.check(task, good, tmp_path).ok
        bad = rv.check(task, task.files, tmp_path)                 # starts from sorry
        assert not bad.ok and bad.diagnostics
        # the agent cannot smuggle in new files through the service
        sneaky = {**good, "extra.lean": "axiom cheat : False"}
        assert rv.check(task, sneaky, tmp_path).ok
        unknown = RemoteVerifier("wp", url, retries=1).check(task, good, tmp_path)
        assert not unknown.ok and "not available" in unknown.diagnostics[0].message
    finally:
        srv.shutdown()


def test_remote_verifier_reports_unavailable_service(project, tmp_path):
    task = load_tasks("lean", project / "data" / "raw", limit=1)[0]
    r = RemoteVerifier("lean", "http://127.0.0.1:9", retries=1).check(task, task.files, tmp_path)
    assert not r.ok and r.summary == "verifier service unavailable"


def test_verl_rows_cover_split(project):
    from agentic_fvrl.train.verl_data import rows
    (project / "configs" / "splits").mkdir(parents=True, exist_ok=True)
    (project / "configs" / "splits" / "lean.json").write_text(
        json.dumps({"test_groups": {"g": ["verina/verina_basic_2"]}}))
    train, val = rows("lean", "train", project), rows("lean", "all", project)
    assert [r["extra_info"]["task_id"] for r in train] == ["verina/verina_basic_1"]
    assert {r["extra_info"]["split"] for r in val} == {"train", "test"} and len(val) == 2
    r = train[0]
    assert r["agent_name"] == "agentic_fvrl" and [m["role"] for m in r["prompt"]] == ["system", "user"]


# ------------------------------------------------------------------ the verl adapter, against a stand-in verl

def _fake_verl(monkeypatch):
    """Minimal stand-ins for the verl classes the adapter uses, with verl's contracts."""
    import sys
    import types

    import pytest
    pydantic = pytest.importorskip("pydantic")      # present in rl.sif; optional in the gateway venv
    BaseModel = pydantic.BaseModel

    class AgentLoopMetrics(BaseModel):
        generate_sequences: float = 0.0
        tool_calls: float = 0.0
        compute_score: float = 0.0
        num_preempted: int = -1

    class AgentLoopOutput(BaseModel):
        prompt_ids: list[int]
        response_ids: list[int]
        response_mask: list[int]
        response_logprobs: list[float] | None = None
        reward_score: float | None = None
        num_turns: int = 0
        metrics: AgentLoopMetrics
        extra_fields: dict = {}

    class AgentLoopBase:
        def __init__(self, tokenizer, server_manager, response_length):
            self.tokenizer, self.server_manager = tokenizer, server_manager
            self.rollout_config = types.SimpleNamespace(response_length=response_length)

        async def ct_build_initial_tokens(self, messages):
            return ToyTokens.render(messages)

        async def ct_merge_assistant_token(self, runtime, new, mask, lps=None, assistant_logprobs=None):
            if assistant_logprobs is not None and lps is None:
                raise ValueError("response_logprobs is required when assistant_logprobs is provided")
            return (types.SimpleNamespace(token_ids=runtime + new), mask + [1] * len(new),
                    (lps or []) + list(assistant_logprobs or []))

        async def ct_merge_context_msg(self, prev, msgs, runtime, mask, lps=None):
            add = ToyTokens.render(msgs[len(prev):])
            return types.SimpleNamespace(token_ids=runtime + add), mask + [0] * len(add), (lps or []) + [0.0] * len(add)

    mod = types.ModuleType("verl.experimental.agent_loop.agent_loop")
    mod.AgentLoopBase, mod.AgentLoopMetrics, mod.AgentLoopOutput = AgentLoopBase, AgentLoopMetrics, AgentLoopOutput
    mod.register = lambda name: (lambda cls: cls)
    for name in ("verl", "verl.experimental", "verl.experimental.agent_loop"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "verl.experimental.agent_loop.agent_loop", mod)
    monkeypatch.delitem(sys.modules, "agentic_fvrl.train.verl_agent", raising=False)


def test_verl_adapter_output_carries_engine_fields_and_logprobs(project, monkeypatch):
    import types

    _fake_verl(monkeypatch)
    from agentic_fvrl.train import verl_agent

    replies = [call("write_region", region="proof", content="  omega"), call("submit")]

    class Server:
        def __init__(self):
            self.n = 0

        async def generate(self, request_id, prompt_ids, sampling_params):
            self.n += 1
            ids = ToyTokens.enc(replies.pop(0) + "<|im_end|>")
            return types.SimpleNamespace(token_ids=ids, log_probs=[-0.1] * len(ids),
                                         extra_fields={"min_global_steps": 3, "max_global_steps": 3 + self.n})

    class Tok:
        unk_token_id = -1

        def convert_tokens_to_ids(self, t):
            return 999

        def decode(self, ids, skip_special_tokens=False):
            return ToyTokens.dec(ids)

    monkeypatch.setenv("AFVRL_VERIFY_URL", "http://unused")
    monkeypatch.setenv("AFVRL_RUN_DIR", "runs/verl/test")
    monkeypatch.setattr(verl_agent, "remote_verifiers", lambda kinds, url: {"lean": FakeVerifier("lean", "")})
    loop = verl_agent.AgenticFVRLAgentLoop(Tok(), Server(), 100_000)
    out = asyncio.run(loop.run({"temperature": 1.0}, extra_info={"task_id": "verina/verina_basic_1", "index": 0}))
    assert out.reward_score == 1.0 and out.extra_fields["afvrl_solved"] == 1.0
    assert out.extra_fields["min_global_steps"] == 3 and out.extra_fields["max_global_steps"] == 5
    assert len(out.response_logprobs) == len(out.response_ids) == len(out.response_mask)
    logged = list((project / "runs" / "verl" / "test" / "rollouts").glob("*.jsonl"))
    assert logged and json.loads(logged[0].read_text().splitlines()[0])["solved"] is True
