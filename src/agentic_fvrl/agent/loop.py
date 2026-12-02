"""The agent loop: policy <-> environment until submit or budget exhaustion.

Produces an ``Episode``: the full message transcript (exactly what the model
saw and produced -- the unit RL trains on), per-turn timings and token
counts, every tool event, the final verifier results, the gate verdict and
the reward. Episodes are written as JSON lines and are the input of the
observability component.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from agentic_fvrl.agent.env import AgentEnv, Budget
from agentic_fvrl.agent.policy import ContextOverflow, Policy, PolicyError
from agentic_fvrl.tasks.base import Task
from agentic_fvrl.verifiers.base import Verifier

ELIDED = "<tool_response>\n[elided: older tool output]\n</tool_response>"
SHORTENED = "\n[... older reply shortened ...]"
CUT_OFF_NOTE = ("\n(Your reply was cut off at the token limit. Reply with one short <tool_call> "
                "block and keep explanations brief.)")
KEEP_CUT_OFF = 1500   # characters of a cut-off reply kept in the transcript


@dataclass
class Episode:
    episode_id: str
    task: dict
    policy: str
    budget: dict
    messages: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)       # per generation: tokens, seconds, finish
    events: list[dict] = field(default_factory=list)      # per tool call (from the env)
    result: dict = field(default_factory=dict)
    started: float = 0.0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def compact(messages: list[dict], keep_last_tool_responses: int, keep_last_replies: int = 4,
            long_reply: int = 1500) -> list[dict]:
    """Bound the context length.

    The system prompt, the task message and every assistant turn stay in place, so
    the model keeps track of what it did. Older tool responses become a stub, and
    older replies longer than ``long_reply`` characters (whole proofs, rambling) are
    shortened to their beginning.
    """
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "user" and i > 1
                and m["content"].startswith("<tool_response>")]
    old = set(tool_idx[:-keep_last_tool_responses]) if keep_last_tool_responses > 0 else set(tool_idx)
    reply_idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    old_replies = set(reply_idx[:-keep_last_replies]) if keep_last_replies > 0 else set(reply_idx)
    out = []
    for i, m in enumerate(messages):
        if i in old:
            out.append({"role": m["role"], "content": ELIDED})
        elif i in old_replies and len(m["content"]) > long_reply:
            out.append({"role": m["role"], "content": m["content"][:300] + SHORTENED})
        else:
            out.append(m)
    return out


def run_episode(task: Task, policy: Policy, verifiers: dict[str, Verifier], workdir: Path,
                budget: Budget | None = None, episode_id: str = "", keep_last_tool_responses: int = 4,
                exact_transcript: bool = False) -> Episode:
    """Play one episode.

    exact_transcript=True (RL rollouts): no compaction and no shortening of cut-off
    replies, so ``Episode.messages`` is exactly the context the model generated from at
    every turn; a trainer can then score each reply against the true prompt.
    """
    budget = budget or Budget()
    env = AgentEnv(task, verifiers, workdir, budget)
    ep = Episode(episode_id or task.task_id, task.to_dict(), policy.name, budget.__dict__.copy(),
                 started=time.time())
    messages = [{"role": "system", "content": env.system_prompt()},
                {"role": "user", "content": env.reset()}]
    while not env.done:
        try:
            gen = policy.generate(messages if exact_transcript else compact(messages, keep_last_tool_responses))
        except ContextOverflow as e:
            ep.turns.append({"error": str(e)[:500]})
            env.abort("context_budget")
            break
        except PolicyError as e:
            ep.turns.append({"error": str(e)[:500]})
            env.abort("policy_error")
            break
        cut_off = gen.finish_reason == "length"
        # A reply cut off at the token limit is usually rambling without a tool call;
        # keeping all of it would fill the context window in a few turns.
        shorten = cut_off and not exact_transcript and len(gen.text) > KEEP_CUT_OFF
        kept = gen.text[:KEEP_CUT_OFF] + SHORTENED if shorten else gen.text
        messages.append({"role": "assistant", "content": kept})
        ep.turns.append({"prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens,
                         "finish_reason": gen.finish_reason, "seconds": round(gen.seconds, 3)})
        response = env.step(gen.text)
        messages.append({"role": "user", "content": response + (CUT_OFF_NOTE if cut_off and not env.done else "")})

    res = env.result
    assert res is not None
    ep.messages = messages
    ep.events = env.events
    ep.seconds = res.seconds
    ep.result = episode_result(task, res)
    return ep


def episode_result(task: Task, res) -> dict:
    """The JSON-able result of a finished AgentEnv (shared by the runner, GRPO and verl)."""
    return {
        "termination": res.termination,
        **res.reward.to_dict(),
        "gate": res.gate.to_dict(),
        "final_checks": {k: v.to_dict() for k, v in res.final_checks.items()},
        "counters": res.counters,
        "final_main_file": res.final_files[task.main_file],
    }
