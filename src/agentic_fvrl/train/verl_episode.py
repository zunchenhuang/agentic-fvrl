"""One agent episode at the token level, independent of verl (so it can be tested without it).

The verl agent loop (agentic_fvrl.train.verl_agent) supplies four async callables; this
driver plays the same AgentEnv as the runner and option-A GRPO:

  build_initial(messages)                         -> prompt token ids
  generate(token_ids)                             -> (new token ids, their logprobs or None)
  merge_assistant(runtime, new, mask, lps, new_lps) -> (runtime, mask, lps)    mask: 1 for these tokens
  merge_context(prev_msgs, msgs, runtime, mask, lps) -> (runtime, mask, lps)   mask: 0 for these tokens
  decode(token_ids)                               -> text

Only tokens the model generated get mask 1; tool responses are context (mask 0). The
episode stops when the env is done or the response budget is spent (scored as is).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_fvrl.agent.env import AgentEnv, Budget
from agentic_fvrl.agent.loop import episode_result
from agentic_fvrl.tasks.base import Task
from agentic_fvrl.train.grpo_math import rl_reward
from agentic_fvrl.verifiers.base import Verifier

_END_MARKERS = ("<|im_end|>", "<|endoftext|>")


@dataclass
class TokenEpisodeResult:
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float] | None
    reward: float
    result: dict
    messages: list[dict]
    turns: int
    info: dict = field(default_factory=dict)


async def play(task: Task, verifiers: dict[str, Verifier], workdir: Path, budget: Budget, *,
               build_initial: Callable[[list[dict]], Awaitable[list[int]]],
               generate: Callable[[list[int]], Awaitable[tuple[list[int], list[float] | None]]],
               merge_assistant: Callable[..., Awaitable[tuple[list[int], list[int], Any]]],
               merge_context: Callable[..., Awaitable[tuple[list[int], list[int], Any]]],
               decode: Callable[[list[int]], str],
               response_length: int, solve_bonus: float = 0.5, check_cost: float = 0.01) -> TokenEpisodeResult:
    loop = asyncio.get_running_loop()
    env = AgentEnv(task, verifiers, workdir, budget)
    messages = [{"role": "system", "content": env.system_prompt()},
                {"role": "user", "content": env.reset()}]
    runtime = await build_initial(messages)
    n_prompt = len(runtime)
    mask: list[int] = []
    # Running logprobs start as an empty list (not None): verl's merge requires a list
    # whenever the engine returns logprobs for the new tokens.
    lps: list[float] | None = []
    turns = 0
    while not env.done:
        if len(mask) >= response_length:
            await loop.run_in_executor(None, env.abort, "context_budget")
            break
        new_ids, new_lps = await generate(runtime)
        turns += 1
        runtime, mask, lps = await merge_assistant(runtime, new_ids, mask, lps, new_lps)
        text = decode(new_ids)
        for m in _END_MARKERS:
            text = text.replace(m, "")
        # Verifier calls block for seconds to minutes: keep them off the event loop.
        reply = await loop.run_in_executor(None, env.step, text)
        messages.append({"role": "assistant", "content": text})
        if env.done:
            break
        prev = list(messages)
        messages.append({"role": "user", "content": reply})
        runtime, mask, lps = await merge_context(prev, messages, runtime, mask, lps)
    if env.result is None:                       # defensive: never leave without a score
        await loop.run_in_executor(None, env.abort, "context_budget")
    result = episode_result(task, env.result)
    response = runtime[n_prompt:]
    return TokenEpisodeResult(
        prompt_ids=runtime[:n_prompt], response_ids=response[:response_length],
        response_mask=mask[:response_length], response_logprobs=lps[:response_length] if lps else None,
        reward=rl_reward(result, solve_bonus, check_cost), result=result, messages=messages, turns=turns,
        info={"task_id": task.task_id, "solved": bool(result.get("solved")),
              "task_score": float(result.get("task_score") or 0.0), "termination": result["termination"],
              "gate_passed": bool(result.get("gate_passed")),
              "gate_rules_attempted": sorted({r for ev in env.events for r in ev.get("gate_rules", [])}),
              "checks": env.counters.get("checks", 0)},
    )
