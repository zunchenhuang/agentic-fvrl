"""verl agent loop for agentic-fvrl (option B: GRPO with verl).

Registered as `agentic_fvrl` (see configs/verl/agent_loop.yaml). Each dataset row carries
`extra_info.task_id`; the loop plays the same AgentEnv as the runner and option-A GRPO,
token by token against verl's vLLM server, with the verifiers reached over HTTP
(agentic_fvrl.verifiers.server runs on the host; verl's workers live inside rl.sif).

Settings come from environment variables (inherited by the Ray workers):
  AFVRL_VERIFY_URL   verifier service, e.g. http://127.0.0.1:8200   (required)
  AFVRL_RUN_DIR      where rollouts are logged (default runs/verl/default)
  AFVRL_MAX_TURNS / AFVRL_MAX_TOOL_CALLS / AFVRL_MAX_CHECKS / AFVRL_MAX_SECONDS   episode budget
  AFVRL_SOLVE_BONUS (0.5) / AFVRL_CHECK_COST (0.01)                              RL reward
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register

from agentic_fvrl.agent.env import Budget
from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.train.verl_episode import play
from agentic_fvrl.verifiers.remote import remote_verifiers

_SPEC_DECODE_KEYS = ("spec_num_draft_tokens", "spec_num_accepted_tokens", "spec_num_verify_steps")
_TASKS: dict[str, Any] = {}
_TASKS_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()


def _task(task_id: str):
    with _TASKS_LOCK:
        if not _TASKS:
            root = project_root()
            for fam in ("c", "lean"):
                try:
                    for t in load_tasks(fam, root / "data" / "raw"):
                        _TASKS[t.task_id] = t
                except FileNotFoundError:
                    pass
    return _TASKS[task_id]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@register("agentic_fvrl")
class AgenticFVRLAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length
        self.url = os.environ["AFVRL_VERIFY_URL"]
        self.budget = Budget(int(_env_float("AFVRL_MAX_TURNS", 24)), int(_env_float("AFVRL_MAX_TOOL_CALLS", 20)),
                             int(_env_float("AFVRL_MAX_CHECKS", 8)), _env_float("AFVRL_MAX_SECONDS", 1800), 0.0)
        self.solve_bonus = _env_float("AFVRL_SOLVE_BONUS", 0.5)
        self.check_cost = _env_float("AFVRL_CHECK_COST", 0.01)
        root = project_root()
        self.run_dir = ensure_inside(root / os.environ.get("AFVRL_RUN_DIR", "runs/verl/default"))
        (self.run_dir / "rollouts").mkdir(parents=True, exist_ok=True)
        stop = self.tokenizer.convert_tokens_to_ids("</tool_call>")
        self.stop_ids = [stop] if isinstance(stop, int) and stop != self.tokenizer.unk_token_id else []

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra = kwargs.get("extra_info") or {}
        task = _task(extra["task_id"])
        request_id = uuid.uuid4().hex
        sp = dict(sampling_params)
        if self.stop_ids:
            sp["stop_token_ids"] = sorted(set((sp.get("stop_token_ids") or []) + self.stop_ids))
        timing = {"generate": 0.0}
        # Bookkeeping the vLLM server attaches to each generation (weights version, spec-decode
        # counters); verl's trainer reads it back, so it is carried exactly like ToolAgentLoop does.
        engine_fields: dict[str, Any] = {}

        def keep_engine_fields(fields: dict[str, Any]) -> None:
            if not engine_fields:
                engine_fields.update(fields)
                return
            if fields.get("max_global_steps") is not None:
                engine_fields["max_global_steps"] = fields["max_global_steps"]
            for key in _SPEC_DECODE_KEYS:
                if key in fields and key in engine_fields:
                    engine_fields[key] = int(engine_fields[key]) + int(fields[key])

        async def build_initial(messages):
            return await self.ct_build_initial_tokens(messages)

        async def generate(ids):
            t0 = time.time()
            out = await self.server_manager.generate(request_id=request_id, prompt_ids=ids, sampling_params=sp)
            timing["generate"] += time.time() - t0
            keep_engine_fields(out.extra_fields or {})
            return out.token_ids, out.log_probs

        async def merge_assistant(runtime, new, mask, lps, new_lps):
            m, mask, lps = await self.ct_merge_assistant_token(runtime, new, mask, lps if (lps or new_lps) else None,
                                                               assistant_logprobs=new_lps or None)
            return m.token_ids, mask, lps

        async def merge_context(prev, msgs, runtime, mask, lps):
            m, mask, lps = await self.ct_merge_context_msg(prev, msgs, runtime, mask, lps or None)
            return m.token_ids, mask, lps

        t0 = time.time()
        ep = await play(task, remote_verifiers(tuple(task.checks), self.url), Path("/nonexistent"), self.budget,
                        build_initial=build_initial, generate=generate, merge_assistant=merge_assistant,
                        merge_context=merge_context,
                        decode=lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False),
                        response_length=self.response_length, solve_bonus=self.solve_bonus,
                        check_cost=self.check_cost)
        self._log(ep, extra, time.time() - t0)
        return AgentLoopOutput(
            prompt_ids=ep.prompt_ids, response_ids=ep.response_ids, response_mask=ep.response_mask,
            response_logprobs=ep.response_logprobs, reward_score=ep.reward,
            num_turns=2 * ep.turns + 1,
            metrics=AgentLoopMetrics(generate_sequences=timing["generate"],
                                     tool_calls=max(0.0, time.time() - t0 - timing["generate"])),
            extra_fields={**engine_fields, "afvrl_solved": float(ep.info["solved"]),
                          "afvrl_task_score": ep.info["task_score"]},
        )

    def _log(self, ep, extra: dict, seconds: float) -> None:
        """Every episode goes to rollouts/<pid>.jsonl: the same observability data as option A."""
        row = {"time": time.time(), "seconds": round(seconds, 1), "reward": ep.reward, **ep.info,
               "index": extra.get("index"), "messages": ep.messages,
               "final_main_file": ep.result.get("final_main_file")}
        with _LOG_LOCK, (self.run_dir / "rollouts" / f"{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
