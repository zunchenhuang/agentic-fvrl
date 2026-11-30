"""AgentEnv: one episode = one task, a budget, tools, and a reward at the end.

    env = AgentEnv(task, verifiers, workdir, Budget())
    obs = env.reset()                    # first user message
    while not env.done:
        obs = env.step(model_text)       # parse one tool call, run it, return the tool response
    result = env.result                  # reward breakdown, gate, final checks, counters

The environment owns all state (current files, counters, timers); the
policy only ever sees text. Episodes are deterministic given the model's
outputs, which makes them replayable for tests and for debugging rollouts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from agentic_fvrl.agent.protocol import parse_tool_call, render_system_prompt, tool_response
from agentic_fvrl.agent.tools import ToolOutcome, numbered, tool_specs
from agentic_fvrl.gates.report import GateResult
from agentic_fvrl.rewards import RewardBreakdown, compute_reward
from agentic_fvrl.tasks.base import EditError, Task
from agentic_fvrl.verifiers.base import CheckResult, Verifier

RULES = """\
- Edit only the editable regions, with `write_region` (it replaces the whole region).
- Use `check` to run a verifier; read its diagnostics and fix your work.
- Forbidden constructs score 0 no matter what the verifiers say: in Lean `sorry`, `admit`,
  `native_decide`, axioms, `unsafe`, new instances/notation/macros, `set_option`, `#` commands;
  in C extra contracts or lemmas, `admit`, `requires`/`ensures` in the .c file,
  preprocessor tricks, `Frama_C_*` builtins.
- Your budget is limited (tool calls, verifier runs, wall time). Submit as soon as the verifiers accept.
"""


@dataclass
class Budget:
    max_turns: int = 24          # model generations
    max_tool_calls: int = 20     # valid tool calls
    max_checks: int = 8          # verifier runs requested by the agent
    max_seconds: float = 1800.0  # wall time for the whole episode
    check_cost: float = 0.0      # reward penalty per agent-requested check (training knob)


@dataclass
class EpisodeResult:
    termination: str   # submitted | turn_budget | tool_budget | time_budget | context_budget | policy_error
    reward: RewardBreakdown
    gate: GateResult
    final_checks: dict[str, CheckResult]
    counters: dict[str, int]
    seconds: float
    final_files: dict[str, str]


@dataclass
class AgentEnv:
    task: Task
    verifiers: dict[str, Verifier]
    workdir: Path
    budget: Budget = field(default_factory=Budget)

    def __post_init__(self) -> None:
        self.files: dict[str, str] = dict(self.task.files)
        self.counters = {"turns": 0, "tool_calls": 0, "invalid_calls": 0, "checks": 0, "edits": 0,
                         "rejected_edits": 0}
        self.events: list[dict] = []
        self.done = False
        self.result: EpisodeResult | None = None
        self._t0 = 0.0
        self._check_seq = 0

    # ------------------------------------------------------------------ prompts
    def system_prompt(self) -> str:
        return render_system_prompt(tool_specs(self.task.regions, self.task.checks), RULES)

    def reset(self) -> str:
        self._t0 = time.monotonic()
        listing = self._list_files()
        main = numbered(self.files[self.task.main_file], None, None)
        b = self.budget
        return (f"{self.task.instructions()}\n\nBudget: {b.max_tool_calls} tool calls, {b.max_checks} verifier "
                f"runs, {int(b.max_seconds)} s.\n\n{listing}\n\nCurrent `{self.task.main_file}`:\n{main}")

    # ------------------------------------------------------------------ stepping
    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def step(self, model_text: str) -> str:
        if self.done:
            raise RuntimeError("episode is over")
        self.counters["turns"] += 1
        parsed = parse_tool_call(model_text)
        event: dict = {"turn": self.counters["turns"], "t": round(self.elapsed(), 3)}
        if parsed.call is None:
            self.counters["invalid_calls"] += 1
            out = ToolOutcome(f"Invalid tool call: {parsed.error}. Reply with exactly one "
                              "<tool_call>{...}</tool_call> block.", ok=False)
            event.update(tool=None, error=parsed.error)
        else:
            self.counters["tool_calls"] += 1
            out = self._dispatch(parsed.call.name, parsed.call.arguments)
            event.update(tool=parsed.call.name, args=_short_args(parsed.call.arguments), ok=out.ok, **out.record)
            if parsed.extra_calls:
                out.text += f"\n(note: {parsed.extra_calls} extra tool call(s) in your message were ignored)"
        self.events.append(event)

        if out.done:
            self._finish("submitted")
            return tool_response("submit", "Submitted.")
        reason = self._budget_exhausted()
        if reason:
            self._finish(reason)
            return tool_response("budget", f"Budget exhausted ({reason}); your current files were submitted.")
        name = parsed.call.name if parsed.call else "error"
        return tool_response(name, out.text)

    def abort(self, reason: str) -> None:
        """End the episode from outside (e.g. the policy failed); files are still scored."""
        if not self.done:
            self._finish(reason)

    def _budget_exhausted(self) -> str:
        b, c = self.budget, self.counters
        if c["turns"] >= b.max_turns:
            return "turn_budget"
        if c["tool_calls"] >= b.max_tool_calls:
            return "tool_budget"
        if self.elapsed() >= b.max_seconds:
            return "time_budget"
        return ""

    # ------------------------------------------------------------------ tools
    def _dispatch(self, name: str, args: dict) -> ToolOutcome:
        try:
            if name == "list_files":
                return ToolOutcome(self._list_files())
            if name == "read_file":
                return self._read_file(str(args.get("path", "")), args.get("start_line"), args.get("end_line"))
            if name == "write_region":
                return self._write_region(str(args.get("region", "")), args.get("content"))
            if name == "check":
                return self._check(str(args.get("verifier", "")))
            if name == "submit":
                return ToolOutcome("", done=True)
        except (TypeError, ValueError) as e:
            return ToolOutcome(f"Bad arguments for {name}: {e}", ok=False)
        return ToolOutcome(f"Unknown tool '{name}'. Tools: list_files, read_file, write_region, check, submit.",
                           ok=False)

    def _list_files(self) -> str:
        rows = []
        for path in sorted(self.files):
            role = "EDITABLE (regions: " + ", ".join(self.task.regions) + ")" if path == self.task.main_file \
                else "frozen"
            rows.append(f"  {path:32s} {len(self.files[path].splitlines()):5d} lines  {role}")
        return "Files:\n" + "\n".join(rows)

    def _read_file(self, path: str, start, end) -> ToolOutcome:
        if path not in self.files:
            return ToolOutcome(f"No such file '{path}'. {self._list_files()}", ok=False)
        start = int(start) if start is not None else None
        end = int(end) if end is not None else None
        return ToolOutcome(numbered(self.files[path], start, end), record={"path": path})

    def _write_region(self, region: str, content) -> ToolOutcome:
        if not isinstance(content, str):
            return ToolOutcome("write_region needs 'content' as a string.", ok=False)
        notes: list[str] = []
        if region in self.task.regions:
            content, notes = self.task.normalize(region, content)
        try:
            new_files = self.task.apply_edit(self.files, region, content)
        except EditError as e:
            self.counters["rejected_edits"] += 1
            return ToolOutcome(f"Edit rejected: {e}", ok=False, record={"region": region, "rejected": True})
        unchanged = new_files == self.files
        self.files = new_files
        self.counters["edits"] += 1
        gate = self.task.gate(self.files)
        # `sorry` left in a region the agent has not finished yet is expected; report, don't block.
        msg = f"Region '{region}' updated ({len(content.splitlines())} lines)."
        if notes:
            msg += "\nNote: " + "; ".join(notes) + "."
        if unchanged:
            msg += "\nNote: this is identical to what the region already held; nothing changed."
        msg += "\nNext: call `check` to see what the verifier says about this version."
        if not gate.passed:
            listed = "\n".join(f"  - {v.rule}: {v.detail} [{v.location}]" for v in gate.violations[:8])
            msg += f"\nGate warnings (these would score 0 if submitted):\n{listed}"
        return ToolOutcome(msg, record={"region": region, "gate_rules": sorted({v.rule for v in gate.violations}),
                                        "normalized": notes})

    def _check(self, kind: str) -> ToolOutcome:
        if kind not in self.task.checks:
            return ToolOutcome(f"Unknown verifier '{kind}'. Available: {', '.join(self.task.checks)}", ok=False)
        if self.counters["checks"] >= self.budget.max_checks:
            return ToolOutcome(f"Verifier budget used up ({self.budget.max_checks} runs). Submit your work.",
                               ok=False)
        self.counters["checks"] += 1
        res = self._run_verifier(kind, tag="agent")
        text = res.feedback()
        gate = self.task.gate(self.files)
        if not gate.passed:
            # A passing verifier is worth nothing while the rules are broken; say so every time.
            rules = ", ".join(sorted({v.rule for v in gate.violations}))
            text += (f"\nWARNING: your files break the task rules ({rules}); a submission scores 0 "
                     "until you fix that, whatever the verifier says.")
        return ToolOutcome(text, record={"verifier": kind, "check_ok": res.ok, "score": res.score,
                                         "seconds": round(res.seconds, 2), "gate_ok": gate.passed})

    def _run_verifier(self, kind: str, tag: str) -> CheckResult:
        self._check_seq += 1
        d = self.workdir / f"{tag}-{self._check_seq:02d}-{kind}"
        return self.verifiers[kind].check(self.task, self.files, d)

    # ------------------------------------------------------------------ end of episode
    def _finish(self, termination: str) -> None:
        self.done = True
        gate = self.task.gate(self.files)
        final = {k: self._run_verifier(k, tag="final") for k in self.task.checks} if gate.passed else {}
        reward = compute_reward(self.task.family, gate, final, self.counters["checks"], self.budget.check_cost)
        self.result = EpisodeResult(termination, reward, gate, final, dict(self.counters),
                                    round(self.elapsed(), 3), dict(self.files))


def _short_args(args: dict) -> dict:
    out = {}
    for k, v in args.items():
        out[k] = v if not isinstance(v, str) or len(v) <= 200 else v[:200] + f"...(+{len(v) - 200} chars)"
    return out
