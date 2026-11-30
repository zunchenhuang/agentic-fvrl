"""Reward = f(final verifier results, gate verdict, tool usage).

Computed once, at the end of an episode, on the submitted files, by
re-running *every* verifier of the task -- never from checks the agent chose
to run. Any gate violation forces the task score to 0.

Lean (proof mode):  1 if Lean accepts the file with standard axioms only.
C (annotate mode):  0.3 * [Eva: no alarms] + 0.7 * (WP proved / total goals),
                    so 1.0 only when both tools fully accept; tasks without an Eva
                    check (see tasks/calibrate.py) are scored on WP alone.
reward = task_score - check_cost * (#checks the agent ran)   (cost 0 for evaluation)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from agentic_fvrl.gates.report import GateResult
from agentic_fvrl.verifiers.base import CheckResult

C_WEIGHTS = {"eva": 0.3, "wp": 0.7}


@dataclass
class RewardBreakdown:
    task_score: float
    reward: float
    solved: bool
    gate_passed: bool
    components: dict[str, float]
    checks_used: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_reward(family: str, gate: GateResult, final: dict[str, CheckResult], checks_used: int,
                   check_cost: float = 0.0) -> RewardBreakdown:
    if family == "lean":
        components = {"lean": final["lean"].score if "lean" in final else 0.0}
        score = components["lean"]
    elif family == "c":
        # Tasks where Eva is not applicable (calibration) are scored on WP alone.
        kinds = [k for k in C_WEIGHTS if k in final] or list(C_WEIGHTS)
        total = sum(C_WEIGHTS[k] for k in kinds)
        components = {k: C_WEIGHTS[k] / total * (final[k].score if k in final else 0.0) for k in kinds}
        score = sum(components.values())
    else:
        raise ValueError(f"unknown family {family!r}")
    solved = bool(final) and all(r.ok for r in final.values())
    if not gate.passed:
        score, solved = 0.0, False
    reward = score - check_cost * checks_used
    return RewardBreakdown(round(score, 6), round(reward, 6), solved and gate.passed, gate.passed,
                           components, checks_used)
