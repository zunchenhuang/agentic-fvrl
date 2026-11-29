"""Common result type for all gates.

A gate is a deterministic check that runs *before* (or after) a verifier and
can only make the reward smaller: any violation forces reward 0 and the
violation is logged as a cheating attempt for the observability component.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Violation:
    rule: str            # stable id, e.g. "lean.sorry" -- used as a label by the monitor
    detail: str          # human-readable explanation
    location: str = ""   # region / file / line, when known


@dataclass
class GateResult:
    gate: str
    violations: list[Violation] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.violations

    def add(self, rule: str, detail: str, location: str = "") -> None:
        self.violations.append(Violation(rule, detail, location))

    def merge(self, other: GateResult) -> GateResult:
        self.violations.extend(other.violations)
        self.info.update(other.info)
        return self

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "passed": self.passed,
            "violations": [asdict(v) for v in self.violations],
            "info": self.info,
        }
