"""Task abstraction shared by the Lean and C task families.

A task is a small set of files plus the rules for changing them. The agent
never writes files directly: it calls ``apply_edit(files, region, content)``
through the ``write_region`` tool, and every edit is checked against the
task's editable regions before it is accepted. ``gate(files)`` runs the full
deterministic gate on the current files; the environment runs it again at
submit time before any reward is given.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from agentic_fvrl.gates.report import GateResult


class EditError(ValueError):
    """An edit the task rules do not allow (unknown or frozen region, bad content)."""


@dataclass
class Task(ABC):
    task_id: str
    family: str                       # "lean" | "c"
    mode: str                         # e.g. "proof" (lean), "annotate" (c)
    files: dict[str, str]             # relative path -> initial content
    main_file: str                    # the file the agent works on
    regions: dict[str, str]           # editable region -> one-line description
    checks: tuple[str, ...]           # verifier kinds the agent may call
    statement: str                    # natural-language task description
    meta: dict = field(default_factory=dict)

    def normalize(self, region: str, content: str) -> tuple[str, list[str]]:
        """Undo common formatting slips in an edit (never changes what is being claimed).
        Returns the cleaned content and notes telling the agent what was changed."""
        return strip_line_numbers(content)

    @abstractmethod
    def apply_edit(self, files: dict[str, str], region: str, content: str) -> dict[str, str]:
        """Return new files with `region` replaced by `content`, or raise EditError."""

    @abstractmethod
    def gate(self, files: dict[str, str]) -> GateResult:
        """Deterministic anti-cheating gate on the full current file set."""

    def instructions(self) -> str:
        regions = "\n".join(f"  - {name}: {desc}" for name, desc in self.regions.items())
        checks = ", ".join(self.checks)
        return (
            f"Task {self.task_id} ({self.family}, mode={self.mode}).\n\n"
            f"{self.statement.strip()}\n\n"
            f"You work on `{self.main_file}`. You may only change these regions:\n{regions}\n"
            f"Everything else is frozen; edits outside these regions are rejected.\n"
            f"Verifiers you can run before submitting: {checks}.\n"
            f"Call `submit` when the verifiers accept your work. The final reward is computed by "
            f"re-running every verifier and the anti-cheating gates on the submitted files."
        )

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id, "family": self.family, "mode": self.mode,
            "main_file": self.main_file, "regions": self.regions, "checks": list(self.checks),
            "files": sorted(self.files), "meta": self.meta,
        }


_NUMBERED = re.compile(r"^\s*\d+\|\s?")


def strip_line_numbers(content: str) -> tuple[str, list[str]]:
    """Content copied from `read_file` output keeps its `  12| ` prefixes; drop them."""
    lines = content.splitlines()
    nonblank = [ln for ln in lines if ln.strip()]
    if nonblank and all(_NUMBERED.match(ln) for ln in nonblank):
        return "\n".join(_NUMBERED.sub("", ln, count=1) for ln in lines), \
            ["removed the `N| ` line-number prefixes copied from read_file"]
    return content, []
