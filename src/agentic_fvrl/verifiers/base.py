"""Verifier interface: run one formal tool on a task's current files.

Each backend writes the files into a fresh directory under the episode's
work dir (inside PROJ_ROOT), runs the tool as a subprocess with a hard
timeout, and parses the output into a ``CheckResult``. The agent sees
``CheckResult.feedback()``: a compact, bounded summary of what failed and
where, which is the signal it learns to act on.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agentic_fvrl.paths import ensure_inside
from agentic_fvrl.tasks.base import Task

MAX_FEEDBACK_CHARS = 4000
# Diagnostics kept in logs but not shown to the agent: informational messages, and
# Eva's opinions on logical properties (WP decides those).
HIDDEN_SEVERITIES = frozenset({"info", "property"})


@dataclass
class Diagnostic:
    severity: str          # "error" | "warning" | "alarm" | "unproved" | "property" | "info"
    message: str
    file: str = ""
    line: int = 0

    def short(self) -> str:
        where = f"{self.file}:{self.line}: " if self.file else ""
        return f"{where}{self.severity}: {self.message}"


@dataclass
class CheckResult:
    kind: str                       # "lean" | "wp" | "eva"
    ok: bool                        # the tool fully accepts the files
    score: float                    # in [0, 1]; partial credit (e.g. WP proved/total)
    summary: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    seconds: float = 0.0
    timed_out: bool = False
    returncode: int | None = None
    stats: dict = field(default_factory=dict)
    raw_tail: str = ""              # end of the raw output, for logs (not shown to the agent)

    def feedback(self, max_items: int = 12) -> str:
        head = f"[{self.kind}] {'OK' if self.ok else 'FAILED'}: {self.summary}"
        shown = [d for d in self.diagnostics if d.severity not in HIDDEN_SEVERITIES]
        shown.sort(key=lambda d: d.severity != "error")   # errors first, otherwise in order
        items = [d.short() for d in shown][:max_items]
        more = len(shown) - len(items)
        text = "\n".join([head, *items] + ([f"... {more} more"] if more > 0 else []))
        return text[:MAX_FEEDBACK_CHARS]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["diagnostics"] = d["diagnostics"][:50]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> CheckResult:
        d = dict(d)
        d["diagnostics"] = [Diagnostic(**x) for x in d.get("diagnostics", [])]
        return cls(**d)


@dataclass
class ProcResult:
    returncode: int | None
    output: str
    seconds: float
    timed_out: bool


def run_proc(cmd: list[str], cwd: Path, timeout: float, env: dict[str, str] | None = None) -> ProcResult:
    """Run a command in its own process group; kill the whole group on timeout."""
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", env=env, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
        return ProcResult(proc.returncode, out, time.monotonic() - t0, False)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return ProcResult(None, out or "", time.monotonic() - t0, True)


def materialize(files: dict[str, str], dest: Path) -> Path:
    """Write files into a fresh directory inside PROJ_ROOT."""
    dest = ensure_inside(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for rel, content in files.items():
        target = ensure_inside(dest / rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return dest


class Verifier(ABC):
    kind: str = ""

    @abstractmethod
    def check(self, task: Task, files: dict[str, str], workdir: Path) -> CheckResult:
        """Run the tool on `files` (the task's current state) inside `workdir`."""
