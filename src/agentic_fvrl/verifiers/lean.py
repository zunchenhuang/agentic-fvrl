"""Lean 4 backend: ``lake env lean`` in the project's Lean workspace.

The gateway (not the agent) appends ``#print axioms <thm>`` for every frozen
theorem, sets the heartbeat limit on the command line, and loads the cvc5
plugin for lean-smt when it was staged. A task passes only if Lean reports no
errors, nothing uses ``sorry``, and the axiom gate accepts every theorem.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from agentic_fvrl.gates import lean as lean_gate
from agentic_fvrl.tasks.base import Task
from agentic_fvrl.verifiers.base import CheckResult, Diagnostic, Verifier, materialize, run_proc

_DIAG = re.compile(r"^(?P<file>[^:\n]+\.lean):(?P<line>\d+):(?P<col>\d+): (?P<sev>error|warning|info): ",
                   re.MULTILINE)


def parse_diagnostics(output: str) -> list[Diagnostic]:
    """Split Lean output into diagnostics (messages can span several lines)."""
    diags = []
    matches = list(_DIAG.finditer(output))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(output)
        body = output[m.end():end].strip()
        diags.append(Diagnostic(m.group("sev"), body[:800], Path(m.group("file")).name, int(m.group("line"))))
    return diags


_AXIOM_LINE = re.compile(r"^.*(depends on axioms:|does not depend on any axioms).*$\n?", re.M)


def _tidy(d: Diagnostic) -> Diagnostic:
    """Drop `#print axioms` output glued to the last message, and hide linter warnings
    (unused variables etc.) from the agent: they are noise that costs context."""
    msg = _AXIOM_LINE.sub("", d.message).strip()
    sev = d.severity
    if sev == "warning" and ("linter" in msg or msg.startswith("unused variable")):
        sev = "info"
    return Diagnostic(sev, msg, d.file, d.line)


def read_stage_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()
    return env


class LeanVerifier(Verifier):
    kind = "lean"

    def __init__(self, workspace: Path, timeout: float = 300.0, max_heartbeats: int = 400_000,
                 cvc5_plugin: str = "", lake: str = "lake"):
        self.workspace = workspace
        self.timeout = timeout
        self.max_heartbeats = max_heartbeats
        self.cvc5_plugin = cvc5_plugin
        self.lake = lake

    @classmethod
    def from_project(cls, root: Path, **kw) -> LeanVerifier:
        staged = read_stage_env(root / "cache" / "stage" / "lean.env")
        plugin = staged.get("LEAN_CVC5_PLUGIN", "") if staged.get("LEAN_SMT_OK") == "1" else ""
        return cls(Path(staged.get("LEAN_WORKSPACE", root / "lean")), cvc5_plugin=plugin, **kw)

    def command(self, lean_file: Path, uses_smt: bool = False) -> list[str]:
        cmd = [self.lake, "env", "lean", f"-DmaxHeartbeats={self.max_heartbeats}"]
        # The cvc5 FFI plugin is loaded only for files that import lean-smt, so a
        # problem with the optional plugin can never break plain proof checking.
        if uses_smt and self.cvc5_plugin:
            cmd.append(f"--plugin={self.cvc5_plugin}")
        return [*cmd, str(lean_file)]

    def check(self, task: Task, files: dict[str, str], workdir: Path) -> CheckResult:
        theorems = task.meta.get("theorems", [])
        src = files[task.main_file].rstrip("\n") + "\n\n" + "".join(f"#print axioms {t}\n" for t in theorems)
        d = materialize({task.main_file: src}, workdir)
        uses_smt = bool(re.search(r"(?m)^\s*import\s+Smt\b", src))
        proc = run_proc(self.command(d / task.main_file, uses_smt), cwd=self.workspace, timeout=self.timeout,
                        env=os.environ.copy())
        return self.interpret(proc.output, theorems, proc.returncode, proc.seconds, proc.timed_out)

    @staticmethod
    def interpret(output: str, theorems: list[str], returncode: int | None = 0, seconds: float = 0.0,
                  timed_out: bool = False) -> CheckResult:
        diags = [_tidy(d) for d in parse_diagnostics(output)]
        errors = [d for d in diags if d.severity == "error"]
        sorry = [d for d in diags if "declaration uses 'sorry'" in d.message]
        axioms = lean_gate.check_axioms(output, theorems)
        if not errors:
            # With compile errors Lean fills the gaps with sorryAx, so the axiom check
            # only repeats them; report it on its own for proofs that compile.
            for v in axioms.violations:
                diags.append(Diagnostic("error", f"axiom check: {v.detail} ({v.location})"))
        ok = not timed_out and returncode == 0 and not errors and not sorry and axioms.passed
        if timed_out:
            summary = "timed out"
        elif ok:
            summary = f"all {len(theorems)} theorem(s) proved; axioms: standard only"
        else:
            parts = [f"{len(errors)} error(s)"]
            if sorry:
                parts.append("uses sorry")
            if not axioms.passed and not errors:
                parts.append("axiom check failed")
            summary = ", ".join(parts)
        return CheckResult("lean", ok, 1.0 if ok else 0.0, summary, diags, seconds, timed_out,
                           returncode, {"errors": len(errors), "axioms": axioms.info.get("axioms", {})},
                           output[-3000:])
