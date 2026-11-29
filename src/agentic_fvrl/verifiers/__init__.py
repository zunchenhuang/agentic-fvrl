"""Verifier backends: Lean 4, Frama-C WP (+cvc5), Frama-C Eva, and a fake for tests/CI."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agentic_fvrl.tasks.base import Task
from agentic_fvrl.verifiers.base import CheckResult, Diagnostic, Verifier
from agentic_fvrl.verifiers.framac import EvaVerifier, WPVerifier
from agentic_fvrl.verifiers.lean import LeanVerifier

__all__ = ["CheckResult", "Diagnostic", "EvaVerifier", "FakeVerifier", "LeanVerifier", "Verifier",
           "WPVerifier", "build_verifiers"]


class FakeVerifier(Verifier):
    """Deterministic stand-in for CI, unit tests and dry runs (no Lean, no Frama-C).

    Default rule: accept iff the main file contains `accept_token` and no `sorry`.
    """

    def __init__(self, kind: str, accept_token: str = "", rule: Callable[[Task, dict[str, str]], bool] | None = None):
        self.kind = kind
        self.accept_token = accept_token
        self.rule = rule
        self.calls = 0

    def check(self, task: Task, files: dict[str, str], workdir: Path) -> CheckResult:
        self.calls += 1
        text = files[task.main_file]
        ok = self.rule(task, files) if self.rule else (self.accept_token in text and "sorry" not in text)
        diags = [] if ok else [Diagnostic("error", f"fake {self.kind}: not accepted", task.main_file, 1)]
        return CheckResult(self.kind, ok, 1.0 if ok else 0.0, "accepted" if ok else "rejected", diags)


def build_verifiers(root: Path, kinds: tuple[str, ...], fake: bool = False, **opts) -> dict[str, Verifier]:
    if fake:
        token = {"lean": "", "wp": "loop invariant", "eva": ""}   # gates still apply in full
        return {k: FakeVerifier(k, token.get(k, "")) for k in kinds}
    out: dict[str, Verifier] = {}
    for k in kinds:
        if k == "lean":
            out[k] = LeanVerifier.from_project(root, timeout=opts.get("lean_timeout", 300.0))
        elif k == "wp":
            out[k] = WPVerifier.from_project(root, timeout=opts.get("framac_timeout", 600.0),
                                             goal_timeout=opts.get("wp_goal_timeout", 10))
        elif k == "eva":
            out[k] = EvaVerifier.from_project(root, timeout=opts.get("framac_timeout", 600.0))
        else:
            raise ValueError(f"unknown verifier {k!r}")
    return out
