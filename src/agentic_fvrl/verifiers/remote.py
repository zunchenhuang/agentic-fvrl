"""Verifiers behind HTTP, so code inside one container can use tools that live in others.

verl's rollout workers run inside rl.sif; Lean and Frama-C run on the host or in their
own containers, which cannot be nested. `serve` (agentic_fvrl.verifiers.server) runs the
real verifiers on the host; `RemoteVerifier` is a drop-in Verifier that calls it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from agentic_fvrl.tasks.base import Task
from agentic_fvrl.verifiers.base import CheckResult, Diagnostic, Verifier


class RemoteVerifier(Verifier):
    def __init__(self, kind: str, url: str, timeout: float = 1800.0, retries: int = 3):
        self.kind = kind
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    def check(self, task: Task, files: dict[str, str], workdir: Path) -> CheckResult:
        body = json.dumps({"family": task.family, "task_id": task.task_id, "kind": self.kind,
                           "files": files}).encode()
        last = ""
        for attempt in range(self.retries):
            req = urllib.request.Request(self.url + "/check", body, {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return CheckResult.from_dict(json.loads(r.read()))
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
                if e.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
        # The infrastructure failed, not the agent: report it as such (scores 0 for this check).
        return CheckResult(self.kind, False, 0.0, "verifier service unavailable",
                           [Diagnostic("error", f"verifier service: {last}")])


def remote_verifiers(kinds: tuple[str, ...], url: str) -> dict[str, Verifier]:
    return {k: RemoteVerifier(k, url) for k in kinds}
