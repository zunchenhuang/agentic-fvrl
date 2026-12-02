"""HTTP verification service: real Lean / WP / Eva runs for callers in other containers.

    python -m agentic_fvrl.verifiers.server --families c --port 8200 [--fake]

POST /check  {"family", "task_id", "kind", "files": {name: text}}  -> CheckResult as JSON
GET  /health -> {"ok": true, "tasks": n}

The task (and so its frozen files, harness and hidden helpers) is looked up by id on the
server; the caller only sends the files the agent may have changed. Concurrency per
verifier kind is capped like in the episode runner.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agentic_fvrl.agent.run import Limited
from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.verifiers import build_verifiers


class Service:
    def __init__(self, families: list[str], data_raw: Path | None = None, fake: bool = False,
                 limits: dict[str, int] | None = None):
        self.root = project_root()
        self.tasks = {}
        for fam in families:
            for t in load_tasks(fam, data_raw or self.root / "data" / "raw"):
                self.tasks[t.task_id] = t
        kinds = tuple(sorted({k for t in self.tasks.values() for k in t.checks}))
        limits = limits or {}
        self.verifiers = {k: Limited(v, limits.get(k, 8))
                          for k, v in build_verifiers(self.root, kinds, fake=fake).items()}
        self.work = ensure_inside(self.root / "runs" / "verify-server" / "work")
        self.work.mkdir(parents=True, exist_ok=True)

    def check(self, req: dict) -> dict:
        task = self.tasks.get(req["task_id"])
        if task is None:
            raise KeyError(f"unknown task {req['task_id']}")
        kind = req["kind"]
        if kind not in self.verifiers or kind not in task.checks:
            raise KeyError(f"verifier {kind!r} not available for {task.task_id}")
        # Only names the task already has may be sent: the agent cannot add files.
        files = {**task.files, **{k: v for k, v in req["files"].items() if k in task.files}}
        wd = self.work / uuid.uuid4().hex
        try:
            return self.verifiers[kind].check(task, files, wd).to_dict()
        finally:
            shutil.rmtree(wd, ignore_errors=True)


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "tasks": len(svc.tasks)})

        def do_POST(self):
            if self.path != "/check":
                self._send(404, {"error": f"unknown path {self.path}"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._send(200, svc.check(req))
            except KeyError as e:
                self._send(400, {"error": str(e)})
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.verifiers.server")
    ap.add_argument("--families", default="c")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--lean-jobs", type=int, default=4)
    ap.add_argument("--framac-jobs", type=int, default=12)
    ap.add_argument("--data-raw", type=Path, default=None)
    args = ap.parse_args(argv)
    svc = Service(args.families.split(","), args.data_raw, args.fake,
                  {"lean": args.lean_jobs, "wp": args.framac_jobs, "eva": args.framac_jobs})
    server = ThreadingHTTPServer((args.host, args.port), make_handler(svc))
    server.daemon_threads = True
    print(f"[verify-server] {len(svc.tasks)} tasks, verifiers {sorted(svc.verifiers)} on "
          f"{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
