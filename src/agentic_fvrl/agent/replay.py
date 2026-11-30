"""Re-run the real verifiers on an episode's submitted files and print Frama-C/Lean's raw output.

    python -m agentic_fvrl.agent.replay runs/<run-id> [--task acsl/MinMax/min_element] [--sample 0]
                                        [--verifier wp] [--lines 60]

Picks the first unsolved episode unless --task is given. Needs the verifier toolchain,
so run it in a compute job (cbuild/interactive), not on the login node:
    make cpu-replay RUN=runs/<run-id> TASK=acsl/MinMax/min_element
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_fvrl.paths import project_root
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.verifiers import build_verifiers


def pick(eps: list[dict], task_id: str | None, sample: int | None) -> dict | None:
    for e in eps:
        tid, s = e["task"]["task_id"], e.get("sample", 0)
        if task_id and tid != task_id:
            continue
        if sample is not None and s != sample:
            continue
        if task_id or not e["result"].get("solved"):
            return e
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.agent.replay")
    ap.add_argument("run", type=Path)
    ap.add_argument("--task", default=None)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--verifier", default=None, help="default: every verifier of the task")
    ap.add_argument("--lines", type=int, default=60, help="raw output lines to print")
    ap.add_argument("--data-raw", type=Path, default=None)
    args = ap.parse_args(argv)

    root = project_root()
    run = args.run if args.run.is_absolute() else root / args.run
    eps = [json.loads(x) for x in (run / "episodes.jsonl").read_text().splitlines() if x.strip()]
    ep = pick(eps, args.task, args.sample)
    if ep is None:
        print("no matching episode", file=sys.stderr)
        return 1
    tid = ep["task"]["task_id"]
    family = ep["task"]["family"]
    task = load_tasks(family, args.data_raw or root / "data" / "raw", ids=[tid])[0]   # C: calibrated checks
    files = {**task.files, task.main_file: ep["result"]["final_main_file"]}

    print(f"episode: {tid} sample {ep.get('sample', 0)}  termination={ep['result'].get('termination')}")
    print("=" * 100)
    print(f"submitted {task.main_file}:")
    for i, line in enumerate(files[task.main_file].splitlines(), 1):
        print(f"{i:4d}  {line}")
    gate = task.gate(files)
    print("=" * 100)
    print("gate:", "passed" if gate.passed else "; ".join(f"{v.rule}: {v.detail}" for v in gate.violations))

    verifiers = build_verifiers(root, (args.verifier,) if args.verifier else tuple(task.checks))
    work = root / "runs" / "replay" / tid.replace("/", "_")
    for kind, v in verifiers.items():
        res = v.check(task, files, work / kind)
        print("=" * 100)
        print(f"[{kind}] ok={res.ok} summary={res.summary} returncode={res.returncode} {res.seconds:.1f}s")
        print("--- feedback the agent saw:")
        print(res.feedback())
        print(f"--- raw output (last {args.lines} lines of the kept tail):")
        print("\n".join(res.raw_tail.splitlines()[-args.lines:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
