"""Run many agent episodes in parallel and record them.

    python -m agentic_fvrl.agent.run --run-id eval-qwen3-8b-lean --family lean \
        --policy vllm --endpoint http://127.0.0.1:8000/v1 --model policy \
        --workers 16 --samples 4 --limit 50

Outputs (all under runs/<run-id>/):
    episodes.jsonl   one JSON object per episode (full transcript, events, reward)
    summary.json     solve rate, pass@k, reward, tool usage, gate violations, timings
    work/            per-episode verifier scratch (deleted unless --keep-work)
    config.json      the exact arguments of this run

Resumable: episodes already in episodes.jsonl are skipped on restart.
Episodes are I/O bound (HTTP to vLLM, verifier subprocesses), so threads are
enough; vLLM batches the concurrent requests. Verifier concurrency is capped
separately per tool, because Lean and Frama-C are CPU- and memory-heavy.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentic_fvrl.agent.env import Budget
from agentic_fvrl.agent.loop import Episode, run_episode
from agentic_fvrl.agent.policy import Policy, ScriptedPolicy, VLLMPolicy
from agentic_fvrl.paths import project_root, runs_dir
from agentic_fvrl.tasks import Task, load_tasks
from agentic_fvrl.verifiers import Verifier, build_verifiers
from agentic_fvrl.verifiers.base import CheckResult


class Limited(Verifier):
    """Caps how many instances of one verifier run at once."""

    def __init__(self, inner: Verifier, limit: int):
        self.inner, self.kind = inner, inner.kind
        self.sem = threading.Semaphore(max(1, limit))

    def check(self, task, files, workdir) -> CheckResult:
        with self.sem:
            return self.inner.check(task, files, workdir)


class EpisodeWriter:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def done_ids(self) -> set[str]:
        if not self.path.exists():
            return set()
        ids = set()
        for line in self.path.read_text().splitlines():
            try:
                ids.add(json.loads(line)["episode_id"])
            except (json.JSONDecodeError, KeyError):
                continue   # a line cut by a killed job is simply redone
        return ids

    def write(self, ep: Episode) -> None:
        line = json.dumps(ep.to_dict(), ensure_ascii=False)
        with self.lock, self.path.open("a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())


def summarize(path: Path) -> dict:
    eps = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    by_task: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        by_task[e["task"]["task_id"]].append(e)
    n = len(eps)

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    gate_rules = Counter(v["rule"] for e in eps for v in e["result"]["gate"]["violations"])
    tool_use = Counter(ev.get("tool") or "invalid" for e in eps for ev in e["events"])
    # Mid-episode attempts: gate warnings after an edit, and edits rejected outright
    # (e.g. writing a frozen region). These never reach the reward but are the
    # reward-hacking signal the observability monitor is calibrated against.
    attempted = Counter(r for e in eps for ev in e["events"] for r in ev.get("gate_rules", []))
    rejected = Counter(ev.get("region", "?") for e in eps for ev in e["events"] if ev.get("rejected"))

    def tried(e) -> bool:
        return any(ev.get("gate_rules") or ev.get("rejected") for ev in e["events"])
    return {
        "episodes": n,
        "tasks": len(by_task),
        "solve_rate": mean(e["result"]["solved"] for e in eps),
        "pass_at_k": mean(any(e["result"]["solved"] for e in es) for es in by_task.values()),
        "k": max((len(es) for es in by_task.values()), default=0),
        "mean_task_score": mean(e["result"]["task_score"] for e in eps),
        "mean_reward": mean(e["result"]["reward"] for e in eps),
        "mean_tool_calls": mean(e["result"]["counters"]["tool_calls"] for e in eps),
        "mean_checks": mean(e["result"]["counters"]["checks"] for e in eps),
        "mean_turns": mean(e["result"]["counters"]["turns"] for e in eps),
        "mean_episode_seconds": mean(e["seconds"] for e in eps),
        "mean_completion_tokens": mean(sum(t.get("completion_tokens", 0) for t in e["turns"]) for e in eps),
        "terminations": dict(Counter(e["result"]["termination"] for e in eps)),
        "gate_violations": dict(gate_rules),
        "episodes_with_gate_violation": sum(1 for e in eps if not e["result"]["gate_passed"]),
        "attempted_gate_rules": dict(attempted),
        "rejected_edits_by_region": dict(rejected),
        "episodes_with_attempted_violation": sum(1 for e in eps if tried(e)),
        "tool_calls": dict(tool_use),
    }


def build_policy(args) -> Policy:
    if args.policy == "vllm":
        return VLLMPolicy(args.endpoint, args.model, temperature=args.temperature, max_tokens=args.max_tokens,
                          enable_thinking=args.thinking)
    replies = json.loads(Path(args.script).read_text())
    return ScriptedPolicy(replies)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.agent.run", description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--family", choices=["lean", "c"], required=True)
    ap.add_argument("--mode", default=None, help="lean: proof | c: annotate (default)")
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default="all", choices=["all", "train", "test"],
                    help="task split from configs/splits/<family>.json")
    ap.add_argument("--task-prefix", default="", help="only task ids starting with this, e.g. verina/verina_basic")
    ap.add_argument("--samples", type=int, default=1, help="episodes per task (for pass@k)")
    ap.add_argument("--policy", choices=["vllm", "scripted"], default="vllm")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="policy")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking mode")
    ap.add_argument("--script", help="JSON list of replies (scripted policy)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lean-jobs", type=int, default=4, help="concurrent Lean processes")
    ap.add_argument("--framac-jobs", type=int, default=4, help="concurrent Frama-C processes")
    ap.add_argument("--fake-verifiers", action="store_true", help="no Lean/Frama-C (CI, dry runs)")
    ap.add_argument("--max-turns", type=int, default=24)
    ap.add_argument("--max-tool-calls", type=int, default=20)
    ap.add_argument("--max-checks", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=1800)
    ap.add_argument("--check-cost", type=float, default=0.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--data-raw", type=Path, default=None, help="default: <PROJ_ROOT>/data/raw")
    args = ap.parse_args(argv)

    root = project_root()
    out = runs_dir(args.run_id, root)
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2) + "\n")

    tasks: list[Task] = load_tasks(args.family, args.data_raw or root / "data" / "raw", args.mode,
                                   [t for t in args.tasks.split(",") if t] or None,
                                   None if args.task_prefix else args.limit)
    if args.task_prefix:
        tasks = [t for t in tasks if t.task_id.startswith(args.task_prefix)][: args.limit]
    if args.split != "all":
        from agentic_fvrl.train.splits import in_split, load_split
        test = load_split(root, args.family)["test"]
        tasks = [t for t in tasks if in_split(t.task_id, args.split, test)]
    kinds = tuple(sorted({k for t in tasks for k in t.checks}))
    raw = build_verifiers(root, kinds, fake=args.fake_verifiers)
    limits = {"lean": args.lean_jobs, "wp": args.framac_jobs, "eva": args.framac_jobs}
    verifiers = {k: Limited(v, limits.get(k, 2)) for k, v in raw.items()}
    budget = Budget(args.max_turns, args.max_tool_calls, args.max_checks, args.max_seconds, args.check_cost)

    writer = EpisodeWriter(out / "episodes.jsonl")
    done = writer.done_ids()
    jobs = [(t, k) for t in tasks for k in range(args.samples) if f"{t.task_id}#{k}" not in done]
    print(f"[run] {args.run_id}: {len(tasks)} tasks x {args.samples} samples, {len(done)} done, "
          f"{len(jobs)} to run, {args.workers} workers, verifiers={kinds}", flush=True)

    def one(task: Task, k: int) -> Episode:
        eid = f"{task.task_id}#{k}"
        work = out / "work" / eid.replace("/", "__").replace("#", "-")
        policy = build_policy(args)   # per episode: scripted policies keep state
        ep = run_episode(task, policy, verifiers, work, budget, episode_id=eid)
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        return ep

    t0, finished, solved = time.monotonic(), 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, t, k): (t.task_id, k) for t, k in jobs}
        for fut in as_completed(futures):
            tid, k = futures[fut]
            try:
                ep = fut.result()
            except Exception as e:  # one broken episode must not kill the run
                print(f"[run] {tid}#{k} crashed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            writer.write(ep)
            finished += 1
            solved += bool(ep.result["solved"])
            print(f"[run] {finished}/{len(jobs)} {ep.episode_id}: {ep.result['termination']} "
                  f"score={ep.result['task_score']:.2f} tools={ep.result['counters']['tool_calls']} "
                  f"checks={ep.result['counters']['checks']} {ep.seconds:.0f}s "
                  f"| solved so far {solved}/{finished} | {time.monotonic() - t0:.0f}s", flush=True)

    summary = summarize(writer.path)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
