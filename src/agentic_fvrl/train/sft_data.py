"""Build a supervised fine-tuning set from verified agent episodes (rejection sampling).

    python -m agentic_fvrl.train.sft_data --runs runs/teacher-c-30b [runs/...] --family c \
        --out data/sft/c-v1 [--per-task 4]

An episode is kept only if it was solved (every verifier passed on the submitted files),
the gate passed, and it ended with `submit`. Test-split tasks are always excluded.
Each kept episode becomes one chat transcript in exactly the format the agent sees at
inference time (system prompt, task, assistant tool calls, <tool_response> messages), so
the student learns the protocol, the feedback loop and the fixes, not only final answers.

Outputs: <out>/train.jsonl, <out>/val.jsonl (a few held-back episodes from train tasks,
for the SFT loss curve) and <out>/manifest.json (what was kept and why the rest was not).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.train.splits import load_split


def reject_reason(ep: dict, test: set[str]) -> str | None:
    r = ep["result"]
    if ep["task"]["task_id"] in test:
        return "test_task"
    if not r.get("solved"):
        return "not_solved"
    if not r.get("gate_passed", False):
        return "gate_failed"
    if r.get("termination") != "submitted":
        return f"ended_{r.get('termination')}"
    if any("error" in t for t in ep.get("turns", [])):
        return "policy_error"
    return None


def to_example(ep: dict, run: str) -> dict:
    msgs = [{"role": m["role"], "content": m["content"]} for m in ep["messages"]]
    while msgs and msgs[-1]["role"] != "assistant":        # nothing to learn after the last reply
        msgs.pop()
    return {"messages": msgs, "task_id": ep["task"]["task_id"], "run": run,
            "sample": ep.get("sample", 0), "turns": sum(m["role"] == "assistant" for m in msgs),
            "final_hash": hashlib.sha256(ep["result"]["final_main_file"].encode()).hexdigest()[:16]}


def build(runs: list[Path], family: str, root: Path, per_task: int, val_frac: float, seed: int):
    test = load_split(root, family)["test"]
    kept: dict[str, list[dict]] = defaultdict(list)
    rejected: Counter = Counter()
    seen_final: set[tuple[str, str]] = set()
    for run in runs:
        for line in (run / "episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep["task"].get("family", family) != family:
                continue
            why = reject_reason(ep, test)
            if why:
                rejected[why] += 1
                continue
            ex = to_example(ep, run.name)
            key = (ex["task_id"], ex["final_hash"])
            if key in seen_final:            # same final file reached twice: keep one transcript
                rejected["duplicate_solution"] += 1
                continue
            seen_final.add(key)
            kept[ex["task_id"]].append(ex)

    rng = random.Random(seed)
    train, val = [], []
    used: dict[str, int] = {}
    for tid in sorted(kept):
        exs = sorted(kept[tid], key=lambda e: e["turns"])   # prefer shorter, cleaner solutions
        if len(exs) > per_task:
            rejected["over_per_task_cap"] += len(exs) - per_task
            exs = exs[:per_task]
        used[tid] = len(exs)
        # Validation: one transcript from each task that has >= 3, so the val loss tracks
        # overfitting on familiar tasks without taking a task's only example(s).
        if val_frac > 0 and len(exs) >= 3:
            val.append(exs.pop(rng.randrange(len(exs))))
        train.extend(exs)
    rng.shuffle(train)
    manifest = {
        "family": family, "runs": [r.name for r in runs], "per_task": per_task,
        "train_examples": len(train), "val_examples": len(val),
        "tasks": dict(sorted(used.items())),
        "solutions_found": {t: len(v) for t, v in sorted(kept.items())},
        "test_tasks_excluded": sorted(test), "rejected": dict(rejected),
    }
    return train, val, manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.train.sft_data")
    ap.add_argument("--runs", nargs="+", required=True, help="run directories (runs/<id>)")
    ap.add_argument("--family", default="c")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=4, help="max transcripts per task (balance)")
    ap.add_argument("--val-frac", type=float, default=0.1, help="0 disables the validation split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    root = project_root()
    runs = [(r if r.is_absolute() else root / r) for r in map(Path, args.runs)]
    for r in runs:
        if not (r / "episodes.jsonl").exists():
            print(f"missing {r}/episodes.jsonl", file=sys.stderr)
            return 1
    out = ensure_inside(root / args.out if not Path(args.out).is_absolute() else Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    train, val, manifest = build(runs, args.family, root, args.per_task, args.val_frac, args.seed)
    for name, rows in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train_examples", "val_examples", "rejected")}, indent=2))
    print(f"tasks with data: {len(manifest['tasks'])}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
