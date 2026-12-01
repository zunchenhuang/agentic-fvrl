"""Read a run's episodes.jsonl and explain where episodes go wrong.

    python -m agentic_fvrl.agent.inspect runs/<run-id> [--episodes 3] [--chars 600]

Prints: terminations, policy-error messages, how check results are distributed,
the most common first lines of verifier feedback, and the last few turns of a
few failed episodes (model reply -> tool response), shortened.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HEADER = re.compile(r"^\[\w+\]$")


def load(run: Path) -> list[dict]:
    f = run / "episodes.jsonl" if run.is_dir() else run
    eps = []
    for line in f.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):   # a line being written right now
            eps.append(json.loads(line))
    return eps


def short(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else s[: n // 2] + f"\n   [... {len(s) - n} chars ...]\n" + s[-n // 2:]


def first_line(s: str) -> str:
    for line in s.splitlines():
        line = line.strip()
        # skip the <tool_response> wrapper and its "[check]" tool-name header
        if line and not line.startswith(("<tool_response", "</tool_response")) and not HEADER.match(line):
            return line[:120]
    return ""


def report(eps: list[dict], n_show: int, chars: int) -> str:
    out = [f"episodes: {len(eps)}  solved: {sum(e['result'].get('solved', False) for e in eps)}"]
    out.append("terminations: " + json.dumps(Counter(e["result"].get("termination") for e in eps)))
    by_task: dict[str, list[dict]] = {}
    for e in eps:
        by_task.setdefault(e["task"]["task_id"], []).append(e)
    solved_tasks = sorted(t for t, es in by_task.items() if any(x["result"].get("solved") for x in es))
    scores = [e["result"].get("task_score", 0.0) or 0.0 for e in eps]
    out.append(f"tasks solved at least once: {len(solved_tasks)}/{len(by_task)}  "
               f"mean task score: {sum(scores) / len(scores):.3f}")
    if solved_tasks:
        out.append("  " + ", ".join(t.split("/")[-1] for t in solved_tasks))
    family = eps[0]["task"].get("family", "")
    split_file = Path.cwd() / "configs" / "splits" / f"{family}.json"
    if split_file.exists():
        test = {t for g in json.loads(split_file.read_text()).get("test_groups", {}).values() for t in g}
        for name, keep in (("train", lambda t: t not in test), ("test", lambda t: t in test)):
            es = [e for e in eps if keep(e["task"]["task_id"])]
            if es:
                ts = {e["task"]["task_id"] for e in es}
                st = {e["task"]["task_id"] for e in es if e["result"].get("solved")}
                sc = sum(e["result"].get("task_score", 0.0) or 0.0 for e in es) / len(es)
                out.append(f"  {name} split: episodes solved {sum(e['result'].get('solved', False) for e in es)}"
                           f"/{len(es)}, tasks solved {len(st)}/{len(ts)}, mean score {sc:.3f}")

    errs = Counter(t["error"][:200] for e in eps for t in e["turns"] if "error" in t)
    if errs:
        out.append("\npolicy errors:")
        out += [f"  {c:4d} x {m}" for m, c in errs.most_common(5)]

    finish = Counter(t.get("finish_reason") for e in eps for t in e["turns"] if "error" not in t)
    out.append("generation finish reasons: " + json.dumps(finish))
    toks = [t.get("prompt_tokens", 0) for e in eps for t in e["turns"] if "error" not in t]
    if toks:
        out.append(f"prompt tokens: max {max(toks)}  mean {sum(toks) // len(toks)}")

    checks = [ev for e in eps for ev in e["events"] if ev.get("tool") == "check" and "check_ok" in ev]
    out.append(f"\nchecks: {len(checks)}  ok: {sum(ev['check_ok'] for ev in checks)}  "
               f"mean seconds: {sum(ev.get('seconds', 0) for ev in checks) / max(len(checks), 1):.1f}")
    # The tool response to a check is the user message right after the assistant turn that called it.
    feedback = Counter()
    for e in eps:
        msgs = e["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and '"check"' in m["content"] and i + 1 < len(msgs):
                feedback[first_line(msgs[i + 1]["content"])] += 1
    out.append("most common first line of check feedback:")
    out += [f"  {c:4d} x {m}" for m, c in feedback.most_common(8)]

    tools = Counter(ev.get("tool") or "invalid" for e in eps for ev in e["events"])
    out.append("tool calls: " + json.dumps(tools))

    failed = [e for e in eps if not e["result"].get("solved")][:n_show]
    for e in failed:
        out.append("\n" + "=" * 100)
        out.append(f"{e['task']['task_id']}  termination={e['result'].get('termination')}  "
                   f"score={e['result'].get('task_score')}")
        tail = [m for m in e["messages"] if m["role"] != "system"][-6:]
        for m in tail:
            out.append(f"--- {m['role']}:\n{short(m['content'], chars)}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.agent.inspect")
    ap.add_argument("run", type=Path, help="runs/<run-id> or an episodes.jsonl")
    ap.add_argument("--episodes", type=int, default=3, help="failed episodes to show")
    ap.add_argument("--chars", type=int, default=600, help="max characters per message shown")
    args = ap.parse_args(argv)
    eps = load(args.run)
    if not eps:
        print("no episodes yet", file=sys.stderr)
        return 1
    print(report(eps, args.episodes, args.chars))
    return 0


if __name__ == "__main__":
    sys.exit(main())
