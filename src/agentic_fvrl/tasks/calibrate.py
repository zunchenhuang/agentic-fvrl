"""Calibrate the C task set against the real verifiers.

For every ACSL-by-Example task, the *reference* implementation (with its original
annotations) is run through WP and Eva exactly as the agent's submission would be:

* WP must prove every goal  -> otherwise the task is dropped (reward 1.0 unreachable);
* Eva must report no alarms  -> otherwise Eva is removed from that task's checks
                                 (it is then scored on WP alone).

    python -m agentic_fvrl.tasks.calibrate --jobs 16

Writes data/processed/calibration_c.json (read automatically by load_tasks) and
runs/calibration/c-<timestamp>/report.md. Re-run whenever the toolchain or the
WP/Eva options change.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.tasks.c_tasks import CTask, load_acsl
from agentic_fvrl.verifiers import build_verifiers


def calibrate_one(task: CTask, verifiers: dict, work: Path) -> dict:
    files = task.apply_edit(task.files, "impl", task.reference)
    gate = task.gate(files)
    out: dict = {"gate_ok": gate.passed, "checks": list(task.checks)}
    for kind in task.checks:
        res = verifiers[kind].check(task, files, work / kind)
        out[kind] = {"ok": res.ok, "score": round(res.score, 4), "summary": res.summary,
                     "seconds": round(res.seconds, 2), **res.stats,
                     "issues": [d.short() for d in res.diagnostics if d.severity != "info"][:8]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.tasks.calibrate")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--keep-work", action="store_true")
    args = ap.parse_args(argv)

    root = project_root()
    sa = root / "data" / "raw" / "acsl-by-example" / "StandardAlgorithms"
    tasks = load_acsl(sa, ids=[t for t in args.tasks.split(",") if t] or None)    # uncalibrated
    verifiers = build_verifiers(root, ("eva", "wp"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ensure_inside(root / "runs" / "calibration" / f"c-{stamp}")
    run_dir.mkdir(parents=True)
    print(f"[calibrate] {len(tasks)} C tasks, {args.jobs} parallel, output {run_dir.relative_to(root)}", flush=True)

    results: dict[str, dict] = {}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(calibrate_one, t, verifiers, run_dir / "work" / t.task_id.replace("/", "__")): t
                for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # report and continue
                r = {"error": f"{type(e).__name__}: {e}"}
            results[t.task_id] = r
            wp = r.get("wp", {}).get("summary", r.get("error", "?"))
            eva = r.get("eva", {}).get("summary", "n/a")
            print(f"[calibrate] {i:3d}/{len(tasks)} {t.task_id:42s} wp: {wp:24s} eva: {eva}", flush=True)

    out = root / "data" / "processed" / "calibration_c.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.tasks and out.exists():                  # partial run: merge into the existing file
        merged = json.loads(out.read_text())
        merged.update(results)
        results = merged
    out.write_text(json.dumps(dict(sorted(results.items())), indent=2) + "\n")

    kept = [k for k, v in results.items() if v.get("wp", {}).get("ok")]
    eva_ok = [k for k in kept if v_ok(results[k], "eva")]
    lines = [f"# C task calibration ({stamp})", "",
             f"- tasks: {len(results)}; kept (WP fully proved): {len(kept)}; "
             f"with Eva clean: {len(eva_ok)}; time: {time.monotonic() - t0:.0f} s", "",
             "| task | WP | Eva | kept |", "|---|---|---|---|"]
    for k, v in sorted(results.items()):
        lines.append(f"| {k} | {v.get('wp', {}).get('summary', v.get('error', ''))} | "
                     f"{v.get('eva', {}).get('summary', 'n/a')} | {'yes' if k in kept else 'no'} |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    if not args.keep_work:
        shutil.rmtree(run_dir / "work", ignore_errors=True)
    print("\n".join(lines[:3]))
    print(f"[calibrate] wrote {out.relative_to(root)} and {(run_dir / 'report.md').relative_to(root)}")
    return 0


def v_ok(entry: dict, kind: str) -> bool:
    return bool(entry.get(kind, {}).get("ok"))


if __name__ == "__main__":
    sys.exit(main())
