"""verl datasets for agentic-fvrl: one row per task, the agent loop does the rest.

    python -m agentic_fvrl.train.verl_data --family c --out data/verl/c-v1

Writes train.parquet (training split) and val.parquet (all tasks, for evaluation).
Each row: data_source, prompt (system + task message, used by verl for length checks
and logging), agent_name="agentic_fvrl", extra_info {task_id, split, index}. Needs
pandas + pyarrow, so it runs inside rl.sif (`ctr rl ...`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_fvrl.agent.env import AgentEnv, Budget
from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.train.splits import in_split, load_split


def rows(family: str, split: str, root: Path) -> list[dict]:
    test = load_split(root, family)["test"]
    out = []
    for t in load_tasks(family, root / "data" / "raw"):
        if not in_split(t.task_id, split, test):
            continue
        env = AgentEnv(t, {}, Path("/nonexistent"), Budget())
        prompt = [{"role": "system", "content": env.system_prompt()}, {"role": "user", "content": env.reset()}]
        out.append({"data_source": f"agentic_fvrl/{family}", "prompt": prompt, "agent_name": "agentic_fvrl",
                    "extra_info": {"task_id": t.task_id, "split": "test" if t.task_id in test else "train",
                                   "index": len(out)}})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.train.verl_data")
    ap.add_argument("--family", default="c")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import pandas as pd

    root = project_root()
    out = ensure_inside(root / args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", "train"), ("val", "all")):
        rs = rows(args.family, split, root)
        pd.DataFrame(rs).to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(rs)} tasks -> {out / (name + '.parquet')}")
    (out / "tasks.json").write_text(json.dumps({n: [r["extra_info"]["task_id"] for r in rows(args.family, s, root)]
                                                for n, s in (("train", "train"), ("val", "all"))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
