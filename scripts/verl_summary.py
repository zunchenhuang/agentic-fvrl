"""Summarise a verl GRPO run from its episode logs, in option A's terms.

    python scripts/verl_summary.py runs/verl/verl-c-v1 data/verl/c-v1 > results/verl-c-v1/summary.json

verl's own validation metric is the RL reward; this recovers solve rate and mean score per
split for each evaluation, and per-step training statistics, from rollouts/*.jsonl.

An episode is an evaluation episode if its dataset index matches the task's position in
val.parquet and not in train.parquet (tasks.json lists both orders); the few tasks at the
same position in both take their block's label (on a boundary, the evaluation block is
completed to its known size of tasks x n). Evaluation episodes form
blocks of (30 tasks x n) between training steps; training episodes come 88 per step.
"""

import json
import sys
from pathlib import Path


def main(run: str, data: str, n_val: int = 4) -> None:
    rows = []
    for f in sorted(Path(run, "rollouts").glob("*.jsonl")):
        rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    rows.sort(key=lambda r: r["time"])
    order = json.loads(Path(data, "tasks.json").read_text())
    vpos = {t: i for i, t in enumerate(order["val"])}
    tpos = {t: i for i, t in enumerate(order["train"])}
    test = set(order["val"]) - set(order["train"])

    labels = []
    for r in rows:
        t, i = r["task_id"], r.get("index")
        is_val, is_train = i == vpos.get(t), i == tpos.get(t)
        labels.append("val" if is_val and not is_train else "train" if is_train and not is_val else None)
    # Ambiguous rows (same position in both lists) sit inside a block or on a boundary. Inside
    # a block they take its label; on a val/train boundary the val side gets just enough of them
    # to complete its block of len(val) * n_val episodes.
    block = len(order["val"]) * n_val
    k = 0
    while k < len(labels):
        if labels[k] is not None:
            k += 1
            continue
        j = k
        while j < len(labels) and labels[j] is None:
            j += 1
        before = labels[k - 1] if k > 0 else None
        after = labels[j] if j < len(labels) else None
        if before == after or None in (before, after):
            fill = [before or after] * (j - k)
        else:
            side_val_before = before == "val"
            # size of the adjacent val block so far
            m, size = (k - 1, 0) if side_val_before else (j, 0)
            step = -1 if side_val_before else 1
            while 0 <= m < len(labels) and labels[m] == "val":
                size += 1
                m += step
            need = max(0, min(j - k, block - size))
            fill = (["val"] * need + ["train"] * (j - k - need)) if side_val_before else \
                   (["train"] * (j - k - need) + ["val"] * need)
        labels[k:j] = fill
        k = j

    def stats(es):
        if not es:
            return None
        return {"episodes": len(es), "solve_rate": round(sum(e["solved"] for e in es) / len(es), 4),
                "mean_score": round(sum(e["task_score"] for e in es) / len(es), 4),
                "tasks_solved": len({e["task_id"] for e in es if e["solved"]}),
                "mean_checks": round(sum(e["checks"] for e in es) / len(es), 2),
                "episodes_with_attempted_violation": sum(1 for e in es if e.get("gate_rules_attempted")),
                "gate_failed_at_submit": sum(1 for e in es if not e.get("gate_passed", True))}

    blocks, cur, kind = [], [], None
    for r, lab in zip(rows, labels, strict=True):
        if lab != kind and cur:
            blocks.append((kind, cur))
            cur = []
        kind = lab
        cur.append(r)
    if cur:
        blocks.append((kind, cur))

    evals, train_steps = [], []
    for kind, es in blocks:
        if kind == "val":
            evals.append({"train": stats([e for e in es if e["task_id"] not in test]),
                          "test": stats([e for e in es if e["task_id"] in test]), "episodes": len(es)})
        else:
            for i in range(0, len(es), 88):
                train_steps.append(stats(es[i:i + 88]))
    out = {"evals": evals, "train_steps": train_steps, "episodes": len(rows),
           "note": "eval blocks in order (verl: before training, then every test_freq steps and at the end)"}
    print(json.dumps(out, indent=1))
    for n, ev in enumerate(evals):
        tr, te = ev["train"], ev["test"]
        print(f"eval {n}: {ev['episodes']} eps | train solve {tr['solve_rate']:.3f} score {tr['mean_score']:.3f} "
              f"tasks {tr['tasks_solved']} | test solve {te['solve_rate']:.3f} score {te['mean_score']:.3f}",
              file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
