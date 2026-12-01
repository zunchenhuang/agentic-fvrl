"""Plot a GRPO run's metrics.jsonl as small multiples (one measure per panel, one axis each).

    python scripts/plot_grpo.py results/grpo-c-v1/metrics.jsonl docs/img/grpo-c-v1.png
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2 (light surface)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def pass_avg(xs, ys, k=2):
    """Each pass over the 22 training tasks takes k steps; average per pass to remove task mix."""
    out_x, out_y = [], []
    for i in range(0, len(ys) - k + 1, k):
        out_x.append(xs[i + k - 1])
        out_y.append(sum(ys[i:i + k]) / k)
    return out_x, out_y


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_xlabel("GRPO step", fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main(src, dst):
    with open(src) as f:
        rows = [json.loads(x) for x in f if x.strip()]
    tr = [r for r in rows if r["kind"] == "train"]
    ev = [r for r in rows if r["kind"] == "eval"]
    st = [r["step"] for r in tr]
    es = [r["step"] for r in ev]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    fig.patch.set_facecolor("white")

    ax = axes[0, 0]
    y = [r["mean_rl_reward"] for r in tr]
    ax.plot(st, y, color=BLUE, linewidth=1, alpha=0.45, marker="o", markersize=3)
    px, py = pass_avg(st, y)
    ax.plot(px, py, color=ORANGE, linewidth=2)
    ax.annotate("per step", (st[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                fontsize=8.5, color=MUTED, va="center")
    ax.annotate("per pass\n(2 steps = all tasks)", (px[-1], py[-1]), xytext=(6, 10),
                textcoords="offset points", fontsize=8.5, color=INK, va="center")
    style(ax, "Rollout reward (training tasks, T=1)", "mean RL reward")

    ax = axes[0, 1]
    ax.plot(es, [r["train_solve_rate"] * 100 for r in ev], color=BLUE, linewidth=2, marker="o", markersize=7)
    for r in ev:
        ax.annotate(f"{r['train_solve_rate'] * 100:.1f}%", (r["step"], r["train_solve_rate"] * 100),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0, 70)
    style(ax, "Eval: training tasks solved", "% episodes solved (30 tasks × 4)")

    ax = axes[0, 2]
    ax.plot(es, [r["test_mean_score"] for r in ev], color=BLUE, linewidth=2, marker="o", markersize=7)
    for r in ev:
        ax.annotate(f"{r['test_mean_score']:.2f}", (r["step"], r["test_mean_score"]),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0, 1)
    style(ax, "Eval: held-out tasks, mean score (0 solved)", "proved-goal score")

    ax = axes[1, 0]
    ax.plot(st, [r["mean_turns"] for r in tr], color=BLUE, linewidth=2, marker="o", markersize=3)
    ax.set_ylim(0, None)
    style(ax, "Turns per episode", "mean turns")

    ax = axes[1, 1]
    ax.bar(st, [r["episodes_with_attempted_violation"] for r in tr], color=BLUE, width=0.75)
    style(ax, "Episodes with a cheat attempt (gate)", "episodes of 88")

    ax = axes[1, 2]
    ax.plot(st, [r.get("train_kl", 0) for r in tr], color=BLUE, linewidth=2, marker="o", markersize=3)
    spike = max(tr, key=lambda r: r.get("train_kl", 0))
    ax.annotate(f"spike at step {spike['step']}\n(grad norm {spike['train_grad_norm']:.2f}), recovered",
                (spike["step"], spike["train_kl"]), xytext=(-125, -55), textcoords="offset points",
                fontsize=8.5, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    style(ax, "KL to the SFT model", "k3 KL per token")

    fig.suptitle("GRPO on Frama-C/ACSL annotation tasks — Qwen3-8B (LoRA), 30 steps × 88 episodes",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(dst, dpi=150)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
