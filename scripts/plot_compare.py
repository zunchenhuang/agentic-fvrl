"""Option A (own GRPO loop) vs option B (verl): same tasks, reward, budget and start model.

    python scripts/plot_compare.py results/grpo-c-v1/metrics.jsonl \
        results/verl-c-v1/metrics.jsonl results/verl-c-v1/summary.json docs/img/grpo-vs-verl.png
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2 (light surface)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
EVAL_STEPS = [0, 10, 20, 30]


def style(ax, title, ylabel, xlabel="GRPO step"):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def pass_avg(steps, ys, k=2):
    return ([steps[i + k - 1] for i in range(0, len(ys) - k + 1, k)],
            [sum(ys[i:i + k]) / k for i in range(0, len(ys) - k + 1, k)])


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", fontsize=8.5, color=INK,
                va="center")
    ax.plot([], [], color=color)


def main(a_path, v_path, v_summary, dst):
    with open(a_path) as f:
        a = [json.loads(x) for x in f if x.strip()]
    with open(v_path) as f:
        v = [json.loads(x) for x in f if x.strip()]
    with open(v_summary) as f:
        vs = json.load(f)
    a_tr = [r for r in a if r["kind"] == "train"]
    a_ev = [r for r in a if r["kind"] == "eval"]
    v_tr = [r for r in v if "critic/score/mean" in r["data"]]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.1))
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ya = [r["train_solve_rate"] * 100 for r in a_ev]
    yv = [e["train"]["solve_rate"] * 100 for e in vs["evals"]]
    ax.plot(EVAL_STEPS, ya, color=BLUE, linewidth=2, marker="o", markersize=7, label="own GRPO loop")
    ax.plot(EVAL_STEPS, yv, color=ORANGE, linewidth=2, marker="s", markersize=7, label="verl")
    ax.annotate(f"{ya[-1]:.1f}%", (30, ya[-1]), xytext=(0, 9), textcoords="offset points", ha="center",
                fontsize=8.5, color=INK)
    ax.annotate(f"{yv[-1]:.1f}%", (30, yv[-1]), xytext=(0, -15), textcoords="offset points", ha="center",
                fontsize=8.5, color=INK)
    ax.set_ylim(30, 65)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax, "Eval: training tasks solved", "% episodes (22 tasks × 4)")

    ax = axes[1]
    ax.plot(EVAL_STEPS, [r["test_mean_score"] for r in a_ev], color=BLUE, linewidth=2, marker="o", markersize=7)
    ax.plot(EVAL_STEPS, [e["test"]["mean_score"] for e in vs["evals"]], color=ORANGE, linewidth=2,
            marker="s", markersize=7)
    ax.set_ylim(0.5, 1.0)
    style(ax, "Eval: held-out tasks, mean score", "proved-goal score (8 tasks × 4)")

    ax = axes[2]
    xa, ya = pass_avg([r["step"] for r in a_tr], [r["mean_rl_reward"] for r in a_tr])
    xv, yv = pass_avg([r["step"] for r in v_tr], [r["data"]["critic/score/mean"] for r in v_tr])
    ax.plot(xa, ya, color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.plot(xv, yv, color=ORANGE, linewidth=2, marker="s", markersize=4)
    style(ax, "Rollout reward (per pass over the tasks)", "mean RL reward")

    ax = axes[3]
    ax.plot([r["step"] for r in a_tr[1:]], [r["train_kl"] for r in a_tr[1:]], color=BLUE, linewidth=2)
    ax.plot([r["step"] for r in v_tr[1:]], [r["data"]["actor/kl_loss"] for r in v_tr[1:]], color=ORANGE,
            linewidth=2)
    ax.set_yscale("log")
    ax.annotate("own loop", (30, a_tr[-1]["train_kl"]), xytext=(-4, 9), textcoords="offset points",
                ha="right", fontsize=8.5, color=INK)
    ax.annotate("verl", (30, v_tr[-1]["data"]["actor/kl_loss"]), xytext=(-4, -12), textcoords="offset points",
                ha="right", fontsize=8.5, color=INK)
    style(ax, "KL to the SFT model (log scale)", "per-token KL")

    fig.suptitle("Same environment, reward, budget and start model; two GRPO implementations (30 steps × 88 episodes)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(dst, dpi=150)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
