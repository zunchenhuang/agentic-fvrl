"""GRPO bookkeeping that needs no GPU: the RL reward and group-relative advantages.

GRPO in one paragraph: for each task the policy plays G episodes (a *group*). Each
episode gets a scalar reward. Its *advantage* is how much better it did than its own
group: A_i = (r_i - mean(r)) / (std(r) + eps). The trainer then raises the log-probability
of every token the model generated in episodes with A > 0 and lowers it where A < 0.
No value network is needed: the group mean is the baseline. A group whose episodes all
got the same reward has A = 0 everywhere and teaches nothing, so it is skipped.
"""

from __future__ import annotations

import math
from collections import defaultdict


def rl_reward(result: dict, solve_bonus: float = 0.5, check_cost: float = 0.0) -> float:
    """Reward used for RL, from an episode result.

    The evaluation score already gives partial credit (proved goals / goals), but then a
    near-miss (0.97) and a full proof (1.0) are almost equal. Mixing in a bonus for being
    fully solved keeps the incentive to finish: (1 - b) * score + b * solved. A gate
    violation makes both terms 0 (compute_reward already zeroes score and solved).
    """
    score = float(result.get("task_score", 0.0) or 0.0)
    solved = 1.0 if result.get("solved") else 0.0
    checks = int(result.get("counters", {}).get("checks", 0))
    return (1.0 - solve_bonus) * score + solve_bonus * solved - check_cost * checks


def group_advantages(groups: dict[str, list[float]], std_normalize: bool = True,
                     eps: float = 1e-6) -> dict[str, list[float]]:
    """Advantages per group (same order as the rewards). Zero-variance groups -> zeros."""
    out = {}
    for key, rs in groups.items():
        if not rs:
            out[key] = []
            continue
        mean = sum(rs) / len(rs)
        var = sum((r - mean) ** 2 for r in rs) / len(rs)
        std = math.sqrt(var)
        if std < eps:
            out[key] = [0.0] * len(rs)
        elif std_normalize:
            out[key] = [(r - mean) / (std + eps) for r in rs]
        else:
            out[key] = [r - mean for r in rs]
    return out


def build_batch(episodes: list[dict], solve_bonus: float, check_cost: float,
                std_normalize: bool = True) -> tuple[list[dict], dict]:
    """Episodes -> training rows (only non-zero advantages) and group statistics."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, ep in enumerate(episodes):
        groups[ep["task"]["task_id"]].append(i)
    rewards = [rl_reward(ep["result"], solve_bonus, check_cost) for ep in episodes]
    adv = group_advantages({k: [rewards[i] for i in idx] for k, idx in groups.items()}, std_normalize)
    rows = []
    for key, idx in groups.items():
        for i, a in zip(idx, adv[key], strict=True):
            if a != 0.0:
                rows.append({"episode_id": episodes[i]["episode_id"], "task_id": key,
                             "messages": episodes[i]["messages"], "reward": rewards[i], "advantage": a})
    n_groups = len(groups)
    flat = sum(1 for key in groups if all(a == 0.0 for a in adv[key]))
    stats = {"groups": n_groups, "groups_zero_variance": flat,
             "frac_groups_with_signal": round((n_groups - flat) / n_groups, 4) if n_groups else 0.0,
             "train_rows": len(rows), "mean_rl_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0}
    return rows, stats
