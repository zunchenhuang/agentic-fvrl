"""Train/test task splits. Test tasks get no SFT data and no RL updates."""

from __future__ import annotations

import json
from pathlib import Path


def load_split(root: Path, family: str) -> dict[str, set[str]]:
    """{"test": {...task ids}}; every other task of the family is train."""
    f = root / "configs" / "splits" / f"{family}.json"
    if not f.exists():
        return {"test": set()}
    cfg = json.loads(f.read_text())
    return {"test": {t for group in cfg.get("test_groups", {}).values() for t in group}}


def in_split(task_id: str, split: str, test: set[str]) -> bool:
    if split == "all":
        return True
    if split == "test":
        return task_id in test
    if split == "train":
        return task_id not in test
    raise ValueError(f"unknown split {split!r}; use train, test or all")
