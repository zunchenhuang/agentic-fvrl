"""Task families: Lean 4 proofs (VERINA) and C loop-annotation synthesis (ACSL by Example)."""

from __future__ import annotations

from pathlib import Path

from agentic_fvrl.tasks.base import EditError, Task
from agentic_fvrl.tasks.c_tasks import CTask, load_acsl
from agentic_fvrl.tasks.lean_tasks import LeanTask, load_verina

__all__ = ["CTask", "EditError", "LeanTask", "Task", "load_tasks"]


def load_tasks(family: str, data_raw: Path, mode: str | None = None,
               ids: list[str] | None = None, limit: int | None = None) -> list[Task]:
    """Load tasks from data/raw (as staged by scripts/stage.sh data)."""
    if family == "lean":
        tasks: list[Task] = list(load_verina(data_raw / "verina" / "datasets" / "verina", mode or "proof", ids))
    elif family == "c":
        calib = data_raw.parent / "processed" / "calibration_c.json"
        tasks = list(load_acsl(data_raw / "acsl-by-example" / "StandardAlgorithms", mode or "annotate", ids,
                               calibration=calib))
    else:
        raise ValueError(f"unknown task family {family!r} (lean | c)")
    return tasks[:limit] if limit else tasks
