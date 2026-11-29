"""Project paths and the folder contract, from Python's side.

Every component asks this module for paths instead of hard-coding them, and
anything that writes files calls `ensure_inside()` first, so a bug cannot
quietly write to $HOME or /tmp.
"""

from __future__ import annotations

import os
from pathlib import Path


class OutsideProjectError(RuntimeError):
    """Raised when code tries to use a path outside PROJ_ROOT."""


def project_root() -> Path:
    """PROJ_ROOT from the environment, else the nearest parent holding env.sh."""
    env = os.environ.get("PROJ_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "env.sh").is_file() and (parent / "configs" / "versions.env").is_file():
            return parent
    raise RuntimeError("PROJ_ROOT not set and env.sh not found above this file; source env.sh")


def ensure_inside(path: str | os.PathLike[str], root: Path | None = None) -> Path:
    """Resolve `path` (following symlinks) and fail unless it is inside PROJ_ROOT."""
    root = (root or project_root()).resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise OutsideProjectError(f"{resolved} is outside PROJ_ROOT ({root})")
    return resolved


def runs_dir(run_id: str, root: Path | None = None) -> Path:
    """runs/<run_id>/, created on demand."""
    root = root or project_root()
    if not run_id or "/" in run_id or run_id in {".", ".."}:
        raise ValueError(f"invalid run id: {run_id!r}")
    path = ensure_inside(root / "runs" / run_id, root)
    path.mkdir(parents=True, exist_ok=True)
    return path
