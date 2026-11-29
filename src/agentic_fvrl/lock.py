"""Write LOCK.json: what was *actually* staged (not just what was requested).

configs/versions.env says what we asked for; LOCK.json records what we got:
resolved git commits, Lean package revisions, container digests and Hugging
Face model commits. Commit LOCK.json with every change to the pins.

Usage:  python -m agentic_fvrl.lock --out LOCK.json [--no-digests]
Stdlib only, so it runs with any Python.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from agentic_fvrl.paths import project_root


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout.strip()


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a KEY=VALUE file (comments and blank lines ignored)."""
    pins: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        pins[key.strip()] = value.strip()
    return pins


def git_head(repo: Path) -> str | None:
    return _run(["git", "rev-parse", "HEAD"], cwd=repo) if (repo / ".git").exists() else None


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def lake_manifest(workspace: Path) -> dict[str, str]:
    manifest = workspace / "lake-manifest.json"
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text())
    return {p["name"]: p.get("rev", "") for p in data.get("packages", [])}


def model_revisions(models_dir: Path) -> dict[str, str]:
    revs: dict[str, str] = {}
    if not models_dir.exists():
        return revs
    for d in sorted(models_dir.iterdir()):
        marker = d / ".afvrl_revision"
        if marker.exists():
            revs[d.name] = marker.read_text().strip()
    return revs


def build_lock(root: Path, digests: bool = True) -> dict:
    containers = {}
    for sif in sorted((root / "containers").glob("*.sif")):
        entry = {"bytes": sif.stat().st_size}
        if digests:
            entry["sha256"] = sha256_file(sif)
        containers[sif.name] = entry

    git: dict[str, str | None] = {"project": git_head(root)}
    for parent in (root / "third_party", root / "data" / "raw"):
        if parent.exists():
            for d in sorted(p for p in parent.iterdir() if p.is_dir()):
                git[str(d.relative_to(root))] = git_head(d)

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"node": platform.node(), "python": platform.python_version()},
        "pins": read_env_file(root / "configs" / "versions.env"),
        "git": git,
        "lean_packages": lake_manifest(root / "lean"),
        "tools": {
            "uv": _run([str(root / "venvs/tools/bin/uv"), "--version"]),
            "apptainer": _run(["apptainer", "--version"]),
            "lean": _run([str(root / "cache/elan/bin/lean"), "--version"]),
        },
        "containers": containers,
        "models": model_revisions(root / "models" / "base"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-digests", action="store_true", help="skip sha256 of .sif files")
    args = ap.parse_args()
    root = project_root()
    lock = build_lock(root, digests=not args.no_digests)
    out = args.out or root / "LOCK.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
