import os
from pathlib import Path

import pytest

from agentic_fvrl import lock, paths


@pytest.fixture()
def root(tmp_path: Path, monkeypatch) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "versions.env").write_text("# pins\nLEAN_TOOLCHAIN=leanprover/lean4:v4.24.0\n\nX=1\n")
    (tmp_path / "env.sh").write_text("# stub\n")
    monkeypatch.setenv("PROJ_ROOT", str(tmp_path))
    return tmp_path.resolve()


def test_project_root_from_env(root):
    assert paths.project_root() == root


def test_ensure_inside_accepts_project_paths(root):
    assert paths.ensure_inside(root / "runs" / "x") == root / "runs" / "x"


def test_ensure_inside_rejects_outside_and_symlink_escape(root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    with pytest.raises(paths.OutsideProjectError):
        paths.ensure_inside(outside / "f")
    link = root / "escape"
    os.symlink(outside, link)
    with pytest.raises(paths.OutsideProjectError):
        paths.ensure_inside(link / "f")


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".."])
def test_runs_dir_rejects_bad_ids(root, bad):
    with pytest.raises(ValueError):
        paths.runs_dir(bad)


def test_runs_dir_creates_inside(root):
    d = paths.runs_dir("smoke-1")
    assert d.is_dir() and d.parent == root / "runs"


def test_read_env_file(root):
    pins = lock.read_env_file(root / "configs" / "versions.env")
    assert pins == {"LEAN_TOOLCHAIN": "leanprover/lean4:v4.24.0", "X": "1"}


def test_build_lock_on_empty_project(root):
    data = lock.build_lock(root, digests=False)
    assert data["pins"]["X"] == "1"
    assert data["containers"] == {} and data["models"] == {}
