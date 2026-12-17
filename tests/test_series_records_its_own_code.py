# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The case-series runner records which code ran: a commit only where the
code directory is the top of its own git checkout, never the commit of a
repository that merely encloses it (an installed package under a case
directory), and the version and the installer's recorded origin of the
package a child started there imports.

Each arm builds its own directories and repositories; `code_identity` is
called directly, so no round runs and nothing is requested.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from git_isolation import REPOSITORY_VARIABLES  # noqa: E402


@pytest.fixture(autouse=True)
def _outside_the_calling_repository(monkeypatch):
    """Every arm builds and reads its own repositories, so the variables
    a pre-commit hook receives that name the repository being committed
    are removed for each arm (`git_isolation`)."""
    for k in REPOSITORY_VARIABLES:
        monkeypatch.delenv(k, raising=False)
RUNNER = ROOT / "bench" / "run_case_series.py"


def _runner():
    spec = importlib.util.spec_from_file_location("_case_series_id", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                          text=True, check=True).stdout.strip()


def _repo(path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    (path / "README").write_text("an invented repository\n")
    _git(path, "init", "-q")
    _git(path, "add", "README")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@invalid",
         "commit", "-qm", "invented")
    return _git(path, "rev-parse", "HEAD")


def _package(code: pathlib.Path, version="9.9.9", direct_url=None):
    pkg = code / "depverdict"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n')
    di = code / f"depverdict-{version}.dist-info"
    di.mkdir()
    (di / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: depverdict\nVersion: {version}\n")
    (di / "RECORD").write_text("")
    if direct_url is not None:
        (di / "direct_url.json").write_text(json.dumps(direct_url))


def test_a_directory_inside_another_repository_records_no_commit(tmp_path):
    outer = tmp_path / "enclosing"
    head = _repo(outer)
    code = outer / "venv" / "lib" / "site-packages"
    _package(code)
    got = _runner().code_identity(code)
    assert got["commit"] is None, (got, head)
    assert "not the top of a git checkout" in got["why_no_commit"], got
    assert str(outer) in got["why_no_commit"], got


def test_a_checkout_of_its_own_records_its_commit(tmp_path):
    code = tmp_path / "checkout"
    head = _repo(code)
    got = _runner().code_identity(code)
    assert got["commit"] == head, got
    assert got["modified_tracked_files"] is False, got


def test_the_installed_version_and_origin_are_recorded(tmp_path):
    code = tmp_path / "site-packages"
    url = {"url": "file:///wheels/depverdict-9.9.9-py3-none-any.whl",
           "archive_info": {"hash": "sha256=" + "ab" * 32}}
    _package(code, direct_url=url)
    got = _runner().code_identity(code)
    dist = got.get("distribution") or {}
    assert dist.get("module_version") == "9.9.9", got
    assert dist.get("version") == "9.9.9", got
    assert dist.get("direct_url") == url, got
    assert got["commit"] is None, got
