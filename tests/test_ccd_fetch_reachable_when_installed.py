# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The dictionary fetch is reachable from an installed package, and a
dictionary the package's search chose because none was named, old or
undated, is reported as a warning naming that fetch.

- The fetch script is package data (`depverdict/data/get_ccd.sh`, matched by
  `pyproject.toml`'s package-data), so a wheel carries it; `fetch_command()`
  names it, and no message in the package sends a user to
  `./scripts/get_ccd.sh`, which only a checkout carries.
- `scripts/get_ccd.sh` in a checkout runs the packaged script.
- `selection_warning` fires on a searched-for copy older than the bar or
  undated, and not on a named copy or a current one; `--doctor` marks the
  dictionary line and prints it, and a check run that read the dictionary
  carries it in `reference_notes` and in its text.

Every dictionary here is invented and built in a temporary directory; the
fetch script is run only on its offline path (a copy already present and
too small to be complete), so nothing is downloaded.
"""
from __future__ import annotations

import ast
import datetime
import fnmatch
import os
import pathlib
import subprocess
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "depverdict"


def test_the_fetch_script_is_package_data_and_is_named():
    from depverdict.ligand import ccd
    script = ccd.FETCH_SCRIPT
    assert script.is_file(), script
    rel = script.relative_to(PKG).as_posix()
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pats = data["tool"]["setuptools"]["package-data"]["depverdict"]
    assert any(fnmatch.fnmatch(rel, p) for p in pats), (rel, pats)
    assert str(script) in ccd.fetch_command(), ccd.fetch_command()
    assert ccd.fetch_command(refresh=True).endswith(" --refresh")


def test_no_message_in_the_package_names_the_checkout_script():
    hits = []
    for p in sorted(PKG.rglob("*.py")):
        tree = ast.parse(p.read_text())
        # Docstrings describe the source distribution to a reader of the
        # code; the arm is about text a user is shown.
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef,
                                  ast.AsyncFunctionDef, ast.ClassDef))
                and n.body and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and id(node) not in docs \
                    and "scripts/get_ccd" in node.value:
                hits.append(f"{p.relative_to(ROOT)}:{node.lineno}")
    assert not hits, ("a message sends an installed user to a script the "
                      "installation does not carry: " + ", ".join(hits))


def _run_fetch(cmd, home):
    cache = home / ".cache" / "depverdict"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "components.cif").write_text("data_AAA\n_chem_comp.id AAA\n")
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    return subprocess.run(cmd, env=env, capture_output=True, text=True,
                          timeout=60)


def test_the_checkout_script_runs_the_packaged_one(tmp_path):
    import shutil
    from depverdict.ligand import ccd
    if os.name == "nt" or not shutil.which("bash"):
        pytest.skip("COULD NOT RUN: the fetch script is a bash script and "
                    "no POSIX bash is available here")
    a = _run_fetch(["bash", str(ROOT / "scripts" / "get_ccd.sh")],
                   tmp_path / "a")
    b = _run_fetch(["bash", str(ccd.FETCH_SCRIPT)], tmp_path / "b")
    assert a.returncode == 1 and b.returncode == 1, (a, b)
    assert "has only 1 components" in a.stdout, a.stdout
    norm = lambda s, h: s.replace(str(h), "HOME")
    assert norm(a.stdout, tmp_path / "a") == norm(b.stdout, tmp_path / "b")


def _dictionary(path, date, n=2600):
    """An invented components.cif over the locator's 1 MB floor."""
    lines = []
    for i in range(n):
        lines += [f"data_Q{i:04d}", f"_chem_comp.id Q{i:04d}",
                  f"_chem_comp.name 'INVENTED COMPONENT {i}'"]
        if date:
            lines.append(f"_chem_comp.pdbx_modified_date {date}")
        lines.append("# " + "x" * 400)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    assert path.stat().st_size > 1_000_000
    return path


def test_a_searched_old_copy_is_warned_about(tmp_path, monkeypatch):
    from depverdict.ligand import ccd
    monkeypatch.delenv("DEPVERDICT_CCD", raising=False)
    old = _dictionary(tmp_path / "old" / "components.cif", "2025-01-02")
    w = ccd.selection_warning(old)
    assert w and str(old) in w, w
    assert "chosen by this package's search" in w, w
    assert ccd.fetch_command() in w, w


def test_an_undated_searched_copy_is_warned_about(tmp_path, monkeypatch):
    from depverdict.ligand import ccd
    monkeypatch.delenv("DEPVERDICT_CCD", raising=False)
    und = _dictionary(tmp_path / "und" / "components.cif", None)
    w = ccd.selection_warning(und)
    assert w and "does not establish" in w, w


def test_a_named_or_current_copy_is_not(tmp_path, monkeypatch):
    from depverdict.ligand import ccd
    old = _dictionary(tmp_path / "old" / "components.cif", "2025-01-02")
    monkeypatch.setenv("DEPVERDICT_CCD", str(old))
    assert ccd.selection_warning(old) is None
    monkeypatch.delenv("DEPVERDICT_CCD")
    new = _dictionary(tmp_path / "new" / "components.cif",
                      datetime.date.today().isoformat())
    assert ccd.selection_warning(new) is None


def test_the_doctor_marks_and_prints_the_warning(monkeypatch, capsys):
    from depverdict import setup_cmd
    from depverdict.ligand import ccd
    real = ccd.available

    def avail():
        out = real()
        out["ccd_path"] = out.get("ccd_path") or "/invented/components.cif"
        out["ccd_selection_warning"] = "AN INVENTED SELECTION WARNING"
        out["ccd_staleness_warning"] = None
        return out
    monkeypatch.setattr(ccd, "available", avail)
    setup_cmd.doctor(as_json=False)
    text = capsys.readouterr().out
    line = next((ln for ln in text.splitlines() if " CCD " in ln
                 and "components.cif" in ln), "")
    assert line.strip().startswith("!!"), line
    assert "AN INVENTED SELECTION WARNING" in text


def test_a_check_run_carries_the_warning(monkeypatch):
    from depverdict import report, run as run_mod
    from depverdict.ligand import ccd
    try:
        ccd.shared()
    except ccd.CCDNotFound as exc:
        pytest.skip(f"COULD NOT RUN: no dictionary on this machine ({exc})")
    monkeypatch.setattr(ccd, "selection_warning",
                        lambda path=None: "AN INVENTED SELECTION WARNING")
    res = run_mod.run(str(ROOT / "tests" / "synthetic" / "synthetic.cif"))
    assert res.get("reference_notes") == ["AN INVENTED SELECTION WARNING"], \
        res.get("reference_notes")
    text = report.text(res)
    assert "REFERENCE DATA" in text and "INVENTED SELECTION" in text
