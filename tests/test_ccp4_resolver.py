# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The CCP4 resolver finds a setup script wherever the platform puts it.

A Windows installation keeps `ccp4.setup.bat` at the installation
root, and a POSIX installation keeps its setup script in `<root>/bin`.
The resolver searches the root and then `bin`, so a setup script is
found in either layout.

One resolver. Every lookup goes through `_find`, so all callers search
the same directories in the same order.

ON NOTHING: with no installation the resolver returns None, which is
not a pass about the machine.

Not established: that a script found can be sourced, or that the
installation works. The arms establish that a script placed where an
installation places it is found.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import ccp4                                 # noqa: E402


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""


def _install(d: pathlib.Path, where: str, name: str) -> pathlib.Path:
    """A skeleton installation with one setup script in one place."""
    base = d if where == "root" else d / "bin"
    base.mkdir(parents=True, exist_ok=True)
    (d / "bin").mkdir(parents=True, exist_ok=True)
    q = base / name
    q.write_text("# a setup script\n")
    return q


def test_a_posix_setup_in_bin_is_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        want = _install(d, "bin", "ccp4.setup-sh")
        got = ccp4._find(d, ccp4.POSIX_SETUP_NAMES)
        assert got == want, (got, want)
    print("  ok   a POSIX setup script in bin is found")


def test_a_batch_setup_at_the_ROOT_is_found() -> None:
    """The Windows layout: the batch file is at the installation root."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        want = _install(d, "root", "ccp4.setup.bat")
        got = ccp4._find(d, ccp4.BATCH_SETUP_NAMES)
        assert got == want, (
            f"a batch setup at the installation root was not found: "
            f"{got!r}. A resolver that searches only bin reports no "
            f"setup script on a machine that has one.")
    print("  ok   a batch setup at the installation root is found")


def test_a_batch_setup_in_bin_is_still_found() -> None:
    """Both layouts, because installations differ."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        want = _install(d, "bin", "ccp4.setup.bat")
        assert ccp4._find(d, ccp4.BATCH_SETUP_NAMES) == want
    print("  ok   a batch setup in bin is still found")


def test_the_root_is_searched_before_bin() -> None:
    """Declared order, so which one is returned is not incidental."""
    assert ccp4.SEARCH_DIRS[0] == "", (
        f"the root must be searched first: {ccp4.SEARCH_DIRS}")
    assert "bin" in ccp4.SEARCH_DIRS
    print(f"  ok   the search order is {ccp4.SEARCH_DIRS}")


def test_a_program_is_found_with_a_platform_suffix() -> None:
    """`refmac5.exe` is `refmac5` on Windows."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        (d / "bin").mkdir(parents=True)
        (d / "bin" / "refmac5.exe").write_text("x")
        got = ccp4._find(d, ("refmac5",), ccp4.PROGRAM_SUFFIXES)
        assert got is not None and got.name == "refmac5.exe", got
    print("  ok   a program is found with a platform suffix")


def test_nothing_installed_returns_none() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        (d / "bin").mkdir()
        assert ccp4._find(d, ccp4.POSIX_SETUP_NAMES) is None
        assert ccp4._find(d, ccp4.BATCH_SETUP_NAMES) is None
    print("  ok   an empty installation returns None, not a guess")


def test_one_resolver_is_used(  ) -> None:
    """Every lookup goes through `_find`, so none can drift."""
    import inspect
    src = inspect.getsource(ccp4)
    bad = [ln.strip() for ln in src.splitlines()
           if '/ "bin" /' in ln and "def _find" not in ln
           and not ln.strip().startswith("#")]
    assert not bad, (
        "these lines build a path into bin directly instead of going "
        "through the resolver, so each can drift: " + "; ".join(bad[:3]))
    print("  ok   every lookup goes through one resolver")


# ------------------------------------------- where a program's scratch goes
#
# CCP4's setup script exports CCP4_SCR=/tmp/$USER, a directory shared by
# every run of that user, and REFMAC leaves files there that carry the
# model's coordinates. The planted setup script below does the same to a
# directory of its own, so these arms need no CCP4 installation.

_SEEN = [sys.executable, "-c",
         "import os, stat; p = os.environ.get('CCP4_SCR', ''); print(p); "
         "print(oct(stat.S_IMODE(os.stat(p).st_mode)) "
         "if p and os.path.isdir(p) else 'absent')"]


def _on_windows() -> bool:
    import os
    return os.name == "nt"


def _run_seen(d: pathlib.Path, *, sourced: bool, **kw) -> tuple:
    """`ccp4.run(_SEEN)` with the setup script planted under `d` (the
    subshell route) or with the suite already entered (the direct route).
    Returns (the CCP4_SCR the program saw, its mode, how, shared)."""
    import os
    import shutil as _sh
    # `not_run` skips under pytest and raises NotRunHere in script mode,
    # so neither runner counts an arm that could not run as a failure.
    from cannot_run import not_run
    if _sh.which("bash") is None:
        not_run("bash is absent, so no setup script can be sourced",
                NotRunHere)
    if _on_windows():
        # A Windows runner can carry a bash, so the check above does not
        # exclude it; the route sources a POSIX setup script and the
        # private directory's mode is a POSIX permission, neither of which
        # this platform has.
        not_run("the subshell route and a 0700 scratch directory are "
                "POSIX facilities, absent on Windows", NotRunHere)
    shared = d / "shared_scratch"
    shared.mkdir(parents=True, exist_ok=True)
    (d / "bin").mkdir(parents=True, exist_ok=True)
    script = d / "bin" / "ccp4.setup-sh"
    script.write_text(f"export CCP4_SCR={shared}\nexport CINCL={d}\n")
    saved = (ccp4.setup_script, ccp4.already_sourced)
    keep = {k: os.environ.get(k) for k in ("CCP4_SCR", "DEPVERDICT_CCP4_SCR")}
    try:
        ccp4.setup_script = lambda: script
        ccp4.already_sourced = lambda: sourced
        os.environ.pop("DEPVERDICT_CCP4_SCR", None)
        if sourced:
            os.environ["CCP4_SCR"] = str(shared)
        os.environ.update(kw.pop("env", {}))
        p, how = ccp4.run(_SEEN, **kw)
    finally:
        ccp4.setup_script, ccp4.already_sourced = saved
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    lines = (p.stdout or "").strip().splitlines()
    assert p.returncode == 0 and len(lines) == 2, (p.returncode, p.stderr)
    return lines[0], lines[1], how, shared


def test_a_callers_ccp4_scr_reaches_the_program() -> None:
    """A value passed in `extra_env` survives the setup script."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        mine = d / "mine"
        mine.mkdir()
        seen, _mode, how, _shared = _run_seen(
            d, sourced=False, extra_env={"CCP4_SCR": str(mine)})
        assert how == "subshell", how
        assert seen == str(mine), (seen, str(mine))
    print("  ok   a caller's CCP4_SCR reaches the program")


def test_a_program_gets_a_private_scratch_inside_its_working_directory() -> None:
    """Not the shared directory: one of its own, mode 0700, inside the
    working directory, and gone when the program has exited."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        work = d / "work"
        work.mkdir()
        seen, mode, how, shared = _run_seen(d, sourced=False, cwd=str(work))
        assert how == "subshell", how
        assert seen and seen != str(shared), (seen, str(shared))
        assert pathlib.Path(seen).parent == work, (seen, str(work))
        assert mode == "0o700", mode
        assert not pathlib.Path(seen).exists(), seen
    print("  ok   a program gets a private scratch directory, removed after")


def test_a_shell_that_entered_the_suite_gets_the_same_private_scratch() -> None:
    """The direct route: the shell's own CCP4_SCR is the shared one."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        work = d / "work"
        work.mkdir()
        seen, mode, how, shared = _run_seen(d, sourced=True, cwd=str(work))
        assert how == "direct", how
        assert seen and seen != str(shared), (seen, str(shared))
        assert pathlib.Path(seen).parent == work, (seen, str(work))
        assert mode == "0o700", mode
        assert not pathlib.Path(seen).exists(), seen
    print("  ok   the direct route gets a private scratch directory too")


def test_the_named_scratch_directory_is_used_and_kept() -> None:
    """$DEPVERDICT_CCP4_SCR names the directory; it is not removed, and
    `variable_seen_by_programs` reports it."""
    import os
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        chosen = d / "chosen"
        chosen.mkdir()
        seen, _mode, _how, _shared = _run_seen(
            d, sourced=False, env={"DEPVERDICT_CCP4_SCR": str(chosen)})
        assert seen == str(chosen), (seen, str(chosen))
        assert chosen.is_dir(), "the named directory was removed"
        keep = os.environ.get("DEPVERDICT_CCP4_SCR")
        try:
            os.environ["DEPVERDICT_CCP4_SCR"] = str(chosen)
            got = ccp4.variable_seen_by_programs("CCP4_SCR")
            assert got["value"] == str(chosen), got
            os.environ.pop("DEPVERDICT_CCP4_SCR")
            got = ccp4.variable_seen_by_programs("CCP4_SCR")
            assert got["value"] is None and "per call" in got["why"], got
        finally:
            if keep is None:
                os.environ.pop("DEPVERDICT_CCP4_SCR", None)
            else:
                os.environ["DEPVERDICT_CCP4_SCR"] = keep
    print("  ok   the named scratch directory is used, kept and reported")


#: The arms that need a POSIX shell and POSIX permissions.
POSIX_ARMS = (
    test_a_callers_ccp4_scr_reaches_the_program,
    test_a_program_gets_a_private_scratch_inside_its_working_directory,
    test_a_shell_that_entered_the_suite_gets_the_same_private_scratch,
    test_the_named_scratch_directory_is_used_and_kept,
)


def _each_posix_arm_is_skipped() -> None:
    import pytest
    for arm in POSIX_ARMS:
        with pytest.raises(pytest.skip.Exception):
            arm()


def test_under_pytest_a_posix_arm_on_windows_is_a_skip(monkeypatch) -> None:
    """On Windows, where a runner can carry a bash, each POSIX arm is
    reported to pytest as skipped, not failed. Windows is stood in for by
    the suite's own platform test, so the arm runs on any platform; the
    whole of `os.name` is not changed, because the standard library then
    builds Windows paths on a POSIX machine."""
    monkeypatch.setitem(globals(), "_on_windows", lambda: True)
    _each_posix_arm_is_skipped()


def test_under_pytest_a_posix_arm_without_bash_is_a_skip(monkeypatch) -> None:
    import shutil
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    _each_posix_arm_is_skipped()


ARMS = (
    test_a_posix_setup_in_bin_is_found,
    test_a_batch_setup_at_the_ROOT_is_found,
    test_a_batch_setup_in_bin_is_still_found,
    test_the_root_is_searched_before_bin,
    test_a_program_is_found_with_a_platform_suffix,
    test_nothing_installed_returns_none,
    test_one_resolver_is_used,
    test_a_callers_ccp4_scr_reaches_the_program,
    test_a_program_gets_a_private_scratch_inside_its_working_directory,
    test_a_shell_that_entered_the_suite_gets_the_same_private_scratch,
    test_the_named_scratch_directory_is_used_and_kept,
)


if __name__ == "__main__":
    # A failed arm exits 1; an arm that could not run is reported NOT RUN.
    from cannot_run import run_script_arms
    raise SystemExit(run_script_arms(
        ARMS, NotRunHere,
        "the resolver finds a setup script wherever a real installation "
        "puts it"))
