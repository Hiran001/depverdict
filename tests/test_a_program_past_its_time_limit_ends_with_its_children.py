# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A program that reaches its time limit ends with every process it started.

`subprocess.run` with a timeout kills the process it started and nothing
else. A program entered through a shell, or one that is a wrapper around
another (refmacat around refmac5), leaves its child running when only it
is killed, and a child that hangs then keeps a core busy with nothing
waiting for it. The stand-in here is a shell script that starts a child
detached from its output and then waits. It reproduces that shape with
`sh` and `sleep` alone, so most arms run with or without CCP4.

Arms:
  - `ccp4.run` at its time limit, directly and through a sourced setup
    script: the stand-in and its child are gone.
  - `phenix.run` the same, where the sourced route leaves a shell, the
    stand-in and its child.
  - `refmac.run` on the synthetic fixture with the stand-in in place of
    refmac5 and `DEPVERDICT_PROGRAM_TIME_LIMIT` at 3 s: the call raises
    `TimeoutExpired` within the limit and nothing it started survives.
  - the coverage scan's suite launcher at its own time limit: the suite
    and the program it started are gone.
  - a process-group kill from outside, as a campaign driver sends it
    (SIGTERM to the group, then SIGKILL), reaches a program started by
    `ccp4.run`, because the program stays in its caller's group.
  - `time_limit`: the variable caps a limit, an unset variable keeps it,
    and a value that is not a positive number of seconds raises.
  - the test configuration sets the variable for every suite pytest runs.

Every pid a stand-in starts is appended to a file, and an arm passes
only when every one of them is gone. A pid still alive after an arm is
killed by that arm, by pid, after its own cmdline has been read back, so
a failing arm leaves nothing running either.

On nothing: the refmac.run arm reports NOT RUN, not a pass, where CCP4
cannot be entered, because refmac.run prepares its restraint library from
CCP4's before it starts the program. The other arms need only `sh`,
`sleep` and `bash`.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
VARIABLE = "DEPVERDICT_PROGRAM_TIME_LIMIT"

#: The arms that start a POSIX shell stand-in and end it by process group.
#: Process groups, `os.killpg` and the process table the package reads
#: (`/proc`, or `ps`) are POSIX facilities, so on Windows these arms are
#: reported as not run; the arm on the variable runs everywhere.
posix_only = pytest.mark.skipif(
    os.name == "nt",
    reason="NOT RUN, not a pass: process groups, os.killpg and a POSIX "
           "shell stand-in are not available on Windows")

STANDIN = """#!/bin/sh
# A stand-in for a program that starts a child and waits on it.
d="$DEPVERDICT_TEST_STANDIN_DIR"
sleep 120 </dev/null >/dev/null 2>&1 &
echo $! >> "$d/pids"
echo $$ >> "$d/pids"
exec sleep "${DEPVERDICT_TEST_STANDIN_SECONDS:-120}"
"""


def _standin(tmp_path, monkeypatch, seconds=120):
    """The stand-in script and the directory its pids are written to."""
    d = tmp_path / "standin"
    d.mkdir()
    exe = d / "program"
    exe.write_text(STANDIN)
    exe.chmod(0o755)
    monkeypatch.setenv("DEPVERDICT_TEST_STANDIN_DIR", str(d))
    monkeypatch.setenv("DEPVERDICT_TEST_STANDIN_SECONDS", str(seconds))
    return exe, d


def _pids(d):
    f = d / "pids"
    if not f.is_file():
        return []
    return [int(x) for x in f.read_text().split() if x.strip().isdigit()]


def _alive(pid):
    """True while `pid` runs. A zombie has ended and is only unreaped."""
    stat = pathlib.Path(f"/proc/{pid}/stat")
    if pathlib.Path("/proc/self/stat").is_file():
        try:
            s = stat.read_text()
        except OSError:
            return False
        return s[s.rfind(")") + 2:].split()[0] != "Z"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _is_sleep(pid):
    try:
        return b"sleep" in pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def _wait_for_pids(d, n, seconds=30.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if len(_pids(d)) >= n:
            return _pids(d)
        time.sleep(0.1)
    return _pids(d)


def _survivors(d, seconds=10.0):
    """The stand-in's pids still running after up to `seconds`. Any that
    are left are killed here, after their cmdline is read back."""
    pids = _pids(d)
    end = time.monotonic() + seconds
    left = [p for p in pids if _alive(p)]
    while left and time.monotonic() < end:
        time.sleep(0.1)
        left = [p for p in pids if _alive(p)]
    for p in left:
        if _is_sleep(p):
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return left


def _empty_setup_script(tmp_path):
    s = tmp_path / "setup.sh"
    s.write_text("# an empty setup script\n")
    return s


# ------------------------------------------------------------------ ccp4.run

@posix_only
@pytest.mark.parametrize("route", ["direct", "subshell"])
def test_ccp4_run_at_its_limit_ends_the_program_and_its_child(
        tmp_path, monkeypatch, route):
    from depverdict import ccp4
    exe, d = _standin(tmp_path, monkeypatch)
    monkeypatch.delenv(VARIABLE, raising=False)
    if route == "direct":
        monkeypatch.setattr(ccp4, "setup_script", lambda: None)
        monkeypatch.setattr(ccp4, "already_sourced", lambda: True)
    else:
        setup = _empty_setup_script(tmp_path)
        monkeypatch.setattr(ccp4, "setup_script", lambda: setup)
        monkeypatch.setattr(ccp4, "already_sourced", lambda: False)
    t0 = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            ccp4.run([str(exe)], timeout=3, cwd=str(tmp_path))
        assert time.monotonic() - t0 < 60
        assert len(_pids(d)) == 2, _pids(d)
    finally:
        left = _survivors(d)
    assert left == [], f"still running after the time limit: {left}"


# ---------------------------------------------------------------- phenix.run

@posix_only
@pytest.mark.parametrize("route", ["direct", "subshell"])
def test_phenix_run_at_its_limit_ends_the_program_and_its_child(
        tmp_path, monkeypatch, route):
    from depverdict import phenix
    exe, d = _standin(tmp_path, monkeypatch)
    monkeypatch.delenv(VARIABLE, raising=False)
    if route == "direct":
        monkeypatch.setattr(phenix, "already_sourced", lambda: True)
    else:
        setup = _empty_setup_script(tmp_path)
        monkeypatch.setattr(phenix, "already_sourced", lambda: False)
        monkeypatch.setattr(phenix, "setup_script", lambda: setup)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            phenix.run([str(exe)], timeout=3, cwd=str(tmp_path))
        assert len(_pids(d)) == 2, _pids(d)
    finally:
        left = _survivors(d)
    assert left == [], f"still running after the time limit: {left}"


# ---------------------------------------------------------------- refmac.run

@posix_only
def test_refmac_run_at_the_limit_ends_refmac_and_its_child(
        tmp_path, monkeypatch):
    """The stand-in exits by itself after 20 s, so code that ignores the
    variable returns from the program instead of hanging, and fails here
    on the exception it raises instead of `TimeoutExpired`."""
    from depverdict import ccp4
    from depverdict.refine import refmac
    if not ccp4.root():
        pytest.skip("NOT RUN, not a pass: CCP4 is not installed, and "
                    "refmac.run prepares its restraint library from it")
    exe, d = _standin(tmp_path, monkeypatch, seconds=20)
    subprocess.run([sys.executable, str(HERE / "make_synthetic.py"),
                    str(tmp_path / "in")], check=True, capture_output=True)
    monkeypatch.setattr(refmac, "find_refmac", lambda: str(exe))
    monkeypatch.setenv(VARIABLE, "3")
    t0 = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            refmac.run(str(tmp_path / "in" / "synthetic.cif"),
                       str(tmp_path / "in" / "synthetic.mtz"),
                       str(tmp_path / "out"), ncyc=1,
                       require_ligands_preserved=False)
        took = time.monotonic() - t0
        assert took < 18, f"the call took {took:.1f} s against a 3 s limit"
        assert len(_pids(d)) == 2, _pids(d)
    finally:
        left = _survivors(d)
    assert left == [], f"still running after the time limit: {left}"


# --------------------------------------------- the coverage scan's launcher

def _scan_module():
    spec = importlib.util.spec_from_file_location(
        "_scan_launcher", ROOT / "bench" / "measure_mutation_coverage.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@posix_only
def test_the_scan_kills_a_timed_out_suite_with_what_it_started(
        tmp_path, monkeypatch):
    """A suite that runs past the scan's limit is reported as a timeout,
    and the program the suite started does not outlive it."""
    MC = _scan_module()
    exe, d = _standin(tmp_path, monkeypatch)
    monkeypatch.setattr(MC, "SUITE_TIMEOUT", 3)
    suite = [sys.executable, "-c",
             "import subprocess, sys; subprocess.run([sys.argv[1]])",
             str(exe)]
    try:
        verdict, detail = MC._invoke(suite, str(tmp_path), dict(os.environ),
                                     MC.CANNOT_RUN)
        assert verdict == "timeout", (verdict, detail)
        assert len(_pids(d)) == 2, _pids(d)
    finally:
        left = _survivors(d)
    assert left == [], f"still running after the suite's limit: {left}"


# ----------------------------------- a group kill sent from outside the run

@posix_only
def test_a_group_kill_from_outside_reaches_the_program(tmp_path,
                                                       monkeypatch):
    """A campaign driver starts each run in a session of its own and ends
    it with SIGTERM to the process group, then SIGKILL. The program a run
    started through `ccp4.run` is in that group, so both signals reach it.
    A program in a group of its own would survive them."""
    exe, d = _standin(tmp_path, monkeypatch)
    monkeypatch.delenv(VARIABLE, raising=False)
    code = ("import sys; from depverdict import ccp4; "
            "ccp4.setup_script = lambda: None; "
            "ccp4.already_sourced = lambda: True; "
            "ccp4.run([sys.argv[1]], timeout=300, cwd=sys.argv[2])")
    p = subprocess.Popen([sys.executable, "-s", "-c", code, str(exe),
                          str(tmp_path)], cwd=str(ROOT),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        got = _wait_for_pids(d, 2)
        assert len(got) == 2, f"the stand-in did not start: {got}"
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        left = _survivors(d)
    assert left == [], f"still running after the group was killed: {left}"


# ---------------------------------------------------------- the variable

def test_the_variable_caps_keeps_and_refuses(monkeypatch):
    from depverdict import process_tree as PT
    assert PT.TIME_LIMIT_VARIABLE == VARIABLE
    monkeypatch.delenv(VARIABLE, raising=False)
    assert PT.time_limit(7200) == 7200
    assert PT.time_limit(None) is None
    monkeypatch.setenv(VARIABLE, "600")
    assert PT.time_limit(7200) == 600
    assert PT.time_limit(120) == 120
    assert PT.time_limit(None) == 600
    for bad in ("ten", "0", "-5", "nan", "inf"):
        monkeypatch.setenv(VARIABLE, bad)
        with pytest.raises(ValueError, match=VARIABLE):
            PT.time_limit(7200)


def test_every_suite_pytest_runs_has_a_program_time_limit():
    """Set by tests/conftest.py before any suite is collected, and no
    longer than the coverage scan allows a whole suite."""
    from depverdict import process_tree as PT
    raw = os.environ.get(VARIABLE)
    assert raw, f"{VARIABLE} is not set for this suite"
    assert 0 < PT.time_limit(None) <= _scan_module().SUITE_TIMEOUT
