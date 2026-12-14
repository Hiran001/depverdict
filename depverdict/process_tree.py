# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Running an external program so that its time limit ends everything it
started.

`subprocess.run` with a timeout kills the process it started and nothing
else. Several of the programs this package runs are wrappers: refmacat is
a Python script that runs refmac5 as a child, a Phenix command is entered
through a shell that sources Phenix's setup script first, and that command
is itself a script. Killing the wrapper leaves its child running,
reparented to the init process, with nothing left that waits for it. A
refinement that hangs then keeps a core busy for as long as the machine
stays up.

`run` here waits the same way and returns the same `CompletedProcess`.
On its time limit, and on any exception while it waits (an interrupt
included), it stops the program and every descendant it has at that
moment, then kills them all, before the exception propagates.

The program stays in the caller's process group. A launcher that ends a
run by signalling the run's process group (a terminal's Ctrl-C, `timeout`,
or `os.killpg`) therefore reaches the program and its descendants as well.
A process group of the program's own would take them out of that
signal's reach.

`time_limit` applies `DEPVERDICT_PROGRAM_TIME_LIMIT`, a number of seconds
that caps the time limit of every CCP4 and Phenix program the package
starts. Unset, each call keeps its own limit.
"""
from __future__ import annotations

import math
import os
import pathlib
import signal
import subprocess

#: The environment variable that caps every program's time limit, in
#: seconds. A test configuration sets it so that a program that hangs in a
#: test ends in minutes rather than hours.
TIME_LIMIT_VARIABLE = "DEPVERDICT_PROGRAM_TIME_LIMIT"


def time_limit(timeout: float | None) -> float | None:
    """`timeout`, capped by `$DEPVERDICT_PROGRAM_TIME_LIMIT` where that is
    set. A value that is not a positive finite number of seconds raises
    ValueError naming the variable, because a cap that is silently not
    applied reads exactly like one that is."""
    raw = os.environ.get(TIME_LIMIT_VARIABLE, "").strip()
    if not raw:
        return timeout
    try:
        cap = float(raw)
    except ValueError:
        cap = float("nan")
    if not (math.isfinite(cap) and cap > 0):
        raise ValueError(
            f"${TIME_LIMIT_VARIABLE} is {raw!r}; it must be a positive "
            f"number of seconds, or unset")
    return cap if timeout is None else min(float(timeout), cap)


def _children() -> dict[int, list[int]]:
    """Every process's children, keyed by parent pid, from /proc where it
    exists and from `ps` otherwise. Empty when neither can be read."""
    kids: dict[int, list[int]] = {}
    proc = pathlib.Path("/proc")
    if (proc / "self" / "stat").is_file():
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                stat = (d / "stat").read_bytes()
            except OSError:
                continue
            # The command name sits in parentheses and may itself contain
            # spaces or a parenthesis, so the fields after it are read from
            # the last closing one: state, then the parent's pid.
            rest = stat[stat.rfind(b")") + 2:].split()
            if len(rest) > 1 and rest[1].isdigit():
                kids.setdefault(int(rest[1]), []).append(int(d.name))
        return kids
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "ppid="],
                             capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return kids
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            kids.setdefault(int(parts[1]), []).append(int(parts[0]))
    return kids


def descendants(pid: int) -> list[int]:
    """The pids of every live descendant of `pid`, nearest first."""
    kids = _children()
    found: list[int] = []
    todo = [pid]
    while todo:
        p = todo.pop(0)
        for c in kids.get(p, ()):
            if c not in found:
                found.append(c)
                todo.append(c)
    return found


def end_tree(pid: int) -> list[int]:
    """Stop `pid` and every descendant, then kill them all.

    Each process is stopped as it is found, so none of them can start
    another while the tree is being read, and the tree is read again until
    nothing new appears. Returns the pids signalled, `pid` first."""
    stop = getattr(signal, "SIGSTOP", None)
    kill = getattr(signal, "SIGKILL", signal.SIGTERM)
    seen: list[int] = []
    for _ in range(64):
        new = [p for p in [pid, *descendants(pid)] if p not in seen]
        if not new:
            break
        for p in new:
            seen.append(p)
            if stop is not None:
                try:
                    os.kill(p, stop)
                except (ProcessLookupError, PermissionError):
                    pass
    for p in seen:
        try:
            os.kill(p, kill)
        except (ProcessLookupError, PermissionError):
            pass
    return seen


def run(argv: list, *, input: str | None = None,
        timeout: float | None = None, cwd: str | None = None,
        env: dict | None = None) -> subprocess.CompletedProcess:
    """`subprocess.run(argv, input=input, capture_output=True, text=True,
    timeout=timeout, cwd=cwd, env=env)`, except that a time limit or an
    exception while waiting ends the program's whole process tree
    (`end_tree`) rather than the program alone. `subprocess.TimeoutExpired`
    is raised as `subprocess.run` raises it. The time limit is used as
    given; callers apply `time_limit` themselves."""
    with subprocess.Popen(
            argv, stdin=subprocess.PIPE if input is not None else None,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=cwd, env=env) as p:
        try:
            out, err = p.communicate(input, timeout=timeout)
        except BaseException:
            end_tree(p.pid)
            p.wait()
            raise
        return subprocess.CompletedProcess(p.args, p.poll(), out, err)
