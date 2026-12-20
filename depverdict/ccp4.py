# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Running a CCP4 program, in the environment CCP4 expects.

CCP4 programs read about thirty environment variables, set by CCP4's own
setup script. Which of them a given program needs is not predictable and
changes between releases:

* `acedrg` is a shell script that execs `ccp4-python`. With only `CCP4` and
  `PATH` set it stops at `KeyError: 'CBIN'`, raised inside acedrg.
* `refmac5` is a binary that reads `environ.def` through `$CINCL`. Without
  that variable it fails with `refmac5: Cannot open environ.def`, a message
  that names neither CCP4 nor the variable.

The variable list is therefore not reproduced here. The setup script is
sourced in a subshell, the way CCP4 is designed to be entered, and the
program runs inside it. If no setup script is found, the program is run
directly with the existing environment, and the caller is told which route
was taken so that a failure can be attributed.
"""
from __future__ import annotations

import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile

from . import process_tree


def root() -> pathlib.Path | None:
    """The CCP4 installation, found without assuming where it was installed."""
    env = os.environ.get("CCP4")
    if env and (pathlib.Path(env) / "bin").is_dir():
        return pathlib.Path(env)
    for prog in ("refmac5", "acedrg", "ccp4-python"):
        w = shutil.which(prog)
        if w:
            return pathlib.Path(w).parent.parent
    for c in _candidates():
        q = pathlib.Path(c)
        if (q / "bin").is_dir():
            return q
    return None


def _candidates() -> list:
    """Where a CCP4 installation sits, by platform.

    $CCP4 is the route the suite itself sets and takes precedence on every
    platform. The rest are the conventional install locations, which differ:
    a Linux site puts it under /opt or /usr/local, a macOS installer puts it
    in /Applications, and the Windows installer puts it at the drive root.
    The macOS and Windows locations are listed only on those platforms, so
    that it is clear which platform each belongs to, and the POSIX locations
    are listed on all of them. A path that does not exist costs one stat
    call.
    """
    import os
    import sys
    out = []
    env = os.environ.get("CCP4")
    if env:
        out.append(env)
    home = pathlib.Path.home()
    if sys.platform == "darwin":
        out += [f"/Applications/ccp4-{v}" for v in ("9", "8", "")]
        out += [f"/Applications/CCP4-{v}" for v in ("9", "8")]
        out += [str(home / "Applications" / "ccp4-9")]
    elif sys.platform.startswith("win"):
        out += [rf"C:\CCP4-{v}" for v in ("9", "8")]
        out += [rf"C:\Program Files\CCP4-{v}" for v in ("9", "8")]
    out += ["/opt/xtal/ccp4-9", "/usr/local/ccp4", "/opt/ccp4"]
    out.append(str(home / "ccp4"))
    return out


#: Sourceable in a POSIX shell, the route by which `run()` enters the suite.
POSIX_SETUP_NAMES = ("ccp4.setup-sh", "ccp4.setup", "ccp4.setup-bash")

#: The Windows suite's equivalent. It is found and reported so that the
#: caller learns an installation is present and unreachable, a different
#: state from no installation at all. `setup_script()` does not return
#: it, because no POSIX shell can source it and the only consumer of that
#: return value sources it.
BATCH_SETUP_NAMES = ("ccp4.setup.bat", "ccp4.setup-bat")


#: Where a CCP4 installation keeps the things this package looks for.
#: The root comes first because a Windows installation puts
#: `ccp4.setup.bat` there, where a search of `bin` alone would not find
#: it.
SEARCH_DIRS = ("", "bin")

#: Extensions a program carries on Windows. An empty string first, so
#: a POSIX name is tried unchanged before any suffix is added.
PROGRAM_SUFFIXES = ("", ".exe", ".bat", ".cmd")


def _find(r: pathlib.Path, names, suffixes=("",)) -> pathlib.Path | None:
    """The first of `names` found under `r`, searching SEARCH_DIRS.

    Every lookup in this module goes through this function, so all of
    them search the same directories.
    """
    for sub in SEARCH_DIRS:
        base = r / sub if sub else r
        for cand in names:
            for suf in suffixes:
                q = base / (cand + suf)
                if q.is_file():
                    return q
    return None


def _first_in_bin(r: pathlib.Path, names) -> pathlib.Path | None:
    """`_find` with no suffixes: the installation root, then `bin`."""
    return _find(r, names)


def find_program(name: str, under: pathlib.Path | None = None):
    """A CCP4 program by name, with the platform's suffixes tried.

    `shutil.which` finds a program on PATH. This finds one inside an
    installation that has not been sourced, the case `--doctor` reports
    on.

    `under` is the installation to search. A caller that has already
    resolved one passes it, so that the program is looked for in the
    installation the caller resolved and not in one found by a second,
    independent call to `root()`.
    """
    r = under if under is not None else root()
    return None if r is None else _find(r, (name,), PROGRAM_SUFFIXES)


def setup_script() -> pathlib.Path | None:
    """The setup script this package can source, or None.

    None is returned for a batch-only installation, because nothing in it
    can be sourced from a POSIX shell. `unsourceable_setup_script()`
    reports what was found instead.
    """
    r = root()
    return None if r is None else _first_in_bin(r, POSIX_SETUP_NAMES)


def unsourceable_setup_script() -> pathlib.Path | None:
    """A setup script that exists and cannot be sourced from here."""
    r = root()
    if r is None or _first_in_bin(r, POSIX_SETUP_NAMES) is not None:
        return None
    return _first_in_bin(r, BATCH_SETUP_NAMES)


def already_sourced() -> bool:
    """Whether `CCP4` and `CINCL` are both set.

    `CINCL` is set by the setup script and is what refmac5 needs.
    """
    return bool(os.environ.get("CCP4") and os.environ.get("CINCL"))


def run(argv: list, input: str | None = None, timeout: int = 7200,
        cwd: str | None = None, extra_env: dict | None = None) -> tuple:
    """Run a CCP4 program. Returns (CompletedProcess, how).

    `how` is "subshell" when the setup script was sourced and "direct" when
    it was not, so that a failure can be attributed. `Ccp4NotEnterable` is
    raised when the installation offers only a batch setup script and the
    environment is not already set.

    At `timeout`, capped by `$DEPVERDICT_PROGRAM_TIME_LIMIT` where that is
    set, the program and every process it started are ended
    (`depverdict.process_tree`), and `subprocess.TimeoutExpired` is raised.
    refmacat, for one, is a Python wrapper that runs refmac5 as its child,
    and ending the wrapper alone would leave refmac5 running.
    """
    env = dict(os.environ)
    # One thread unless the caller says otherwise, so that a result does
    # not depend on the load on the machine.
    #
    # Measured on one local refinement: four runs alone from
    # byte-identical keyword files give the identical model, and one run
    # of the same configuration alongside other CCP4 work gives a
    # MolProbity clashscore a third of a unit higher with R-free differing
    # in the fourth decimal. A clashscore counts contacts past a 0.4 Angstrom overlap, so
    # a coordinate difference too small to show in R-free moves two or
    # three of them across the line, and a gate keyed on the clashscore
    # changes its verdict.
    #
    # Pinning the count removes one source of variation: a threaded
    # reduction sums in the order its threads finish. The refmac5 binary
    # carries no OpenMP of its own, and with every program pinned to one
    # thread REFMAC still differs between runs on identical input. On a
    # built chain the variation follows its riding-hydrogen generation
    # (`make hydrogen ALL` differs on every run, `make hydrogen NO` does
    # not); on real input its cause is not established. The pinning
    # costs wall-clock time on a large refinement. A value already set in
    # the environment, or passed in `extra_env`, is kept.
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(_v, "1")
    if extra_env:
        env.update(extra_env)
    # CCP4 programs write scratch to $CCP4_SCR, and REFMAC leaves files
    # there that carry the model's coordinates. CCP4's setup script exports
    # CCP4_SCR=/tmp/$USER unconditionally, a directory shared by every run
    # of that user and readable by the group. A call therefore gets its own
    # directory, mode 0700, inside `cwd` where one is given, unless the
    # caller supplies CCP4_SCR in `extra_env` or `$DEPVERDICT_CCP4_SCR` is
    # set, and a directory the call created is removed when it returns.
    owned_scr = None
    if "CCP4_SCR" not in (extra_env or {}):
        chosen = os.environ.get("DEPVERDICT_CCP4_SCR", "").strip()
        if not chosen:
            base = cwd if cwd and os.path.isdir(cwd) else None
            owned_scr = tempfile.mkdtemp(prefix="depverdict-ccp4scr-",
                                         dir=base)
            chosen = owned_scr
        env["CCP4_SCR"] = chosen
    try:
        return _run_in(argv, input, timeout, cwd, env, extra_env)
    finally:
        if owned_scr:
            shutil.rmtree(owned_scr, ignore_errors=True)


def _run_in(argv, input, timeout, cwd, env, extra_env) -> tuple:
    """`run` after the environment is built: the setup script sourced in
    a subshell, or the program started directly."""
    script = setup_script()
    if script is None and not already_sourced():
        batch = unsourceable_setup_script()
        if batch is not None:
            raise Ccp4NotEnterable(
                f"the CCP4 installation at {root()} is entered through "
                f"{batch.name}, which this package cannot source: it enters "
                f"the suite by sourcing a POSIX setup script, and a batch "
                f"file is not one. Every operation routed through CCP4, "
                f"which is refinement, restraint generation and local "
                f"validation, is unavailable here. The checks that read "
                f"files run normally. A POSIX environment, for example WSL "
                f"or a Linux or macOS installation of CCP4, or an adapter "
                f"that translates the batch environment, is what this needs.")
    if script is not None and not already_sourced():
        cmd = " ".join(shlex.quote(a) for a in argv)
        # The setup script sets variables of its own, CCP4_SCR among them,
        # so what the caller supplied and the call's scratch directory are
        # exported again after it, and the program sees those values.
        again = {k: env[k] for k in sorted(set(extra_env or {})
                                           | {"CCP4_SCR"}) if k in env}
        exports = "".join(f"export {k}={shlex.quote(str(v))} && "
                          for k, v in again.items())
        shell = (f". {shlex.quote(str(script))} >/dev/null 2>&1 && "
                 f"{exports}exec {cmd}")
        return (process_tree.run(["bash", "-c", shell], input=input,
                                 timeout=process_tree.time_limit(timeout),
                                 cwd=cwd, env=env),
                "subshell")
    r = root()
    if r:
        env.setdefault("CCP4", str(r))
        # The platform's own separator: ":" on a POSIX system, ";" on
        # Windows, where a ":" joins the added directory to the first one
        # already on PATH and loses both.
        env["PATH"] = os.pathsep.join(
            [str(r / "bin")] + ([env["PATH"]] if env.get("PATH") else []))
    return (process_tree.run(argv, input=input,
                             timeout=process_tree.time_limit(timeout),
                             cwd=cwd, env=env),
            "direct")


def variable_seen_by_programs(name: str, timeout: int = 120) -> dict:
    """The value `name` has in the environment `run` starts a program in.

    `run` passes the current environment through where the suite's
    environment is already set or there is no setup script, and otherwise
    sources the setup script in a subshell first, which may set `name`
    itself. The value is read the same way: from the environment in the
    first case, and by sourcing the same script and printing the variable
    in the second, so it is the value a program started by `run` reads.

    Returns `value`, `how` and `why`. A value that could not be read is
    None with the reason. Where the installation offers only a batch setup
    script, `run` starts nothing, and that is the reason given.

    `CCP4_SCR` is the exception: `run` sets it per call, so the value is
    `$DEPVERDICT_CCP4_SCR` where that is set and otherwise None with the
    reason.
    """
    if name == "CCP4_SCR":
        # `run` gives each program a scratch directory of its own, so
        # what the setup script exports is not what a program reads.
        chosen = os.environ.get("DEPVERDICT_CCP4_SCR", "").strip()
        if chosen:
            return {"value": chosen,
                    "how": ("$DEPVERDICT_CCP4_SCR, which "
                            "depverdict.ccp4.run gives every program"),
                    "why": None}
        return {"value": None,
                "how": ("depverdict.ccp4.run gives each program its own "
                        "directory"),
                "why": ("CCP4_SCR is set per call: each program gets "
                        "a directory readable only by this user, inside "
                        "its working directory or else the temporary "
                        "directory, removed when it exits, so no single "
                        "value applies")}
    script, sourced = setup_script(), already_sourced()
    if script is None and not sourced:
        batch = unsourceable_setup_script()
        if batch is not None:
            return {"value": None, "how": None,
                    "why": (f"the CCP4 installation is entered through "
                            f"{batch.name}, which this package cannot "
                            f"source, so `run` starts no program here")}
    if script is None or sourced:
        v = os.environ.get(name) or None
        return {"value": v,
                "how": (f"{name} in the environment depverdict.ccp4.run "
                        f"passes through"),
                "why": None if v else (
                    f"{name} is not set in the environment depverdict.ccp4.run "
                    f"passes through")}
    how = (f"{name} after sourcing {script}, as depverdict.ccp4.run does "
           f"before it starts a program")
    try:
        cp = subprocess.run(
            ["bash", "-c", f". {shlex.quote(str(script))} >/dev/null 2>&1 "
                           f"&& printenv {shlex.quote(name)}"],
            capture_output=True, text=True, timeout=timeout,
            env=dict(os.environ))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"value": None, "how": how,
                "why": (f"{script} could not be sourced to read {name}: "
                        f"{type(exc).__name__}: {exc}")}
    v = (cp.stdout or "").strip() if cp.returncode == 0 else ""
    return {"value": v or None, "how": how,
            "why": None if v else (f"sourcing {script} left {name} unset "
                                   f"(exit {cp.returncode})")}


class Ccp4NotEnterable(RuntimeError):
    """A CCP4 installation is present and cannot be entered from here."""
    #: CCP4's environment cannot be entered, so no CCP4 program runs
    #: (`depverdict.refusal`).
    scope = "ENVIRONMENT"


def describe() -> dict:
    """For --doctor: whether a CCP4 program can be run from here.

    `can_run_ccp4_programs` is about entering the suite, not about finding
    it. A batch-only installation is found, is reported, and is False here,
    because the programs in it cannot be reached by sourcing a POSIX script
    and that is the only route this package has.
    """
    import sys
    r, s = root(), setup_script()
    batch = unsourceable_setup_script()
    can = bool(s or already_sourced())
    return {
        "platform": sys.platform,
        "ccp4_root": str(r) if r else None,
        "setup_script": str(s) if s else None,
        "setup_script_unsourceable": str(batch) if batch else None,
        "environment_already_sourced": already_sourced(),
        "can_run_ccp4_programs": can,
        "cannot_run_reason": (
            None if can else
            (f"the installation is entered through {batch.name}, which no "
             f"POSIX shell can source. Refinement, restraint generation and "
             f"local validation are unavailable; the checks that read files "
             f"run normally" if batch is not None else
             "no CCP4 installation was found" if r is None else
             "an installation was found and no setup script with it")),
        "note": ("CCP4 programs are run through the setup script in a subshell. "
                 "Finding the binary is not enough: refmac5 fails with "
                 "'Cannot open environ.def' and acedrg with KeyError 'CBIN' "
                 "when the environment is missing, and neither message names "
                 "the cause."),
    }
