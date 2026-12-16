# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Environment diagnosis and client registration.

A depositor does not need to know how to register an MCP server to use the
checks. These commands report the environment and write the registration,
without an agent harness and without anyone's API credentials.

`doctor` reports what is present and what to do about what is not.
`register`  writes the MCP configuration for whichever clients are installed.
`brief`     emits a ready-to-paste briefing for an assistant the user already has.
"""
from __future__ import annotations
import json, os, pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
SERVER = ROOT / "depverdict" / "server.py"
def _ccp4_bin() -> pathlib.Path | None:
    """Locate the CCP4 `bin` directory.

    The search order is $CCP4, which CCP4's own setup script sets, then
    PATH, then a short list of conventional install locations. The
    directory returned is the first of these that holds `refmac5`.
    """
    import os, shutil
    env = os.environ.get("CCP4")
    if env and (pathlib.Path(env) / "bin" / "refmac5").exists():
        return pathlib.Path(env) / "bin"
    w = shutil.which("refmac5")
    if w:
        return pathlib.Path(w).parent
    for c in ("/opt/xtal/ccp4-9/bin", "/usr/local/ccp4/bin", "/opt/ccp4/bin",
              str(pathlib.Path.home() / "ccp4" / "bin")):
        if (pathlib.Path(c) / "refmac5").exists():
            return pathlib.Path(c)
    return None


CCP4_BIN = _ccp4_bin() or pathlib.Path("/nonexistent")


def _py() -> str:
    return str(VENV_PY) if VENV_PY.exists() else sys.executable


def _has_module(mod: str) -> bool:
    try:
        subprocess.run([_py(), "-c", f"import {mod}"], check=True,
                       capture_output=True, timeout=60)
        return True
    except Exception:
        return False


def _module_version(mod: str) -> str | None:
    """The installed version of a module, or None if it cannot be read.

    The version is reported and not only the presence: "gemmi is
    installed" does not identify the code that produced a number, and a
    measurement whose record names no version cannot be reproduced.
    """
    try:
        r = subprocess.run(
            [_py(), "-c",
             f"import importlib.metadata as m; print(m.version('{mod}'))"],
            check=True, capture_output=True, timeout=60, text=True)
        return r.stdout.strip() or None
    except Exception:
        return None


# Programs the version probe never launches. A probe runs the program, and
# a graphical one opens a window on the desktop when it does. `--doctor` is
# also called from the provenance stamp of every benchmark run, where no
# user is present to close one.
_NEVER_LAUNCH = {"coot", "ccp4mg", "ccp4i", "ccp4i2", "pymol", "chimera",
                 "chimerax", "qtrview", "viewhkl", "ipmosflm"}


# The flag each program answers with a version, where it is not the usual
# one. REFMAC reads a keyword script from standard input and prints its
# banner to -i; given no input it exits at once.
_VERSION_FLAG = {"refmac5": ("-i",), "acedrg": ("--version", "-h")}


def _program_version(path, args=None) -> str | None:
    """A program's own version string, where it gives one without a window.

    Returns None rather than guessing, and None for anything graphical
    rather than launching it. An absent version is visible in a record and
    a wrong one is not.

    The probe runs with no controlling input and with the display variables
    removed, so a program that would otherwise try to open a window fails
    fast instead.
    """
    import os as _os
    import re as _re
    import shutil as _sh
    exe = str(path)
    # The name is compared with and without its extension, because on
    # Windows every executable has one: `coot.exe` and `coot.bat` are
    # matched by the stem, and a program with a dot in its name is still
    # matched by its full name.
    _nm = pathlib.Path(exe)
    if (_nm.name.lower() in _NEVER_LAUNCH
            or _nm.stem.lower() in _NEVER_LAUNCH):
        return None
    if not _sh.which(exe) and not pathlib.Path(exe).exists():
        return None
    if args is None:
        args = _VERSION_FLAG.get(
            _nm.name.lower(),
            _VERSION_FLAG.get(_nm.stem.lower(), ("--version", "-version")))
    env = {k: v for k, v in _os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    for flag in args:
        try:
            r = subprocess.run([exe, flag], capture_output=True, text=True,
                               timeout=30, stdin=subprocess.DEVNULL, env=env)
            text = (r.stdout or "") + (r.stderr or "")
            # The program's own version, not its suite's. refmac5
            # prints both: "### CCP4 9.0.015: Refmac version 5.8.0431 ##"
            # and "CCP4 software suite: library version 9.0". An unscoped
            # search for "version N" would take whichever comes first,
            # so the search is scoped to the program.
            #
            # A program does not necessarily name itself as its
            # executable is named: refmac5's banner says "Refmac". So the
            # scoped pattern is built from the stem with trailing digits
            # optional. The fallback then rejects a version that its own
            # line attributes to a suite or a library rather than to a
            # program.
            _stem = _re.sub(r"\d+$", "", _nm.stem)
            _NOT_THE_PROGRAM = _re.compile(
                r"(suite|librar|collection|package)", _re.I)
            m = None
            if _stem:
                m = _re.search(
                    r"(?:^|\W)" + _re.escape(_stem) +
                    r"\d*\s*(?:\[[^\]]*\])?[\s:]+version[\s:]+"
                    r"([0-9][0-9.\-a-zA-Z]*)", text, _re.I)
            if m is None:
                m = _re.search(
                    r"Program:\s*\S+?;\s*version\s+"
                    r"([0-9][0-9.\-a-zA-Z]*)", text, _re.I)
            if m is None:
                # The unscoped fallback, with every candidate whose own
                # line calls it a suite's or a library's version
                # discarded. If that leaves nothing, None is the answer:
                # the program stated no version of its own.
                for cand in _re.finditer(
                        r"version[\s:]+([0-9][0-9.\-a-zA-Z]*)",
                        text, _re.I):
                    line_start = text.rfind("\n", 0, cand.start()) + 1
                    line = text[line_start:cand.end()]
                    if _NOT_THE_PROGRAM.search(line):
                        continue
                    m = cand
                    break
            if m:
                return m.group(1)
        except Exception:                                   # noqa: BLE001
            continue
    return None


def _find_ccp4() -> pathlib.Path | None:
    return CCP4_BIN if CCP4_BIN.exists() else None


# What each program makes possible. depverdict itself needs none of them: it
# reads files and measures. They are needed to act on a recommendation, so a
# step the machine cannot run is reported as unavailable.
#
# Scope: Phaser solves a structure by molecular replacement and is not part
# of the correction loop, which uses Coot, REFMAC and MolProbity.
CAPABILITIES = {
    "inspect and check": {
        "programs": [], "needs": "nothing beyond Python, gemmi and numpy",
        "why": "reading files, checking annotations, measuring density",
    },
    "re-refine after a change": {
        "ccp4": True,
        "programs": ["refmac5"],
        # Every refinement reads the aligned monomer library
        # (`refine.restraint_library`), so the capability is available
        # only where that library is built and passes its own checks.
        "aligned_library": True,
        "why": "every recommendation ends in a refinement; without it you "
               "cannot test whether a change helped",
    },
    "rebuild or truncate a side chain": {
        "ccp4": True,
        "programs": ["coot"],
        "why": "what you open the map in when part of a side chain is "
               "reported as unsupported, to decide whether to rebuild it, "
               "move it or shorten it",
    },
    "validate locally": {
        "ccp4": True,
        "programs": ["molprobity.molprobity"],
        "why": "geometry and clash scores between rounds, without waiting on a "
               "wwPDB report",
    },
    "solve a structure from scratch": {
        "ccp4": True,
        "programs": ["phaser", "xia2", "dials.version"],
        "why": "data reduction and molecular replacement. OUT OF SCOPE for this "
               "tool, reported only so you know what the machine can do",
    },
    "generate ligand restraints": {
        "ccp4": True,
        "programs": ["acedrg"],
        "why": "a component with no restraint dictionary is refined "
               "unrestrained or dropped, which is the usual way a ligand "
               "disappears from a refined model",
    },
    "refine a ligand covalently linked to the protein": {
        "ccp4": True,
        "programs": ["refmacat", "acedrg"],
        "aligned_library": True,
        "why": "the link is described so that the hydrogen the bond "
               "replaces is not generated; without both, a model "
               "declaring such a link is not refined",
    },
}


def _torsion_library() -> dict:
    """Which torsion distribution is in use, and what else is on this disk.

    Two generations ship in one CCP4 release, the newer inside the
    MolProbity data package and the older with Coot. Both are reported
    beside the one selected, so the generation in use is stated and a
    selection that depended on directory order would be visible.

    A table that describes itself as curated is named as such, because an
    absent cell in a curated table bounds what the library kept rather than
    what it observed.
    """
    try:
        from .geometry import rotamer_lib as RL
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    out: dict = {"candidate_dirs": [str(d) for d in RL._candidate_dirs()],
                 "generations_searched": list(RL.GENERATIONS)}
    try:
        out["in_use"] = RL.table("LEU").provenance()
    except Exception as e:                                  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    in_gen = (out.get("in_use") or {}).get("generation")
    present, unused = [], []
    for d in RL._candidate_dirs():
        for gen in RL.GENERATIONS:
            try:
                n = len(list(d.glob(f"{gen}-*.data")))
            except OSError:
                continue
            if not n:
                continue
            present.append({"generation": gen, "tables": n, "path": str(d)})
            if gen != in_gen:
                unused.append({"generation": gen, "tables": n,
                               "path": str(d)})
    out["present"] = present
    out["present_and_unused"] = unused
    curated = []
    for comp in sorted(RL.TABLE_FOR):
        try:
            t = RL.table(comp)
        except Exception:                                   # noqa: BLE001
            continue
        if t.is_curated:
            curated.append({"component": comp, "library_name": t.name})
    out["curated_tables"] = curated
    out["what_this_bounds"] = (
        "which generation this run scores against, and whether another is "
        "on this disk. It does NOT establish that the generation in use is "
        "the newest the library's authors have published: that is a "
        "question about the world and this reads a directory.")
    return out


def _monomer_library_detail(path) -> dict:
    """The monomer library's size and newest date, not only its path.

    Every restraint Z in the geometry route comes from this library, and
    a bare path records that a directory exists and nothing about which
    copy or how old. The newest modification time among its component
    subdirectories bounds its age in one direction only, the same way the
    CCD's newest component revision does.
    """
    import datetime
    import pathlib as _p
    if not path:
        return {"path": None,
                "note": "not found; REFMAC restraints unavailable"}
    d = _p.Path(path)
    out: dict = {"path": str(d)}
    try:
        subs = [x for x in d.iterdir() if x.is_dir()]
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    cifs = 0
    newest = 0.0
    for sub in subs:
        try:
            for f in sub.glob("*.cif"):
                cifs += 1
                newest = max(newest, f.stat().st_mtime)
        except OSError:
            continue
    out["letter_directories"] = len(subs)
    out["component_files"] = cifs
    out["newest_component_mtime"] = (
        datetime.date.fromtimestamp(newest).isoformat() if newest else None)
    out["what_this_bounds"] = (
        "the copy is no older than its newest component file. It is not a "
        "version: the library carries no version string this reads, and a "
        "component released since that date reads as absent, which is "
        "evidence about this copy first.")
    return out


def _reference_chemistry() -> dict:
    """The CCD, the monomer library and RDKit: what the ligand layer needs.

    Reported separately from the programs because the failure is different.
    Without the CCD, ligand chemistry is not checked, and a report that simply
    omitted those checks would be indistinguishable from one where they passed.
    """
    try:
        from .ligand.ccd import available as ccd_available
        from .ligand.restraints import available as restr_available
        out = ccd_available()
        out.update(restr_available())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    out["ligand_chemistry_checked"] = bool(out.get("ccd_path"))
    # The other two reference datasets are reported like the CCD, with
    # more than a path. Every restraint Z comes from the monomer library
    # and every torsion verdict from the distributions.
    out["torsion_library"] = _torsion_library()
    out["monomer_library_detail"] = _monomer_library_detail(
        out.get("monomer_library"))
    if not out.get("ccd_path"):
        from .ligand.ccd import fetch_command as _fetch_command
        out["how_to_get_the_ccd"] = (
            f"Either source CCP4, which ships it, or run {_fetch_command()} "
            f"to download it from the wwPDB (about 113 MB of public "
            f"reference data; nothing of yours is sent). Or set "
            f"$DEPVERDICT_CCD to a components.cif you already have.")
    out["notes"] = [
        "The CCD (components.cif) is what OneDep validates a deposition "
        "against. Without it, atom names, elements, formal charges and "
        "obsolete codes are UNVERIFIED, which is not the same as correct.",
        "The monomer library is what REFMAC reads. Its coverage answers a "
        "different question: will refinement keep your ligand.",
        "RDKit is optional. It is needed to go from a SMILES to a CCD code, "
        "and without it a SMILES can still be refuted on formula and "
        "heavy-atom count, which is weaker and is labeled as such. It is "
        "also needed for ligand stereochemistry (which stereoisomer a "
        "component is, its hand, the rebuild of an inverted center), which "
        "without it is reported as not assessed.",
    ]
    return out


def _ccp4_env() -> dict:
    """`depverdict.ccp4.describe()`, which answers whether a CCP4 program can
    actually be run from here rather than whether a file exists."""
    try:
        from . import ccp4 as _c
        return _c.describe()
    except Exception as e:
        return {"can_run_ccp4_programs": None,
                "error": f"{type(e).__name__}: {e}",
                "note": "The check did not run, so this is not a statement "
                        "that CCP4 works."}


#: What in this package runs through Phenix, printed beside its line.
PHENIX_USED_BY = (
    "--end-to-end and --fetch-report request the archive's validation "
    "report through it, and the archive-geometry judge reads its "
    "standard-geometry targets")


def _phenix_environment() -> dict:
    """`phenix.describe()`, the package's own locator, with what uses it.
    A locator that raises is reported as unusable with the reason."""
    from . import phenix as _phenix
    try:
        env = dict(_phenix.describe())
    except Exception as exc:                            # noqa: BLE001
        env = {"usable": False,
               "why": f"the locator itself raised: {type(exc).__name__}"}
    env["used_by"] = PHENIX_USED_BY
    return env


def _aligned_library() -> dict:
    """Whether the monomer library every refinement reads can be built and
    verified here (`refine.restraint_library.aligned_library`): CCP4's
    monomer library and its geostd copy located, the 20 amino acid files
    rebuilt, and the built directory passing its own checks. Builds the
    library in the package's cache directory where it is not there yet,
    as the first refinement would. Never raises."""
    try:
        from .refine import restraint_library as _rl
        lib = _rl.aligned_library()
    except Exception as exc:                                  # noqa: BLE001
        return {"usable": False,
                "why": f"{type(exc).__name__}: {exc}"[:400]}
    return {"usable": True, "directory": lib.get("directory"),
            "built_from": lib.get("built_from")}


def doctor_data() -> dict:
    """Environment status as data, so an agent does not have to parse prose."""
    import shutil
    v = sys.version_info
    deps = {m: _has_module(m) for m in ("gemmi", "numpy", "mcp")}
    ccp4 = _find_ccp4()

    def have(prog: str) -> bool:
        """On PATH, or inside an installation that is not on PATH.

        The resolver searches the installation root and `bin` and tries
        the platform's suffixes, so a Windows installation keeping
        `bin/refmac5.exe` is found. It is the same resolver the
        setup-script lookup uses, so the two cannot drift.
        """
        if shutil.which(prog):
            return True
        if not ccp4:
            return False
        # The installation this function already resolved is searched,
        # not a second lookup, so a caller that has replaced the locator
        # is answered for the environment it set up.
        from depverdict import ccp4 as _c
        return _c.find_program(prog, under=ccp4) is not None

    # A program on disk is not a program that can be run. Every capability
    # below but the first is reached by entering the CCP4 suite, and an
    # installation that cannot be entered carries all of those programs and
    # runs none of them. A capability that needs the suite is therefore
    # reported as unreachable where the suite cannot be entered, even with
    # its programs present. The case arises where the suite is entered
    # through a batch file.
    env0 = _ccp4_env()
    ccp4_enterable = env0.get("can_run_ccp4_programs")
    # Asked only where a capability needing it is otherwise available, so
    # a machine without CCP4 does not try to build it.
    _lib = None
    caps = {}
    for name, spec in CAPABILITIES.items():
        missing = [p for p in spec["programs"] if not have(p)]
        blocked = bool(spec.get("ccp4")) and ccp4_enterable is False
        lib_bad = None
        if spec.get("aligned_library") and not missing and not blocked:
            if _lib is None:
                _lib = _aligned_library()
            lib_bad = None if _lib["usable"] else _lib["why"]
        caps[name] = {"available": ((not missing) and not blocked
                                    and lib_bad is None),
                      "missing": missing,
                      # Named separately from `missing`, because "installed
                      # and unreachable" is a different state from "absent"
                      # and the two have different remedies.
                      "unreachable": blocked,
                      "unreachable_reason": (env0.get("cannot_run_reason")
                                             if blocked else None),
                      # The programs are present and the suite can be
                      # entered, and the monomer library refinement reads
                      # cannot be built or verified here: a third state,
                      # with its own remedy.
                      "aligned_library_unusable": lib_bad,
                      "why": spec["why"]}

    required_ok = (v >= (3, 11)) and deps["gemmi"] and deps["numpy"]
    missing_req = [m for m in ("gemmi", "numpy") if not deps[m]]
    missing_opt = [] if deps["mcp"] else ["mcp"]
    can_act = caps["re-refine after a change"]["available"] and \
        caps["rebuild or truncate a side chain"]["available"]

    # Phenix is entered by sourcing its setup script, exactly as CCP4 is,
    # so a usable installation is not on PATH until it is sourced:
    # `shutil.which("phenix.refine")` can be None while `phenix.describe()`
    # reports `usable: True` and `diagnose.archive_geometry.assess` runs
    # through it. `phenix.describe()` is the package's own locator, and
    # the `phenix` field returned below is its answer, with the
    # installation under `phenix_environment` and the PATH test kept
    # beside it as `phenix_on_path`. `server.toolchain()` forwards them.
    phenix_env = _phenix_environment()

    return {
        "ready": required_ok,
        "can_act_on_recommendations": can_act,
        "python": f"{v.major}.{v.minor}.{v.micro}",
        "python_ok": v >= (3, 11),
        "interpreter": _py(),
        "dependencies": deps,
        # The versions, so a record naming this environment names the code.
        # Reported as None where the program gives no readable banner, which
        # is a visible absence rather than a guess.
        "dependency_versions": {m: _module_version(m) for m in deps},
        "program_versions": ({"refmac5": _program_version(ccp4 / "refmac5"),
                              "acedrg": _program_version(ccp4 / "acedrg",
                                                         ("--version", "-h"))}
                             if ccp4 else {}),
        "missing_required": missing_req,
        "missing_optional": missing_opt,
        "install_command": (f"{_py()} -m pip install " + " ".join(missing_req + missing_opt)
                            if (missing_req or missing_opt) else None),
        "ccp4_bin": str(ccp4) if ccp4 else None,
        # Whether a CCP4 program can be run, which is a different question
        # from whether its binary is on disk. refmac5 exits non-zero with
        # "Cannot open environ.def" and acedrg with KeyError 'CBIN' when the
        # CCP4 environment is not set, and neither message names the cause.
        # A capability list built from path existence alone reports those as
        # available.
        "ccp4_environment": _ccp4_env(),
        "aligned_monomer_library": (_lib if _lib is not None else {
            "usable": None,
            "why": ("not asked: no capability that reads it has its "
                    "programs present and the suite enterable")}),
        "capabilities": caps,
        "phenix": bool(phenix_env.get("usable")),
        "phenix_environment": phenix_env,
        "phenix_on_path": bool(shutil.which("phenix.refine")),
        "reference_chemistry": _reference_chemistry(),
        "notes": [
            "depverdict itself needs only Python, gemmi and numpy. It reads and "
            "measures; it never modifies a model.",
            "REFMAC and Coot are what you need to ACT on a recommendation. "
            "Without them the tool can tell you what to do and you cannot do it.",
            "Phaser solves structures; it is not part of the correction loop "
            "and is reported only for completeness.",
        ],
        "register_command": f"claude mcp add depverdict -- {_py()} {SERVER}",
    }


def doctor(as_json: bool = False) -> int:
    """Report what is installed, what is missing, and exactly how to fix it."""
    if as_json:
        import json
        d = doctor_data()
        print(json.dumps(d, indent=2))
        return 0 if d["ready"] else 1
    print("depverdict environment check\n" + "=" * 60)
    ok = True

    v = sys.version_info
    good = v >= (3, 11)
    ok &= good
    print(f"  {'OK ' if good else 'NO '} Python {v.major}.{v.minor}"
          + ("" if good else "   -> 3.11 or newer is required"))

    for mod, why, install in (("gemmi", "reads mmCIF, PDB and MTZ", "gemmi"),
                              ("numpy", "reflection arrays", "numpy"),
                              ("mcp", "only needed for the MCP server", "mcp")):
        present = _has_module(mod)
        if mod != "mcp":
            ok &= present
        ver = _module_version(mod) if present else None
        print(f"  {'OK ' if present else 'NO '} {mod:8} "
              f"{(ver or 'version unreadable') if present else ''}"
              f"{'  ' if present else ''}({why})"
              + ("" if present else f"   -> {_py()} -m pip install {install}"))

    ccp4 = _find_ccp4()
    print(f"  {'OK ' if ccp4 else '-- '} CCP4    "
          + (f"({ccp4})" if ccp4 else
             "(not found; NOT required for depverdict, only for refinement)"))
    if ccp4:
        for t in ("refmac5", "coot", "molprobity.molprobity", "phaser"):
            here = (ccp4 / t).exists()
            ver = _program_version(ccp4 / t) if here else None
            if not here:
                note = ""
            elif ver:
                note = f"  {ver}"
            elif t.lower() in _NEVER_LAUNCH:
                note = "  (version not read: running it opens a window)"
            else:
                note = "  (version unreadable)"
            print(f"        {'yes' if here else 'no '}  {t}{note}")
    env = _ccp4_env()
    can = env.get("can_run_ccp4_programs")
    mark = "OK " if can else ("-- " if can is False else "?? ")
    print(f"  {mark} CCP4 programs can be RUN: "
          + {True: "yes", False: "no", None: "could not be determined"}[can])
    if env.get("setup_script"):
        print(f"        through {env['setup_script']}")
    elif env.get("environment_already_sourced"):
        print("        the environment is already sourced in this shell")
    elif env.get("setup_script_unsourceable"):
        # The platform state is named. The suite is installed and this
        # package has no route into it, which is neither "installed and
        # usable" nor "not installed". A POSIX `source` command is not
        # advised here, because the file it would name does not exist on
        # this machine.
        print(f"        found {env['setup_script_unsourceable']}, which no "
              f"POSIX shell can source")
        print(f"        platform: {env.get('platform')}. Refinement, "
              f"restraint generation and local validation are")
        print("        unavailable; every check that reads files runs "
              "normally. A POSIX environment")
        print("        (WSL, or CCP4 on Linux or macOS), or an adapter for "
              "the batch environment,")
        print("        is what this route needs.")
    elif can is False:
        print("        a binary on disk is not enough: refmac5 fails with "
              "'Cannot open environ.def' and")
        print("        acedrg with KeyError 'CBIN' when the environment is "
              "missing. Source the setup")
        print("        script, for example: source "
              "$CCP4/bin/ccp4.setup-sh")

    _ph = _phenix_environment()
    if _ph.get("usable"):
        print(f"  {'OK '} Phenix {_ph.get('version')} at {_ph.get('root')}"
              f"  ({PHENIX_USED_BY})")
    else:
        print(f"  {'-- '} Phenix  (not usable here: "
              f"{str(_ph.get('why') or 'no reason given')[:160]})")
        print(f"        {PHENIX_USED_BY}; without it those report that "
              f"they could not run.")

    # The reference data is printed in the human-readable report as well
    # as in --json. A verdict that a component is absent from the Chemical
    # Component Dictionary rests on which copy was read: a component
    # released after a bundled snapshot was built reads as absent from it.
    # The copy in use and its currency are therefore printed wherever the
    # environment is reported.
    rc = _reference_chemistry()
    print("\n  reference chemistry:")
    if rc.get("error"):
        print(f"    NO   reference chemistry unavailable: {rc['error']}")
    elif not rc.get("ccd_path"):
        print("    NO   Chemical Component Dictionary NOT FOUND. Ligand "
              "chemistry is UNVERIFIED,")
        print("         which is not the same as correct.")
        if rc.get("how_to_get_the_ccd"):
            print(f"         {rc['how_to_get_the_ccd']}")
    else:
        rev = rc.get("ccd_newest_revision")
        _ccd_flag = ("!! " if rc.get("ccd_selection_warning")
                     or rc.get("ccd_staleness_warning") else "OK ")
        print(f"    {_ccd_flag}  CCD      {rc['ccd_path']}")
        print(f"         {rc.get('ccd_components')} components; "
              + (f"nothing in it was revised after {rev}"
                 if rev else "no component revision date could be read"))
        for c in rc.get("ccd_candidates", []):
            if not c.get("chosen"):
                print(f"         unused copy: {c.get('components')} "
                      f"components, newest {c.get('newest_revision') or '?'}"
                      f"  {c.get('path')}")
        if rc.get("ccd_selection_warning"):
            print(f"    !!   {rc['ccd_selection_warning']}")
        if rc.get("ccd_staleness_warning"):
            print(f"    !!   {rc['ccd_staleness_warning']}")
        print("         The date is the newest component revision IN the "
              "file, so the copy is no older")
        print("         than it. It is not a guarantee of completeness: a "
              "component released since")
        print("         then reads as absent, and an absence is evidence "
              "about this file first.")
    # geostd is reported because the esd it supplies is the denominator
    # of every geometry Z-score, and a machine carrying both CCP4 and
    # Phenix carries two copies that disagree on it. Which copy the judge
    # uses is decided and documented where the judge is defined; the copy
    # that answered is printed here.
    try:
        from .geometry import geostd as _gs
        _g = _gs.report()
    except Exception as _exc:                                 # noqa: BLE001
        _g = {"found": [], "n": 0, "multiple": False, "usable": False,
              "error": str(_exc)}
    if _g.get("error"):
        print(f"    --   geostd   could not be inspected: {_g['error']}")
    elif not _g["found"]:
        # Not a pass: with no geostd the archive-geometry arm cannot
        # run, which is a different statement from it running against a
        # known library.
        print("    --   geostd   none found, so the archive-geometry "
              "comparison cannot run")
    else:
        _first = _g["found"][0]
        print(f"    OK   geostd   {_first['path']}")
        print(f"         {_first['components']} component file(s); this is "
              f"the copy the archive-geometry judge will use")
        for _other in _g["found"][1:]:
            print(f"         also installed: {_other['components']} "
                  f"components  {_other['path']}")
        if _g["multiple"]:
            print("    !!   more than one geostd is installed and they do "
                  "not agree. Over the components they share, the two "
                  "copies here differ on bond distance or its esd for "
                  "about a thousand and on angle value or esd for several "
                  "hundred. The esd is the denominator of a geometry "
                  "sigma, so a verdict computed against one is not "
                  "interchangeable with the same verdict against the "
                  "other. Quote the copy above when reporting a geometry "
                  "Z-score.")

    mon = rc.get("monomer_library")
    md = rc.get("monomer_library_detail") or {}
    print(f"    {'OK ' if mon else '-- '}  monomer library  "
          f"{mon or 'not found; REFMAC restraints unavailable'}")
    if mon and rc.get("monomer_library_selected_as"):
        print(f"         chosen as {rc['monomer_library_selected_as']}")
    if mon:
        if md.get("error"):
            print(f"         could not be read: {md['error']}")
        else:
            print(f"         {md.get('component_files')} component file(s) "
                  f"in {md.get('letter_directories')} directories; newest "
                  f"{md.get('newest_component_mtime') or 'unknown'}")
            # The library's own stated version is printed where it has
            # one. `mon_lib_list.cif` carries both a version and an
            # update date, and a stated version is stronger provenance
            # than an mtime: a file copied forward keeps its version and
            # loses its date.
            from .geometry import library as _lib
            _c = _lib.chosen() or {}
            if _c.get("version"):
                print(f"         states version {_c['version']}, updated "
                      f"{_c.get('update') or 'date not stated'}, read from "
                      f"{_c.get('list_file') or 'its list file'}")
                print("         That is the library's own statement. The "
                      "date above is a filesystem")
                print("         mtime and is weaker: copying a file "
                      "forward changes it.")
            else:
                print(f"         states no version: "
                      f"{_c.get('version_absent_because') or 'not stated'}")
                print("         The date above is the newest component "
                      "file in the copy, so the copy")
                print("         is no older than that, and a component "
                      "released since reads as absent.")
    # The condition a coordinate edit is measured against. The thresholds
    # are printed here so that a user can read the values in force.
    from .geometry import evidence as _ev
    print(f"    OK   density condition on an edit  only "
          f"{'/'.join(_ev.AUTOMATIC)} permits an automatic move")
    print(f"         ordered >= {_ev.ORDERED} sigma, weak < {_ev.WEAK}, "
          f"difference density contradicts at <= {_ev.NEGATIVE}, "
          f"largest automatic fall {_ev.MAX_FALL_SIGMA:.2f}")
    print(f"         outcomes: {_ev.SUPPORTED}, {_ev.NEEDS_REVIEW}, "
          f"{_ev.NOT_SUPPORTED}, {_ev.UNASSESSED}. A run with no map must "
          f"declare itself geometry-only.")

    tl = rc.get("torsion_library") or {}
    iu = tl.get("in_use") or {}
    if tl.get("error") and not iu:
        print(f"    --   torsion distributions  unavailable: {tl['error']}")
    else:
        print(f"    OK   torsion distributions  {iu.get('path')}")
        print(f"         generation {iu.get('generation')}, "
              f"{iu.get('cells')} cells, {iu.get('library_name')!r}, "
              f"digest {iu.get('sha256_16')}")
        for u in tl.get("present_and_unused", []):
            print(f"         present and UNUSED: generation "
                  f"{u['generation']}, {u['tables']} table(s)  {u['path']}")
        cur = tl.get("curated_tables") or []
        if cur:
            print(f"         {len(cur)} table(s) describe themselves as "
                  f"curated: "
                  + ", ".join(f"{c['component']} ({c['library_name']})"
                              for c in cur))
            print("         An absent cell in a curated table bounds what "
                  "the library KEPT, not what it observed.")

    print("\n  what you can DO with what is installed:")
    for name, c in doctor_data()["capabilities"].items():
        mark = "yes" if c["available"] else "NO "
        if c["missing"]:
            note = f"   (missing: {', '.join(c['missing'])})"
        elif c.get("unreachable"):
            # The program is present. Saying "missing" here would send a
            # reader to install something they already have.
            note = "   (installed, and the suite cannot be entered here)"
        elif c.get("aligned_library_unusable"):
            note = ("   (installed, and the monomer library refinement "
                    "reads cannot be built or verified here: "
                    + str(c["aligned_library_unusable"])[:200] + ")")
        else:
            note = ""
        print(f"    {mark}  {name}{note}")

    print("\n" + "=" * 60)
    if ok:
        print("Ready. Try:")
        bindir = pathlib.Path(_py()).parent
        print(f"  {bindir / 'depverdict'} YOUR_MODEL.cif --sf YOUR_DATA.mtz")
        print(f"  {bindir / 'depverdict'} --register      # connect to an AI assistant")
    else:
        print("Install the items marked NO above, then re-run this check.")
    return 0 if ok else 1


CLIENTS = {
    "Claude Code": None,     # registered by command, not by file
    "Claude Desktop": [
        pathlib.Path.home() / "Library/Application Support/Claude/claude_desktop_config.json",
        pathlib.Path(os.environ.get("APPDATA", "/nonexistent")) / "Claude/claude_desktop_config.json",
        pathlib.Path.home() / ".config/Claude/claude_desktop_config.json",
    ],
}


def register(write: bool = False) -> int:
    """Show, or write, the MCP configuration for detected clients."""
    entry = {"command": _py(), "args": [str(SERVER)]}
    print("MCP server registration\n" + "=" * 60)

    if shutil.which("claude"):
        print("\nClaude Code detected. Run:\n")
        print(f"  claude mcp add depverdict -- {_py()} {SERVER}\n")
    else:
        print("\nClaude Code not detected. If you use it:\n")
        print(f"  claude mcp add depverdict -- {_py()} {SERVER}\n")

    found = [p for p in CLIENTS["Claude Desktop"] if p.parent.exists()]
    if found:
        cfg_path = found[0]
        print(f"Claude Desktop config: {cfg_path}")
        if write:
            cfg = {}
            if cfg_path.exists():
                try:
                    cfg = json.loads(cfg_path.read_text())
                except Exception:
                    print("  existing config is not valid JSON; not overwriting")
                    return 1
            cfg.setdefault("mcpServers", {})["depverdict"] = entry
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(cfg, indent=2))
            print("  written. Restart Claude Desktop.")
        else:
            print("  add this to its mcpServers, or re-run with --write:\n")
            print("    " + json.dumps({"depverdict": entry}, indent=4).replace("\n", "\n    "))
    else:
        print("\nFor any other MCP client, use:\n")
        print("  " + json.dumps({"mcpServers": {"depverdict": entry}}, indent=2))

    print("\n" + "=" * 60)
    print("No API key is needed here. depverdict never sees your credentials;\n"
          "your MCP client handles that itself. The only transfers it makes are\n"
          "--fetch-report and --end-to-end (fetch_validation_report and\n"
          "end_to_end on the server), refused without consent.")
    return 0


def brief(model: str = "", sf: str = "", notes: str = "") -> int:
    """Emit a briefing to paste into any assistant.

    For someone who has an assistant but no MCP client, or who simply wants to
    ask a question without wiring anything up. Carries the rules plus the current
    state of their files, and no credentials are involved.
    """
    inst = (ROOT / "INSTRUCTIONS.md")
    print("Paste everything below into your assistant.\n")
    print("-" * 70)
    print("I am preparing a crystal structure for deposition in the PDB.")
    print("Follow these rules. They are measured, not preferences.\n")
    print(inst.read_text() if inst.exists() else "(INSTRUCTIONS.md not found)")
    if model:
        from .run import run
        from .report import text
        r = run(model, sf, [n for n in notes.split(",") if n])
        print("\n\nHere is the current state of my files:\n")
        print(text(r, verbose=True))
    print("-" * 70)
    print("\nAsk it what to address first, and why. Remember that it will "
          "sometimes be\nconfidently wrong: check any structural claim against "
          "the map or the\nexperimental record before acting on it.")
    return 0
