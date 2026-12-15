#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every file the refinement wrapper writes goes through the destination
check, and an integrity failure is terminal.

`refine/refmac.py` resolves each of its output names through
`safety.safe_destination` before anything is written. An approved output
directory does not make a pre-existing file inside it safe, because that
file may be a hard link or a symlink to a registered input. With
`outputs/refmac_keywords.txt` hard-linked to `inputs/restraints.cif`, a
wrapper that joined the directory to the name and wrote would overwrite the
restraint dictionary while writing its keywords, before the external
program ran. An integrity record made afterwards does not undo that, so the
write is refused and the command exits non-zero.

The guarantee is package-wide, and a control over one writer does not
establish it for another. `tests/test_input_overwrite.py` covers the ligand
editor. This control covers the refinement wrapper one destination at a
time: each name in `WRITES` is made, in turn, an alias of a registered
input. Not exercised here: `refined.pdb`, `refined.tls` and
`reflections_from_mmcif.mtz`, which the wrapper resolves through the same
function.

The external program is not run. `find_refmac` and `ccp4.run` are replaced,
so what is exercised is the wrapper's own writes and its refusal, which
come before any external process.

Two cases need CCP4 all the same: the ordinary run and the damaged input
let the wrapper reach the point where it builds the aligned monomer
library (`refine.restraint_library`) from the installed CCP4's monomer
library and geostd copy. Where those cannot be located, as on a machine
without CCP4, the two cases are reported NOT RUN with the reason and the
control exits 2; every other case still runs, and a failure among them
still exits 1. A library that is located and cannot be built is not
treated as absent: the cases run and report what happened.

Exit status: 0 every control passed, 1 one or more failed, 2 every control
that ran passed and at least one could not run.

Run: ./.venv/bin/python -I tests/test_refine_writes_are_guarded.py
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import tempfile
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: The synthetic model and reflection file are used rather than stubs. A
#: stub reflection file fails in `_ensure_mtz` before any write happens,
#: and the input would then be unchanged only because nothing ran.
MODEL_FIXTURE = ROOT / "tests" / "synthetic" / "synthetic.cif"
MTZ_FIXTURE = ROOT / "tests" / "synthetic" / "synthetic.mtz"

from depverdict import ccp4                                   # noqa: E402
from depverdict.refine import refmac                          # noqa: E402
from depverdict.refine import restraint_library               # noqa: E402
from depverdict.safety import (ReadOnlyGuard, UnsafeDestination,  # noqa: E402
                            InputCorrupted)

#: The output names exercised here, as `refmac.run` resolves them. The
#: tuple is held in this file, so a name added to the module is added here
#: as well.
WRITES = ("refined.mmcif", "refined.mtz", "refmac_keywords.txt",
          "refmac.log")

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class _Proc:
    returncode = 0
    stdout = "stub refmac, no external process was run\n"
    stderr = ""


def _fake_ccp4_run(argv, input=None, timeout=None, cwd=None,
                   extra_env=None):
    """Write the nominal outputs the way a real run would, then return.

    The log states the two lines a real one does that the wrapper reads
    after the run: the monomer library the program was given (the
    `CLIBD_MON` the wrapper passed) and the matrix weight an AUTO run
    reached."""
    arg = {argv[i]: argv[i + 1] for i in range(1, len(argv) - 1, 2)}
    xyz = pathlib.Path(arg["XYZOUT"])
    hkl = pathlib.Path(arg["HKLOUT"])
    xyz.write_text(pathlib.Path(arg["XYZIN"]).read_text())
    hkl.write_bytes(pathlib.Path(arg["HKLIN"]).read_bytes())
    p = _Proc()
    p.stdout = (_Proc.stdout
                + f"  Dictionary files for restraints : "
                  f"{(extra_env or {}).get('CLIBD_MON', '')}mon*cif\n"
                + " Weight matrix    1.00000000E-01\n")
    return p, "stub"


def one_case(tmp: pathlib.Path, alias: str) -> None:
    """Hard-link one output name to a registered input and run the wrapper.

    `alias` is the output name that is made an alias of the restraint
    dictionary. The wrapper refuses, and the input is byte for byte what
    it was.
    """
    ins = tmp / "inputs"
    outs = tmp / "outputs"
    ins.mkdir(parents=True)
    outs.mkdir(parents=True)
    model = ins / "model.cif"
    data = ins / "data.mtz"
    restraints = ins / "restraints.cif"
    model.write_bytes(MODEL_FIXTURE.read_bytes())
    data.write_bytes(MTZ_FIXTURE.read_bytes())
    restraints.write_text("data_comp_list\n# the registered restraint input\n")
    before = sha(restraints)

    try:
        os.link(restraints, outs / alias)
    except OSError as exc:
        check(f"{alias}: the hard link could be made", False, str(exc))
        return

    guard = ReadOnlyGuard()
    refused = None
    try:
        with patch.object(refmac, "find_refmac", return_value="refmac5"), \
             patch.object(ccp4, "run", _fake_ccp4_run):
            refmac.run(str(model), str(data), str(outs), guard=guard,
                       libin=str(restraints),
                       require_ligands_preserved=False)
    except UnsafeDestination as exc:
        refused = exc
    except Exception as exc:                                # noqa: BLE001
        refused = exc
    after = sha(restraints) if restraints.exists() else "ABSENT"
    check(f"{alias}: the registered input is unchanged", after == before,
          f"digest {before[:12]} -> {after[:12]}")
    check(f"{alias}: the wrapper refused rather than writing",
          isinstance(refused, UnsafeDestination),
          f"raised {type(refused).__name__ if refused else 'nothing'}")


def accepting_case(tmp: pathlib.Path) -> None:
    """The negative control. An ordinary run still completes.

    With no alias in the output directory the wrapper writes its files,
    which shows that the refusal does not fire on every run.
    """
    ins = tmp / "ok_inputs"
    outs = tmp / "ok_outputs"
    ins.mkdir(parents=True)
    outs.mkdir(parents=True)
    model = ins / "model.cif"
    data = ins / "data.mtz"
    model.write_bytes(MODEL_FIXTURE.read_bytes())
    data.write_bytes(MTZ_FIXTURE.read_bytes())
    guard = ReadOnlyGuard()
    try:
        with patch.object(refmac, "find_refmac", return_value="refmac5"), \
             patch.object(ccp4, "run", _fake_ccp4_run):
            refmac.run(str(model), str(data), str(outs), guard=guard,
                       require_ligands_preserved=False)
        ok, why = True, ""
    except Exception as exc:                                # noqa: BLE001
        ok, why = False, f"{type(exc).__name__}: {exc}"
    check("an ordinary run with no alias still completes", ok, why)
    for name in ("refined.mmcif", "refmac_keywords.txt", "refmac.log"):
        check(f"an ordinary run still writes {name}",
              (outs / name).exists(), "absent")


def external_corruption_case(tmp: pathlib.Path) -> None:
    """The external program damages a registered input.

    The destination check covers the names this package resolves, and not
    what refmac5 does with a name once it has it. A wrapper that recorded
    the damage and returned normally would let a caller use outputs
    computed from a file that is no longer the registered one, so the
    damage raises `InputCorrupted` with the integrity record attached. The
    stub stands in for the program and writes over the restraint
    dictionary.
    """
    ins = tmp / "inputs"
    outs = tmp / "outputs"
    ins.mkdir(parents=True)
    outs.mkdir(parents=True)
    model = ins / "model.cif"
    data = ins / "data.mtz"
    restraints = ins / "restraints.cif"
    model.write_bytes(MODEL_FIXTURE.read_bytes())
    data.write_bytes(MTZ_FIXTURE.read_bytes())
    restraints.write_text("data_comp_list\n# the registered restraint input\n")

    def _hostile(argv, input=None, timeout=None, **kw):
        proc, how = _fake_ccp4_run(argv, input=input, timeout=timeout, **kw)
        restraints.write_text("data_comp_list\n# damaged by the stub\n")
        return proc, how

    raised = None
    try:
        with patch.object(refmac, "find_refmac", return_value="refmac5"), \
             patch.object(ccp4, "run", _hostile):
            refmac.run(str(model), str(data), str(outs),
                       libin=str(restraints),
                       require_ligands_preserved=False)
    except InputCorrupted as exc:
        raised = exc
    except Exception as exc:                                # noqa: BLE001
        raised = exc
    check("an input damaged by the external program is terminal",
          isinstance(raised, InputCorrupted),
          f"raised {type(raised).__name__ if raised else 'nothing'}")
    if isinstance(raised, InputCorrupted):
        check("the integrity record travels on the refusal",
              raised.record.get("intact") is False
              and len(raised.record.get("changed", [])) == 1,
              repr(raised.record)[:120])


def cli_case(tmp: pathlib.Path) -> None:
    """The exit status is the control, because a shell or an agent reads it.

    A command that recorded a refused write and still exited 0 would let
    every caller that chains on success carry on.
    """
    import subprocess
    ins = tmp / "inputs"
    outs = tmp / "outputs"
    ins.mkdir(parents=True)
    outs.mkdir(parents=True)
    model = ins / "model.cif"
    data = ins / "data.mtz"
    restraints = ins / "restraints.cif"
    model.write_bytes(MODEL_FIXTURE.read_bytes())
    data.write_bytes(MTZ_FIXTURE.read_bytes())
    restraints.write_text("data_comp_list\n# the registered restraint input\n")
    before = sha(restraints)
    try:
        os.link(restraints, outs / "refmac_keywords.txt")
    except OSError as exc:
        check("CLI: the hard link could be made", False, str(exc))
        return
    r = subprocess.run(
        [sys.executable, "-I", "-m", "depverdict.cli", str(model),
         "--sf", str(data), "--refine", "--out-dir", str(outs),
         "--libin", str(restraints)],
        cwd=str(ROOT), capture_output=True, text=True)
    check("CLI: a refused write does not exit 0", r.returncode != 0,
          f"exit {r.returncode}")
    after = sha(restraints) if restraints.exists() else "ABSENT"
    check("CLI: the registered input is unchanged", after == before,
          f"digest {before[:12]} -> {after[:12]}")


def library_unavailable() -> str | None:
    """Why CCP4's monomer library cannot be located here, or None.

    Only `LibraryUnavailable` from locating the sources counts as absent.
    Anything that goes wrong after the sources are found is left to the
    cases, which report it as a failure.
    """
    try:
        restraint_library.sources()
    except restraint_library.LibraryUnavailable as exc:
        return str(exc)
    return None


#: The cases that reach the aligned library build, by the name each
#: reports under.
NEEDS_THE_LIBRARY = (
    ("an ordinary run with no alias still completes", accepting_case, "ok"),
    ("an input damaged by the external program is terminal",
     external_corruption_case, "hostile"),
)


def main() -> int:
    if not WRITES:
        print("no destination names to check. NOT A PASS.")
        return 2
    for f in (MODEL_FIXTURE, MTZ_FIXTURE):
        if not f.exists():
            print(f"{f} is absent, so nothing was exercised. NOT A PASS.")
            return 2
    absent = library_unavailable()
    not_run = []
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        for i, alias in enumerate(WRITES):
            one_case(root / f"case{i}", alias)
        for name, case, sub in NEEDS_THE_LIBRARY:
            if absent is None:
                case(root / sub)
            else:
                not_run.append(name)
                print(f"  NOT RUN  {name}: {absent}")
        cli_case(root / "cli")
    bad = [n for n, ok, _ in results if not ok]
    print(f"\n  {len(results) - len(bad)} of {len(results)} control(s) passed"
          + (f", {len(not_run)} case(s) not run" if not_run else ""))
    if bad:
        print(f"  FAILED: {', '.join(bad)}")
        return 1
    if not_run:
        print(f"  NOT A PASS: {len(not_run)} case(s) could not run here, "
              f"because the refinement wrapper builds its monomer library "
              f"from CCP4's and {absent}. Every case that ran passed.")
        return 2
    print("  every file the refinement wrapper writes is refused when it "
          "aliases a registered input, and an ordinary run is unaffected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
