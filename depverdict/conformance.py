# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Whether a file conforms to PDBx/mmCIF, as the dictionary validator reports.

Conformance is decided by the dictionary validator and not by a table of
requirements held in this package:

    cif-validate --dict mmcif_pdbx.dic --validate-links <file>

The PDBx/mmCIF dictionary is the standard a deposited file is judged
against, and the validator applies it. Nothing here decides what
conforms: this module runs the validator and reports its answer, naming
the validator and the dictionary file that were used. The dictionary is
the copy installed with CCP4 where one is found, so the answer is
relative to the version of that copy.

This is a separate layer from the scientific checks. Whether a file can
be parsed is decided by different evidence from what a structure needs,
so a representation question is kept out of a scientific refusal.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

#: The validator, and the dictionary it is asked against. The validator
#: is looked for on PATH and then under a located CCP4, and its absence
#: is reported as a fact about this machine. The dictionary is taken from
#: the CCP4 `share/libcifpp` directory where present, and is otherwise
#: passed by name for the validator to resolve.
VALIDATOR = "cif-validate"
DICTIONARY = "mmcif_pdbx.dic"


def _find(name: str):
    path = shutil.which(name)
    if path:
        return path
    try:
        from . import ccp4
        cand = ccp4.root() / "bin" / name
        return str(cand) if cand.is_file() else None
    except Exception:                                         # noqa: BLE001
        return None


def _dictionary():
    try:
        from . import ccp4
        cand = ccp4.root() / "share" / "libcifpp" / DICTIONARY
        if cand.is_file():
            return str(cand)
    except Exception:                                         # noqa: BLE001
        pass
    return DICTIONARY


def check(path: str, *, links: bool = True, timeout: int = 300) -> dict:
    """What the dictionary validator says about this file.

    Three outcomes are kept apart. `conforms` is the validator exiting
    0 and printing nothing. `findings` holds each line it printed.
    `could_not_run` means the validator gave no answer, with the reason,
    and is not a pass, so an unchecked file is not reported as a checked
    one.
    """
    out = {"path": str(path), "validator": None, "dictionary": None,
           "conforms": None, "findings": [], "could_not_run": None}
    p = pathlib.Path(path)
    if not p.is_file():
        out["could_not_run"] = "no such file"
        return out
    exe = _find(VALIDATOR)
    if exe is None:
        out["could_not_run"] = (
            f"{VALIDATOR!r} is not on PATH and not under a located "
            f"CCP4, so nothing was checked. This is a claim about this "
            f"machine and not about the file")
        return out
    out["validator"] = exe
    out["dictionary"] = _dictionary()
    args = [exe, "--dict", out["dictionary"]]
    if links:
        args.append("--validate-links")
    args.append(str(p))
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        out["could_not_run"] = f"the validator did not finish in {timeout}s"
        return out
    except OSError as exc:
        out["could_not_run"] = f"the validator could not be run: {exc}"
        return out
    blob = ((r.stdout or "") + (r.stderr or "")).strip()
    out["exit"] = r.returncode
    out["findings"] = [ln for ln in blob.splitlines() if ln.strip()]
    out["conforms"] = (r.returncode == 0 and not out["findings"])
    out["what_this_establishes"] = (
        "that the authority this depositor will be judged against "
        "either objects to the file or does not. It establishes "
        "nothing about whether the MODEL is right, and nothing about "
        "whether a particular program can read it: a program may "
        "refuse a conformant file for reasons of its own, which is a "
        "fact about that program")
    return out


def must_conform(path: str, **kw) -> None:
    """Raise unless the validator says the file conforms.

    For a caller that cannot proceed on an unchecked file. It raises on
    `could_not_run` as well, because an unchecked file is not a
    conformant one.
    """
    r = check(path, **kw)
    if r.get("could_not_run"):
        raise RuntimeError(
            f"{path}: conformance was NOT established: "
            f"{r['could_not_run']}")
    if not r.get("conforms"):
        raise RuntimeError(
            f"{path}: the dictionary validator objects: "
            + "; ".join(r["findings"][:5]))
