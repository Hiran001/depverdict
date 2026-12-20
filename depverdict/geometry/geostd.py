# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The geostd restraint libraries installed beside the geometry judge.

The archive-geometry judge runs Phenix's MolProbity with the
conformation-dependent library, and a machine carrying CCP4 as well
carries a second geostd. The two disagree: over the components they
share, they differ on bond distance or its esd for roughly a thousand
and on angle value or esd for several hundred, and one holds many
thousands of components the other does not.

The esd is the denominator of every geometry Z-score, so two libraries
that agree on an ideal value and differ on its esd produce different
sigma for the same coordinates. Which library answered is therefore part
of a geometry verdict's provenance, and it is reported rather than
assumed.

This module does not choose between the copies. The judge's choice is
made, and documented, where the judge runs. Every copy found is listed
with a count of its component files, most components first, and the
report says when more than one is present.
"""
from __future__ import annotations

import os
import pathlib

#: Where a geostd lives inside a distribution, relative to its root.
#: Both CCP4 and Phenix ship it under their own python's site-packages,
#: so the version in the path varies and is globbed rather than listed.
#: On Windows CCP4 9 keeps it under `Python39/Lib/site-packages`, and
#: `Lib/site-packages` is Python's own layout on that platform
#: (`refine.restraint_library.GEOSTD_LAYOUTS`).
_SUFFIXES = ("lib/python*/site-packages/chem_data/geostd",
             "Python3*/Lib/site-packages/chem_data/geostd",
             "Lib/site-packages/chem_data/geostd",
             "lib/site-packages/chem_data/geostd",
             "modules/chem_data/geostd",
             "chem_data/geostd",
             "lib/data/geostd",
             "geostd")


def _count(root: pathlib.Path) -> int:
    """Component files under a geostd root. 0 when it cannot be read."""
    try:
        return sum(1 for _ in root.glob("*/*.cif"))
    except OSError:
        return 0


def _roots() -> list:
    """Every geostd on this machine, the judge's own Phenix root first.

    Searched from that root, from the environment variables the tools
    themselves read, and from three conventional install locations, so a
    copy this package cannot see is one the tools cannot see either.
    """
    seen, out = set(), []
    cands = []
    for var in ("MMTBX_CCP4_MONOMER_LIB", "CLIBD_MON", "PHENIX",
                "LIBTBX_BUILD", "CCP4"):
        v = os.environ.get(var)
        if v:
            cands.append(pathlib.Path(v))
    for extra in ("/opt/xtal/ccp4-9", "/opt/xtal/phenix",
                  "/usr/local/phenix"):
        cands.append(pathlib.Path(extra))
    # The judge's own Phenix root first, because that is the copy that
    # will answer; anything else found is reported beside it.
    try:
        from .. import phenix as _ph
        r = _ph.root()
        if r:
            cands.insert(0, pathlib.Path(r))
    except Exception:                                         # noqa: BLE001
        pass
    for base in cands:
        for suf in _SUFFIXES:
            try:
                for p in sorted(base.glob(suf)):
                    if p.is_dir():
                        rp = p.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            out.append(rp)
            except (OSError, ValueError):
                continue
    return out


def installed() -> list:
    """[{path, components}] for every geostd found, most components first."""
    rows = [{"path": str(r), "components": _count(r)} for r in _roots()]
    return sorted(rows, key=lambda r: -r["components"])


def report() -> dict:
    """The fields the doctor report prints.

    `multiple` is true when more than one copy is installed, in which
    case a geometry sigma depends on which copy answered.
    """
    rows = installed()
    return {
        "found": rows,
        "n": len(rows),
        "multiple": len(rows) > 1,
        # False when no geostd is found, or when the largest copy holds
        # no component file. That is not a pass: with no geostd the
        # archive-geometry arm cannot run, which is a different statement
        # from it running against a known library.
        "usable": bool(rows and rows[0]["components"]),
    }
