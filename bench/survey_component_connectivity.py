#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which components have a heavy-atom graph that is already disconnected.

`entity.atom_connectivity` reports a residue whose modelled atoms fall into
more than one connected piece of the component's own bond graph. The
comparison is made per dictionary piece, because some components are
defined in several pieces and a rule requiring a single piece would report
every complete model of one. This survey lists those components.

Two lists carry them: components whose heavy-atom graph is disconnected as
defined, and components that become disconnected once leaving atoms are
dropped, which is the atom set the rule uses. A component in the first
list is not tested for the second, so the two are disjoint. Components
with one heavy atom, with several heavy atoms and no bond between them,
with no heavy atom, and components that could not be read are each listed
under a key of their own.

The survey is uncapped. Every component in the dictionary copy in use is
read, and the record states how many that was, with the path and the
build date of the copy. The control for the rule reads the lists from this
record, so a dictionary that gains a multi-fragment component is covered
without the control changing.

Usage: ./.venv/bin/python -I bench/survey_component_connectivity.py
Writes bench/component_connectivity.json. Exit 0 the survey ran, 2 no
dictionary could be read, so nothing was established.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from depverdict.checks.entity import (_pieces,                 # noqa: E402
                                    dictionary_fragment)
from depverdict.ligand import ccd as ccdmod                    # noqa: E402

OUT = HERE / "component_connectivity.json"


def main() -> int:
    try:
        ccd = ccdmod.shared()
    except ccdmod.CCDNotFound as e:
        print(f"no Chemical Component Dictionary: {e}")
        print("NOT A PASS: no component was surveyed, so nothing is "
              "established about which of them are multi-fragment.")
        return 2
    codes = ccd.codes()
    t0 = time.time()
    rec = {
        "dictionary": str(ccd.path),
        "dictionary_build_date": ccd.build_date(),
        "components_surveyed": len(codes),
        "capped": False,
        "disconnected_as_defined": [],
        "disconnected_after_dropping_leaving_atoms": [],
        "single_heavy_atom": [],
        "heavy_atoms_and_no_bonds": [],
        "no_heavy_atoms": [],
        "unreadable": [],
    }
    for code in codes:
        try:
            comp = ccd.get(code)
        except Exception as e:                               # noqa: BLE001
            rec["unreadable"].append({"code": code,
                                      "error": f"{type(e).__name__}: {e}"})
            continue
        if comp is None:
            rec["unreadable"].append({"code": code, "error": "no entry"})
            continue
        # As defined: every heavy atom, leaving atoms included.
        allheavy = {a.name.strip() for a in comp.atoms
                    if a.element.upper() not in ("H", "D")}
        adj_all: dict = {n: set() for n in allheavy}
        for b in comp.bonds:
            x, y = b.a.strip(), b.b.strip()
            if x in allheavy and y in allheavy:
                adj_all[x].add(y)
                adj_all[y].add(x)
        if not allheavy:
            rec["no_heavy_atoms"].append(code)
            continue
        if len(allheavy) == 1:
            rec["single_heavy_atom"].append(code)
        elif not any(adj_all[n] for n in allheavy):
            rec["heavy_atoms_and_no_bonds"].append(code)
        if len(_pieces(allheavy, adj_all)) > 1:
            rec["disconnected_as_defined"].append(code)
            continue
        # After dropping leaving atoms, which is the set the rule uses.
        D, adj = dictionary_fragment(comp)
        if D and len(_pieces(D, adj)) > 1:
            rec["disconnected_after_dropping_leaving_atoms"].append(code)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["counts"] = {k: len(v) for k, v in rec.items()
                     if isinstance(v, list)}
    OUT.write_text(json.dumps(rec, indent=1))
    print(f"surveyed {rec['components_surveyed']} components in "
          f"{rec['seconds']} s -> {OUT}")
    for k, v in sorted(rec["counts"].items()):
        print(f"  {k:46s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
