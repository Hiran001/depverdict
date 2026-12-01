#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which benchmark entries have a cell where box sampling and cell sampling differ.

The empty-space samplers draw uniformly over the unit cell, in fractional
coordinates (`depverdict.ligand.density.random_cell_position`). A draw of
Cartesian coordinates over the cell's bounding box equals that when the axes
are orthogonal and not otherwise, so a figure computed with bounding-box
sampling holds for an orthogonal cell and can differ for an oblique one.

This script reports the split, oblique against orthogonal, for every entry a
saved benchmark used, so that a reader can see which saved figures depend on
the sampler. It states no verdict about the size of the difference.

A saved record with no per-entry list is reported as such. With no saved
benchmark that has one: NOT A PASS, exit 2.

Run: ./.venv/bin/python -I bench/measure_cell_obliquity.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import gemmi                                                     # noqa: E402

CACHE = ROOT / "bench" / "redo"
SOURCES = {
    "ligand_rscc.json": lambda d: [e["entry"] for e in d["per_entry"]],
    "density_vs_geometry.json": lambda d: [e["entry"] for e in
                                           d.get("per_entry", [])],
}


def cell_of(entry: str):
    p = CACHE / f"{entry.lower()}_final.cif"
    if not p.exists():
        return None
    st = gemmi.read_structure(str(p))
    return st.cell


def main() -> int:
    # Recorded relative to the project, so that the tracked record holds no
    # absolute path. A home directory is a personal identifier and resolves
    # on no other machine.
    out = {"source": {}, "cache": str(CACHE.relative_to(ROOT))}
    any_source = False
    for name, extract in SOURCES.items():
        f = ROOT / "bench" / name
        if not f.exists():
            out["source"][name] = {"present": False}
            continue
        entries = extract(json.loads(f.read_text()))
        if not entries:
            out["source"][name] = {"present": True, "entries": 0,
                                   "note": "no per-entry list in this record"}
            continue
        any_source = True
        rows, missing = [], []
        for e in entries:
            c = cell_of(e)
            if c is None:
                missing.append(e)
                continue
            oblique = not (abs(c.alpha - 90) < 1e-6 and abs(c.beta - 90) < 1e-6
                           and abs(c.gamma - 90) < 1e-6)
            rows.append({"entry": e, "alpha": round(c.alpha, 3),
                         "beta": round(c.beta, 3), "gamma": round(c.gamma, 3),
                         "oblique": oblique})
        out["source"][name] = {
            "present": True,
            "entries_in_record": len(entries),
            "entries_measured": len(rows),
            "entries_not_cached": missing,
            "oblique": sum(1 for r in rows if r["oblique"]),
            "orthogonal": sum(1 for r in rows if not r["oblique"]),
            "per_entry": rows,
        }
    p = ROOT / "bench" / "cell_obliquity.json"
    p.write_text(json.dumps(out, indent=1))

    for name, rec in out["source"].items():
        if not rec.get("present"):
            print(f"  {name}: not present")
            continue
        if "oblique" not in rec:
            print(f"  {name}: {rec.get('note')}")
            continue
        print(f"  {name}: {rec['oblique']} oblique, {rec['orthogonal']} "
              f"orthogonal, of {rec['entries_measured']} measured "
              f"({rec['entries_in_record']} in the record, "
              f"{len(rec['entries_not_cached'])} not cached)")
    print(f"\n  wrote {p}")
    if not any_source:
        print("  NOT A PASS: no saved benchmark with a per-entry list was "
              "found, so nothing was measured.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
