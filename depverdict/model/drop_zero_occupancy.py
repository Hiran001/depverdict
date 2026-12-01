# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Remove atoms at occupancy zero. Provably neutral on the fit.

Every other coordinate edit in this package asserts something about
where atoms belong, so it requires evidence and it changes the
calculated structure factors. This one asserts nothing about positions
and leaves Fcalc unchanged: an atom's contribution to Fcalc is scaled
by its occupancy, so an atom at 0 contributes exactly zero, and
deleting it leaves every calculated amplitude identical. R and R-free
do not move and no re-refinement is needed, so the operation asks for
no map.

Scope. Only atoms at occupancy 0 are removed. Hydrogens at occupancy 1
are kept: they contribute to Fcalc, so removing them would move R away
from the refined value, and the R stated in the file would not be the
file's own. The argument covers quantities computed from the structure
factors. Rates computed from the atom list, such as the clashscore and
the rotamer outlier percentage, can change when atoms are deleted, and
the operation's catalogue entry declares both.

Postcondition. Every surviving atom is identical in position, occupancy
and B factor, the number removed equals the number that was at zero,
and no atom at zero remains. Checked after writing, by reading the file
back.
"""
from __future__ import annotations

import collections

import gemmi


def plan(model: str) -> dict:
    """What would be removed, without touching anything."""
    st = gemmi.read_structure(model)
    st.setup_entities()
    rows = [(ch.name, r.seqid.num, r.name, a.name,
             (a.altloc or "").replace("\x00", ""), a.element.name)
            for ch in st[0] for r in ch for a in r if a.occ == 0.0]
    kinds = collections.Counter(x[2] for x in rows)
    n_h = sum(1 for x in rows if x[5] in ("H", "D"))
    total = sum(1 for ch in st[0] for r in ch for a in r)
    return {
        "operation": "model.drop_zero_occupancy",
        "n_atoms": total,
        "n_zero": len(rows),
        "n_zero_hydrogen": n_h,
        "n_zero_other": len(rows) - n_h,
        "by_residue": dict(kinds.most_common()),
        "targets": rows,
        "fcalc_effect": "none: a zero-occupancy atom contributes nothing "
                        "to the calculated structure factors, so R and "
                        "R-free are unchanged and no re-refinement is "
                        "owed",
        "not_done": ("hydrogens at occupancy 1 are KEPT. They do "
                     "contribute, and removing them would move R away "
                     "from the refined value."),
    }


def apply(model: str, out_path: str) -> dict:
    """Write the model with its zero-occupancy atoms removed."""
    p = plan(model)
    if p["n_zero"] == 0:
        # A model with nothing to remove returns the state `NOTHING TO DO`,
        # so that a caller can tell it from a run that removed atoms.
        return {**p, "state": "NOTHING TO DO",
                "why": "no atom carries occupancy 0", "written": ""}

    st = gemmi.read_structure(model)
    st.setup_entities()
    before = {}
    for ch in st[0]:
        for r in ch:
            for a in r:
                key = (ch.name, r.seqid.num,
                       (r.seqid.icode or "").strip(), a.name,
                       (a.altloc or "").replace("\x00", ""))
                before[key] = (a.pos.x, a.pos.y, a.pos.z, a.occ, a.b_iso)

    removed = 0
    for ch in st[0]:
        for r in ch:
            doomed = [(a.name, a.altloc) for a in r if a.occ == 0.0]
            for name, alt in doomed:
                r.remove_atom(name, alt)
                removed += 1

    st.setup_entities()
    st.make_mmcif_document().write_file(out_path)

    back = gemmi.read_structure(out_path)
    back.setup_entities()
    after = {}
    for ch in back[0]:
        for r in ch:
            for a in r:
                key = (ch.name, r.seqid.num,
                       (r.seqid.icode or "").strip(), a.name,
                       (a.altloc or "").replace("\x00", ""))
                after[key] = (a.pos.x, a.pos.y, a.pos.z, a.occ, a.b_iso)

    if removed != p["n_zero"]:
        raise AssertionError(
            f"removed {removed} atom(s) but {p['n_zero']} carried "
            f"occupancy 0")
    if len(after) != len(before) - removed:
        raise AssertionError(
            f"{len(after)} atom(s) written, "
            f"{len(before) - removed} expected")
    moved = [k for k in after if after[k] != before.get(k)]
    if moved:
        raise AssertionError(
            f"{len(moved)} surviving atom(s) changed, e.g. {moved[:3]}. "
            f"This operation must change nothing but the deletion.")
    still = [k for k in after if after[k][3] == 0.0]
    if still:
        raise AssertionError(
            f"{len(still)} atom(s) still at occupancy 0 after the write")

    return {**p, "state": "DONE", "removed": removed,
            "written": out_path,
            "verified": ("every surviving atom is identical in position, "
                         "occupancy and B factor, read back from disk"),
            "n_atoms_after": len(after)}
