# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The peptide-plane guard pairs a residue with its neighbours in chain
order, insertion codes included.

The plane CA(i) C(i) O(i) N(i+1) CA(i+1) joins two bonded residues. Paired
by residue number, a residue that shares its number with an insertion
residue was paired with the wrong one: the true plane went unmeasured and a
"plane" was measured across residues that are not bonded. The guard now
takes the residues before and after in the chain's order, names each by
number and insertion code, and measures no plane across a C-N distance
past `fix.PEPTIDE_BOND_MAX_A`.

Three alanines numbered 52, 52A and 53 on a flat backbone, and a fourth,
54, placed past a break. Nothing here needs CCP4's programs; the
restraint arm reads its monomer library.
"""
from __future__ import annotations

import gemmi

from depverdict.geometry import fix, library


#: A flat backbone: residue 2 is bonded to 1 and 3 to 2, residue 3 is
#: residue 1 moved by `STEP`, and residue 4 sits 6 A past residue 3's
#: carbonyl, not bonded.
BACKBONE = {
    1: {"N": (0.0, 0.0), "CA": (1.5, 0.0), "C": (2.2, 1.3),
        "O": (1.6, 2.4)},
    2: {"N": (3.5, 1.3), "CA": (4.3, 2.5), "C": (5.8, 2.3),
        "O": (6.4, 1.2)},
}
STEP = (6.5, 3.45)


def _chain():
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    coords = dict(BACKBONE)
    coords[3] = {k: (x + STEP[0], y + STEP[1])
                 for k, (x, y) in BACKBONE[1].items()}
    coords[4] = {k: (x + 2 * STEP[0] + 6.0, y + 2 * STEP[1])
                 for k, (x, y) in BACKBONE[1].items()}
    for k, (num, ic) in zip((1, 2, 3, 4), ((52, " "), (52, "A"),
                                          (53, " "), (54, " "))):
        r = gemmi.Residue()
        r.name, r.seqid = "ALA", gemmi.SeqId(num, ic)
        r.entity_type = gemmi.EntityType.Polymer
        for nm, (x, y) in coords[k].items():
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(nm[0])
            a.pos, a.occ, a.b_iso = gemmi.Position(x, y, 0.0), 1.0, 20.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    return st


def test_the_neighbours_are_taken_in_chain_order():
    st = _chain()
    assert set(fix._peptide_planes(st, "A", 52, "A")) == {
        ("A", "52", "52A"), ("A", "52A", "53")}
    assert set(fix._peptide_planes(st, "A", 52, "")) == {("A", "52", "52A")}


def test_no_plane_is_measured_across_a_break():
    st = _chain()
    assert set(fix._peptide_planes(st, "A", 53)) == {("A", "52A", "53")}
    assert fix._peptide_planes(st, "A", 54) == {}


def test_a_tilt_of_the_true_plane_at_an_insertion_residue_is_declined():
    st = _chain()
    # The restraint arm needs a monomer library. Without one it is not run
    # and says so, which is neither a pass nor a failure.
    try:
        rt = library.restraints({"ALA"})["ALA"].rt
    except library.LibraryUnavailable as exc:
        import pytest
        pytest.skip(f"NOT RUN: no monomer library ({exc})")
    res = st[0]["A"][1]
    assert (res.seqid.num, res.seqid.icode) == (52, "A")
    o = res["O"][0]
    was = gemmi.Position(o.pos.x, o.pos.y, o.pos.z)
    o.pos = gemmi.Position(o.pos.x, o.pos.y, o.pos.z + 0.6)
    why = fix._check(st, rt, res, "", None, {}, None, [o], {},
                     before_positions=[was], chain_name="A")
    assert "peptide plane" in why and "52A-53" in why, why[:200]
