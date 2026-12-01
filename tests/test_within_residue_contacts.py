#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A torsion search has to see the contacts it makes inside its own residue.

By default `fix._overlaps` excludes a residue's own interior from every
contact measure, because those distances are held by the restraints. That
is correct for a bond or an angle correction, which moves an atom a
fraction of an Angstrom against exactly those restraints. A free torsion
search needs the other measure: rotating a torsion can swing a side-chain
atom onto its own backbone, and nothing in the residue's restraint set
prevents it. With `within_residue=True` the measure reports intra-residue
pairs at four or more bonds of separation.

The case is an aspartate whose OD1 lies 2.48 A from its own backbone C and
1.88 A from its own backbone O. The two contacts are at four and five
bonds of separation, the wwPDB validation service reports both as clashes,
and the default measure excludes both before measuring.

The fixture is built, not copied. Every residue here is constructed from
ideal bond lengths and bond angles by internal coordinates, so the only
free variables are the torsions and any contact is a consequence of a
torsion alone, which is the situation under test. Built at chi1 0 and
chi2 -50 with the backbone psi at 180, the aspartate has C to OD1 at
2.480 A and O to OD1 at 1.878 A, within 0.002 A of the observed contact it
models (2.482 and 1.877 A). The fixture holds no measured coordinate.

Scope. The measure works on heavy atoms and is the lower bound that
`_overlaps` documents. Not assessed: agreement with MolProbity, which
places hydrogens, and rotamer geometry, which a contact measure does not
constrain.

Run: ./.venv/bin/python -I tests/test_within_residue_contacts.py
"""
from __future__ import annotations

import math
import pathlib
import sys

import gemmi

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from depverdict.geometry import fix                           # noqa: E402

#: The aspartate's bond list, which is all `bond_separations` reads. Held
#: here rather than taken from the restraint library so that these
#: controls run on a machine with no CCP4 installation: what they test is
#: the separation arithmetic and the exclusion keyed on it, and both are
#: properties of the bond list rather than of any particular library.
ASP_BONDS = (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"),
             ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2"))

#: Built from ideal internal coordinates, these torsions put OD1 on the
#: residue's own backbone. Measured on the built residue: C to OD1 2.480 A
#: and O to OD1 1.878 A.
CLASHING = dict(chi1=0.0, chi2=-50.0, psi=180.0)

#: An ordinary conformation, which must still read clean. Measured: C to
#: OD1 3.011 A, O to CG 4.161 A, and the only internal pairs past the
#: 0.4 A clash floor are 1-2, 1-3 and 1-4.
ORDINARY = dict(chi1=-65.0, chi2=-15.0, psi=-60.0)


class _Id:
    def __init__(self, atom):
        self.atom = atom


class _Bond:
    def __init__(self, a, b):
        self.id1, self.id2 = _Id(a), _Id(b)


class _Rt:
    """The one attribute `fix.bond_graph` reads off a restraint set."""

    def __init__(self, bonds):
        self.bonds = [_Bond(a, b) for a, b in bonds]


def _place(a, b, c, bond, angle, torsion):
    """The next atom, from a bond length, a bond angle and a torsion."""
    ang, tor = math.radians(angle), math.radians(torsion)
    bc = c - b
    bc = bc / bc.length()
    n = (b - a).cross(bc)
    n = n / n.length()
    m = n.cross(bc)
    d = gemmi.Vec3(-bond * math.cos(ang),
                   bond * math.sin(ang) * math.cos(tor),
                   bond * math.sin(ang) * math.sin(tor))
    return gemmi.Position(c.x + bc.x * d.x + m.x * d.y + n.x * d.z,
                          c.y + bc.y * d.x + m.y * d.y + n.y * d.z,
                          c.z + bc.z * d.x + m.z * d.y + n.z * d.z)


def _v(p):
    return gemmi.Vec3(p.x, p.y, p.z)


def build_asp(chi1: float, chi2: float, psi: float, *, seqid: int = 1,
              shift: float = 0.0):
    """One aspartate at these torsions, with ideal bonds and angles."""
    N = gemmi.Position(shift, 0.0, 0.0)
    CA = gemmi.Position(shift + 1.458, 0.0, 0.0)
    C = _place(gemmi.Vec3(shift, 0.0, 1.0), _v(N), _v(CA), 1.525, 111.0,
               60.0)
    O = _place(_v(N), _v(CA), _v(C), 1.231, 120.8, psi)
    CB = _place(_v(C), _v(N), _v(CA), 1.521, 110.4, 122.0)
    CG = _place(_v(C), _v(CA), _v(CB), 1.516, 112.6, chi1)
    OD1 = _place(_v(CA), _v(CB), _v(CG), 1.249, 118.4, chi2)
    OD2 = _place(_v(CA), _v(CB), _v(CG), 1.249, 118.4, chi2 + 180.0)
    pos = dict(N=N, CA=CA, C=C, O=O, CB=CB, CG=CG, OD1=OD1, OD2=OD2)

    res = gemmi.Residue()
    res.name = "ASP"
    res.seqid = gemmi.SeqId(seqid, " ")
    for name, p in pos.items():
        at = gemmi.Atom()
        at.name = name
        at.element = gemmi.Element(name[0])
        at.pos = p
        at.occ = 1.0
        at.b_iso = 20.0
        res.add_atom(at)
    return res, pos


def structure_with(*residues):
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(60.0, 60.0, 60.0, 90.0, 90.0, 90.0)
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    for r in residues:
        ch.add_residue(r)
    model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    st.setup_cell_images()
    return st


SEP = fix.bond_separations(_Rt(ASP_BONDS))


def _map_for(res, st, **kw):
    return fix._overlaps(st, list(res), res, ns=None, chain_name="A", **kw)


def _get(m, a, b):
    return m.get((a, "", b, "", 0), m.get((b, "", a, "", 0)))


# --------------------------------------------------------------- arithmetic

def test_bond_separations_closes_on_the_pairs_this_turns_on():
    """The separations the exclusion is keyed on, stated and checked.

    The constraint on a bond separation is arithmetic: it is symmetric, an
    atom is at zero from itself, and a path through the side chain adds
    one bond per step. Every verdict keyed on a separation depends on
    these holding.
    """
    assert SEP[("CA", "CA")] == 0
    for a, b in ASP_BONDS:
        assert SEP[(a, b)] == 1 and SEP[(b, a)] == 1, (a, b)
    assert SEP[("N", "C")] == 2            # 1-3 across CA
    assert SEP[("CA", "OD1")] == 3         # 1-4, a torsion moves it
    assert SEP[("C", "OD1")] == 4          # the smallest reported
    assert SEP[("O", "CG")] == 4
    assert SEP[("O", "OD1")] == 5
    assert SEP[("OD1", "OD2")] == 2        # 1-3 across CG


def test_a_pair_the_component_does_not_name_is_absent_not_far():
    """A pair naming an atom outside the bond graph is absent from the map.

    Recorded as a large separation it would read as "far apart", which is
    a statement about geometry that the map does not make. The caller
    treats an absent separation as a pair it cannot exclude and reports
    it.
    """
    assert ("CA", "OXT") not in SEP
    assert SEP.get(("CA", "OXT")) is None


# ------------------------------------------------- the positive control

def test_the_fixture_reproduces_the_contact_before_anything_is_measured():
    """The fixture is checked before it is used as evidence.

    The controls below are meaningful only on a fixture that carries the
    contact, and these two distances define it.
    """
    _res, p = build_asp(**CLASHING)
    assert abs(p["C"].dist(p["OD1"]) - 2.480) < 0.01, p["C"].dist(p["OD1"])
    assert abs(p["O"].dist(p["OD1"]) - 1.878) < 0.01, p["O"].dist(p["OD1"])
    # The bonds are at their ideal lengths, so the contact follows from
    # the torsions alone.
    assert abs(p["CG"].dist(p["OD1"]) - 1.249) < 1e-6
    assert abs(p["CB"].dist(p["CG"]) - 1.516) < 1e-6
    assert abs(p["C"].dist(p["O"]) - 1.231) < 1e-6


def test_the_old_measure_cannot_see_the_contact_and_the_new_one_can():
    """The same residue at the same positions under the two measures.

    The default measure reports nothing inside the residue. The
    within-residue measure reports C to OD1 and O to OD1, each above the
    clash floor.
    """
    res, _p = build_asp(**CLASHING)
    st = structure_with(res)

    old = _map_for(res, st)
    new = _map_for(res, st, within_residue=True, bond_separation=SEP)

    assert old == {}, (
        f"the default measure reported {old} inside the residue, so this "
        f"control is no longer measuring the exclusion it was written for")
    assert _get(new, "C", "OD1") is not None, new
    assert _get(new, "O", "OD1") is not None, new
    assert _get(new, "C", "OD1") > fix.CLASH, _get(new, "C", "OD1")
    assert _get(new, "O", "OD1") > fix.CLASH, _get(new, "O", "OD1")


def test_the_contact_refuses_the_move_pair_by_pair():
    """The measure feeds the decision, and the decision refuses the move.

    `fix.clash_verdict` compares the contact maps of the ordinary and the
    clashing conformation. The worsened list names OD1, and at least two
    of the listed pairs had no overlap before.
    """
    ordinary, _ = build_asp(**ORDINARY)
    clashing, _ = build_asp(**CLASHING)
    before = _map_for(ordinary, structure_with(ordinary),
                      within_residue=True, bond_separation=SEP)
    after = _map_for(clashing, structure_with(clashing),
                     within_residue=True, bond_separation=SEP)

    v = fix.clash_verdict(before, after)
    assert v["worsened"], v
    named = " ".join(v["worsened"])
    assert "OD1" in named, named
    assert v["pairs_with_no_overlap_before"] >= 2, v


# ------------------------------------------------- the negative control

def test_an_ordinary_conformation_is_not_newly_clashing():
    """Negative control: an ordinary rotamer reads clean.

    A measure that reported every internal pair would refuse every
    conformation. On the ordinary aspartate the within-residue map is
    empty: the only internal pairs past the clash floor are 1-2, 1-3 and
    1-4, all below `fix.WITHIN_RESIDUE_MIN_BONDS`.
    """
    res, _p = build_asp(**ORDINARY)
    st = structure_with(res)
    new = _map_for(res, st, within_residue=True, bond_separation=SEP)
    assert new == {}, (
        f"an ordinary aspartate reads as clashing: {new}. The measure "
        f"would refuse every conformation of every residue.")


def test_a_pair_a_torsion_cannot_change_cannot_refuse_an_operation():
    """Pairs fewer than four bonds apart are excluded in both conformations.

    The rule implemented is "exclude every pair fewer than
    `fix.WITHIN_RESIDUE_MIN_BONDS` bonds apart", not the exact "exclude
    every pair this rotation cannot move". The per-pair comparison covers
    the difference: a pair whose distance is fixed has the same overlap on
    both sides, so it is neither created nor deepened and does not enter
    the decision. Asserted on C to O (1-2), on the two carboxylate oxygens
    (1-3 across CG) and on CA to OD1 (1-4, a distance a torsion does
    change).
    """
    a, _ = build_asp(**ORDINARY)
    b, _ = build_asp(**CLASHING)
    before = _map_for(a, structure_with(a), within_residue=True,
                      bond_separation=SEP)
    after = _map_for(b, structure_with(b), within_residue=True,
                     bond_separation=SEP)
    for m in (before, after):
        assert _get(m, "OD1", "OD2") is None, m   # 1-3, excluded
        assert _get(m, "CA", "OD1") is None, m    # 1-4, excluded
        assert _get(m, "C", "O") is None, m       # 1-2, excluded


def test_the_exclusion_is_what_keeps_a_bond_out_of_the_measure():
    """The separation rule is what keeps a bond out of the measure.

    Every bond in the residue is deep inside the van der Waals sum: C to O
    at 1.231 A is 1.99 A inside it. The default measure excludes the whole
    residue. The within-residue measure excludes a bond through its
    separation alone, which this control shows by supplying no
    separations: C to O is then reported at more than 1.9 A of overlap,
    among more than 10 pairs.
    """
    res, p = build_asp(**ORDINARY)
    st = structure_with(res)
    assert p["C"].dist(p["O"]) < 1.3
    nothing_excluded = _map_for(res, st, within_residue=True,
                                bond_separation={})
    assert _get(nothing_excluded, "C", "O") is not None, (
        "with no separations supplied every bond must read as a severe "
        "clash, or this control is not exercising the rule it names")
    assert _get(nothing_excluded, "C", "O") > 1.9
    assert len(nothing_excluded) > 10, len(nothing_excluded)
    # A pair the component cannot place is reported once, not twice. Both
    # atoms of an internal pair are in the query list, so the search finds
    # it from each end. With no separation available the pair is still
    # intra-residue and is still canonicalised onto one key.
    for key in nothing_excluded:
        mirror = (key[2], key[3], key[0], key[1], key[4])
        assert mirror == key or mirror not in nothing_excluded, key


def test_turning_it_on_without_the_separations_raises():
    """`within_residue=True` without `bond_separation` raises `ValueError`.

    A default would report every bond as a severe clash, which the
    control above measures, and the caller would read that as a model
    full of defects.
    """
    res, _p = build_asp(**ORDINARY)
    st = structure_with(res)
    try:
        _map_for(res, st, within_residue=True)
    except ValueError as exc:
        assert "bond_separation" in str(exc), str(exc)
    else:
        raise AssertionError(
            "within_residue=True with no separations must raise")


def test_an_atom_is_not_a_contact_with_itself():
    """The neighbour search returns the query atom itself. With the
    whole-residue exclusion off, the self-pair guard is what keeps it
    from being scored at zero distance, which this measure reads as the
    deepest collision available.

    The first half runs on the CLASHING torsions, which give 3
    intra-residue contacts, so the loop has members to inspect. The
    ORDINARY torsions give 0.

    The second half reaches the state the guard is for. `SEP` records
    (a, a) = 0 for every atom, so in the first half the separation rule
    would drop a self-pair even without the guard. An atom the
    component's bond graph does not name has no separation of any kind,
    and withholding the OD1 entries reproduces that state: without the
    guard OD1 would be reported against itself at 3.04 A, the sum of the
    two radii.
    """
    res, _p = build_asp(**CLASHING)
    st = structure_with(res)
    new = _map_for(res, st, within_residue=True, bond_separation=SEP)
    assert new, ("the conformation produced no intra-residue contact, so "
                 "this arm would assert nothing")
    for key in new:
        assert not (key[0] == key[2] and key[1] == key[3] and key[4] == 0), (
            f"{key} is an atom against itself")

    withheld = {k: v for k, v in SEP.items() if "OD1" not in k}
    assert len(withheld) < len(SEP)
    held = _map_for(res, st, within_residue=True,
                    bond_separation=withheld)
    assert held, ("withholding one atom's separations produced no "
                  "contact at all, so the guard is still unexercised")
    selves = [k for k in held
              if k[0] == k[2] and k[1] == k[3] and k[4] == 0]
    assert not selves, f"an atom against itself: {selves}"


# --------------------------------------- what the default must still do

def test_the_default_is_the_old_measure_atom_for_atom():
    """The default is the whole-residue exclusion.

    The geometry route's bond and angle corrections depend on the
    whole-residue exclusion and it is correct for them. `within_residue`
    is opt-in, so a caller that does not pass it gets that measure: on a
    residue carrying contacts at four and five bonds of separation, the
    default map is empty and `_worst_overlap` is 0.0.
    """
    for torsions in (ORDINARY, CLASHING):
        res, _p = build_asp(**torsions)
        st = structure_with(res)
        assert _map_for(res, st) == {}, torsions
        assert fix._worst_overlap(st, list(res), res, ns=None,
                                  chain_name="A") == 0.0, torsions


def test_a_second_residue_is_still_a_partner_either_way():
    """The within-residue rule narrows the exclusion inside one residue
    and changes nothing between two. A second residue built 1.2 A along
    x from the first is a contact under both measures, with the same
    overlap at every pair the default measure reports."""
    a, pa = build_asp(**ORDINARY, seqid=1)
    b, _pb = build_asp(**ORDINARY, seqid=40, shift=1.2)
    st = structure_with(a, b)
    old = _map_for(a, st)
    new = _map_for(a, st, within_residue=True, bond_separation=SEP)
    assert old, "the fixture places no inter-residue contact at all"
    for key, over in old.items():
        assert new.get(key) == over, (key, over, new.get(key))


def test_the_separation_also_scopes_the_hydrogen_bond_exclusion():
    """The hydrogen-bond exclusion is scoped by bond separation.

    `_overlaps` discards a polar pair between 2.2 and 3.5 A as a hydrogen
    bond. That holds between residues. At four bonds inside one residue
    the bond would have to close a five-membered ring, so the polar window
    is not applied below `fix.WITHIN_RESIDUE_NO_HBOND_BELOW` bonds. The
    motivating geometry is a threonine whose backbone O lies 2.213 A from
    its own OG1, 0.013 A inside the window, which the wwPDB validation
    service reports as a clash.

    Both directions are measured. The same two atoms at the same distance
    are measured twice, differing only in the separation they are declared
    to be at: at four bonds the pair is reported, and at five the polar
    window discards it.

    On the two-chain model on which the rule was measured, the window
    would discard three pairs at four bonds: the threonine above, and two
    copies of an aspartate whose N lies 2.55 A from its own OD1, which the
    validation service does not report as a clash. The aspartate pairs are
    present identically before and after any move, so the per-pair
    comparison does not count them against an operation. It does count a
    pair of this kind that a move creates.
    """
    res, _p = build_asp(**ORDINARY)
    st = structure_with(res)
    # N and OD1 are four bonds apart, both polar, and brought to 2.3 A:
    # inside the window `_overlaps` treats as a hydrogen bond, and at a
    # separation where that bond would have to close a five-membered ring.
    assert SEP[("N", "OD1")] == 4
    od1 = next(a for a in res if a.name == "OD1")
    n = next(a for a in res if a.name == "N")
    d = n.pos - od1.pos
    scale = (d.length() - 2.3) / d.length()
    od1.pos = gemmi.Position(od1.pos.x + d.x * scale,
                             od1.pos.y + d.y * scale,
                             od1.pos.z + d.z * scale)
    assert abs(n.pos.dist(od1.pos) - 2.3) < 1e-6

    at_four = fix._overlaps(st, list(res), res, ns=None, chain_name="A",
                            within_residue=True, bond_separation=SEP)
    assert _get(at_four, "N", "OD1") is not None, (
        f"a polar pair four bonds apart at 2.3 A must be reported: "
        f"{at_four}")

    # The identical geometry, told that the two are five bonds apart: now
    # the polar window applies and the pair is excluded.
    far = dict(SEP)
    far[("N", "OD1")] = far[("OD1", "N")] = fix.WITHIN_RESIDUE_NO_HBOND_BELOW
    at_five = fix._overlaps(st, list(res), res, ns=None, chain_name="A",
                            within_residue=True, bond_separation=far)
    assert _get(at_five, "N", "OD1") is None, (
        f"at or past {fix.WITHIN_RESIDUE_NO_HBOND_BELOW} bonds the polar "
        f"window must still apply, or this is an exemption and not a "
        f"scoping: {at_five}")


def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for fn in fns:
        try:
            fn()
        except AssertionError as exc:                        # noqa: PERF203
            bad += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        else:
            print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns) - bad} of {len(fns)} passed.")
    print("WHAT THIS DOES NOT ESTABLISH: agreement with MolProbity, which "
          "places hydrogens and this does not; nor anything about rotamer "
          "geometry, which a torsion search with no rotamer term still "
          "gets wrong and which is a separate condition.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
