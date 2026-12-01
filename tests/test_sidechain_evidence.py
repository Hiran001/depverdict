#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for `depverdict.geometry.sidechain`.

The module reports what a map says about one side chain, atom by atom in
bond order, and performs a truncation when a depositor names one. Four of
its properties cannot be established by running it on whatever data is at
hand, so each has a control with a known answer:

  1. **The negative control is a glutamate** of the case model, named
     in the local fixture map. Its minimum over the side chain is below
     zero, which a rule on the minimum would read as a truncation
     candidate. The per-atom profile shows that the density does not
     decay along the side chain: `OE1`, one of the two outermost atoms,
     is the strongest in it. The evidence function reports that profile
     as not monotonic and recommends no truncation point.

  2. **Proline is refused on identity, before any density is read.** Its
     side chain is a ring closing on the backbone nitrogen, so it has no
     outermost atom, and no density check can discover that. The refusal
     is shown to come first in two ways: with no map at all, where a
     residue that is not a ring is refused for a different reason, and
     with a map stub that raises if it is sampled, which records zero
     samples.

  3. **A positive control**, because a module that refused everything
     would pass 1 and 2 by doing nothing. A decaying profile produces a
     named cut point, and the write leaves a connected fragment with the
     mmCIF categories intact.

  4. **Every recommendation branch fires.** The branch names are read out
     of the module's own source, so a branch added later and never
     demonstrated fails here.

On the case files: NOT A PASS where they are absent. The case model and
its map are unpublished coordinates and are not in the repository. Eight
tests read them: the five of control 1, one of control 2 and two of
control 3. Where the files are absent those tests say that nothing was
compared. The others run on the fixture this file builds, and control 4
fires every branch from it. Without a monomer library each case that
cannot run declares it and none fails.

The case model is read by absolute path and never written. Every write
in this file is of the invented fixture, into a temporary directory.

Run: ./.venv/bin/python -I -m pytest tests/test_sidechain_evidence.py -q
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suite runs under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# sibling module is made reachable here.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import pathlib
import re
import shutil
import sys
import tempfile

import gemmi
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict import symmetry                             # noqa: E402
from depverdict.diagnose import density as D                # noqa: E402
from depverdict.geometry import library, sidechain as S     # noqa: E402

#: The case the negative control is built on. Unpublished coordinates,
#: read in place.
CASE_MODEL = pathlib.Path(
    case_fixtures.path("trunc_round7_model"))
CASE_MAPS = pathlib.Path(
    case_fixtures.path("trunc_maps"))

#: The portable fixture is built here, into a temporary directory, from
#: the library's own atom names and invented coordinates.
#: `tests/synthetic/synthetic.cif` carries backbone and CB only, so it
#: cannot exercise a side chain, and the case model is unpublished, read
#: and never written. Everything this file writes is invented.
_FIXTURE: dict = {}

#: The residues the case controls read, and the values measured on them
#: against the case map, from the local fixture map: a glutamate whose
#: profile does not decay (the negative control), a proline, a lysine
#: whose profile decays and an aspartate with one unsupported oxygen. The
#: controls compare against these, so a change in either input shows up
#: as a failure here rather than as a quietly different answer. None
#: where the map does not hold them, and then the case controls report
#: that they could not run.
E = case_fixtures.expected("sidechain_evidence")
NEGATIVE = dict(E["negative"]["profile"]) if E else {}
NEGATIVE_ORDER = list(E["negative"]["order"]) if E else []

#: The components whose side chain closes a ring back on the main chain,
#: as the library defines them. Recomputed below from the bond lists, so
#: this is the expectation and not the measurement.
RING_EXPECTED = {"PRO", "HYP", "PCA", "DPR"}

#: Components scanned for that property. Twenty standard amino acids plus
#: thirty modified residues that occur in deposited structures. Some
#: carry a ring that is not on the main chain (PHE, TYR, TRP and HIS
#: among the standard ones, PYL and LLP among the modified), so the scan
#: can distinguish "has a ring" from "has a ring on the backbone".
SCANNED = (
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET MSE PHE PRO SER "
    "THR TRP TYR VAL HYP PCA SEC PYL CSO MLY SEP TPO PTR ABA AIB DAL DPR "
    "ORN CSD KCX LLP NLE M3L FME CME OCS CGU SAR BET TYS CIR DAR DPN"
).split()


# ----------------------------------------------------------------- helpers

class StubMap:
    """A map whose value at each atom is given, for a known profile.

    Keyed on the rounded coordinate, so it answers for the atoms it was
    built from and returns `default` elsewhere. It exists so that a
    branch needing a profile no real structure here contains can still be
    fired, and so that one residue can be shown to reach two different
    branches under two different maps.
    """

    def __init__(self, res, two_by_name: dict, default=(2.0, 0.0),
                 dfc_by_name: dict | None = None):
        self.path = "StubMap (not a map: values supplied by the control)"
        self.default = default
        self.samples = 0
        self._v = {}
        for a in res:
            v = two_by_name.get(a.name.strip())
            if v is None:
                continue
            d = (dfc_by_name or {}).get(a.name.strip(), 0.0)
            self._v[self._key(a.pos)] = (v, d)

    @staticmethod
    def _key(pos):
        return (round(pos.x, 3), round(pos.y, 3), round(pos.z, 3))

    def at(self, pos):
        self.samples += 1
        return self._v.get(self._key(pos), self.default)


class TripwireMap:
    """A map that raises the moment it is sampled.

    It shows an ordering directly: if the proline refusal is made before
    any density is read, this never raises and `samples` stays at zero.
    """

    path = "TripwireMap (raises if sampled)"

    def __init__(self):
        self.samples = 0

    def at(self, pos):                                     # pragma: no cover
        self.samples += 1
        raise AssertionError(
            "the density was sampled. A refusal that depends on residue "
            "identity must be made before any map is read.")


def _skip_without_the_case(what: str):
    pytest.skip(
        f"NOT A PASS, nothing was compared: {what} is not on this machine, "
        f"so the negative control could not be re-run and its absence "
        f"establishes nothing either way.")


def _case():
    """(structure, maps, restraints, neighbour search) for the real case."""
    if not CASE_MODEL.is_file():
        _skip_without_the_case(str(CASE_MODEL))
    if not CASE_MAPS.is_file():
        _skip_without_the_case(str(CASE_MAPS))
    if not E:
        _skip_without_the_case("the expected values in the local "
                               "fixture map")
    _library_or_skip()
    st = gemmi.read_structure(str(CASE_MODEL))
    st.setup_entities()
    st.setup_cell_images()
    maps = D.Maps(str(CASE_MAPS))
    maps.assert_matches_model(st)
    lib = library.restraints({r.name for ch in st[0] for r in ch})
    ns = symmetry.neighbor_search(st, S.POCKET_RADIUS)
    return st, maps, lib, ns


def _case_residue(st, maps, lib, ns, chain: str, seqid: int):
    ch = next(c for c in st[0] if c.name == chain)
    res = next(r for r in ch if r.seqid.num == seqid)
    comp = res.name.strip().upper()
    return res, S.evidence(st, res, lib[comp].rt, maps, chain_name=chain,
                           ns=ns, median_b=S.chain_median_b(ch))


def _site(name: str):
    """(chain, seqid) of a residue the local fixture map names."""
    return E[name]["chain"], E[name]["seqid"]


#: What the built fixture contains. One copy of each component the
#: controls need, each carrying every heavy atom the monomer library
#: defines for it, so a profile can be given to a whole side chain.
FIXTURE_COMPS = ("ALA", "GLY", "LYS", "GLU", "ASP", "PRO", "TYR", "ILE")

#: One residue in the fixture carries two conformations, because a
#: profile keyed on atom name alone would depend on the order of the
#: rows in the file.
ALT_COMP = "GLN"


def _build_fixture(path: pathlib.Path) -> None:
    """Write an invented mmCIF carrying complete side chains.

    The atom names come from the library, not from a table written here,
    so the fixture cannot disagree with the bond graph every control is
    measured against. The coordinates are invented and spread far apart.
    No control here reads a distance except the pocket control, which
    runs on the case model and not on this fixture.
    """
    st = gemmi.Structure()
    st.name = "SCFIX"
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(400.0, 400.0, 400.0, 90, 90, 90)
    st.resolution = 2.0
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    for i, comp in enumerate(FIXTURE_COMPS):
        rt = _rt(comp)
        names = [n for n in sorted(S._heavy_library_graph(rt))
                 if n != "OXT"]
        res = gemmi.Residue()
        res.name = comp
        res.seqid = gemmi.SeqId(str(i + 1))
        res.het_flag = "A"
        for j, nm in enumerate(names):
            a = gemmi.Atom()
            a.name = nm
            a.element = gemmi.Element(nm[0] if nm[0] in "CNOS" else "C")
            a.pos = gemmi.Position(20.0 * i + 1.5 * j, 10.0, 10.0)
            a.b_iso, a.occ = 30.0 + j, 1.0
            res.add_atom(a)
        ch.add_residue(res)
    # A residue with two conformations. Side-chain atoms are duplicated
    # under altloc A and B, and the backbone carries no altloc, as a real
    # file writes it.
    rt = _rt(ALT_COMP)
    res = gemmi.Residue()
    res.name = ALT_COMP
    res.seqid = gemmi.SeqId(str(len(FIXTURE_COMPS) + 1))
    res.het_flag = "A"
    names = [n for n in sorted(S._heavy_library_graph(rt)) if n != "OXT"]
    j = 0
    for nm in names:
        for alt in ([""] if nm in S.MAINCHAIN else ["A", "B"]):
            a = gemmi.Atom()
            a.name = nm
            if alt:
                # gemmi refuses an empty altloc; its own marker for "no
                # alternate" is the NUL the Atom starts with.
                a.altloc = alt
            a.element = gemmi.Element(nm[0] if nm[0] in "CNOS" else "C")
            a.pos = gemmi.Position(20.0 * len(FIXTURE_COMPS) + 1.5 * j,
                                   10.0 + (1.0 if alt == "B" else 0.0), 10.0)
            a.b_iso = 30.0 + j
            a.occ = 1.0 if not alt else 0.5
            res.add_atom(a)
            j += 1
    ch.add_residue(res)

    het = gemmi.Chain("B")
    rt = _rt("EDO")
    res = gemmi.Residue()
    res.name = "EDO"
    res.seqid = gemmi.SeqId("301")
    res.het_flag = "H"
    for j, nm in enumerate(sorted(S._heavy_library_graph(rt))):
        a = gemmi.Atom()
        a.name = nm
        a.element = gemmi.Element(nm[0] if nm[0] in "CNOS" else "C")
        a.pos = gemmi.Position(300.0 + 1.5 * j, 10.0, 10.0)
        a.b_iso, a.occ = 60.0, 1.0
        res.add_atom(a)
    het.add_residue(res)
    model.add_chain(ch)
    model.add_chain(het)
    st.add_model(model)
    st.setup_entities()
    doc = st.make_mmcif_document()
    block = doc.sole_block()
    # A category that no coordinate operation derives, so that the
    # assertion that the edit preserves the header has something to
    # preserve. A deposition's header is the part a row edit protects,
    # and a fixture carrying only atom-derived categories could not show
    # it.
    block.set_pair("_exptl_crystal_grow.crystal_id", "1")
    block.set_pair("_exptl_crystal_grow.method", "'invented fixture'")
    block.set_pair("_refine.ls_d_res_high", "2.000")
    path.write_text(doc.as_string())


def _synth():
    """The built fixture, as a structure. Built once per session."""
    _library_or_skip()
    if "dir" not in _FIXTURE:
        import atexit
        d = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_scfixture_"))
        atexit.register(shutil.rmtree, d, True)
        _build_fixture(d / "sidechain_fixture.cif")
        _FIXTURE["dir"] = d
        _FIXTURE["cif"] = d / "sidechain_fixture.cif"
    st = gemmi.read_structure(str(_FIXTURE["cif"]))
    st.setup_entities()
    st.setup_cell_images()
    return st


def _synth_path() -> str:
    _synth()
    return str(_FIXTURE["cif"])


def _synth_residue(st, comp: str, chain: str = "A"):
    for c in st[0]:
        for r in c:
            if r.name.strip().upper() == comp:
                return r
    raise AssertionError(f"the fixture carries no {comp}")


def _rt(comp: str):
    """This component's restraints, or a declared skip.

    `library.restraints` raises when no monomer library is installed and
    does not return an empty mapping. Both states are handled here, so on
    a machine without CCP4 each case declares that it could not run.
    """
    try:
        lib = library.restraints([comp])
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT A PASS, nothing was compared: {exc}")
    if comp not in lib:
        pytest.skip(
            f"NOT A PASS, nothing was compared: the monomer library defines "
            f"no {comp} on this machine, so no bond list was available.")
    return lib[comp].rt


def _library_or_skip():
    try:
        return library.chosen()
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT A PASS, nothing was compared: {exc}")


def _branch(res, rt, two: dict, pocket_map=None, dfc: dict | None = None):
    """The recommendation for one residue under a supplied profile."""
    maps = None if two is None else StubMap(res, two, dfc_by_name=dfc)
    rows = S.profile(res, rt, maps)
    mono = S.monotonic(rows, rt)
    ring = S.ring_closes_on_main_chain(rt)
    return S.recommend(rows, rt, mono, ring, pocket_map), rows, mono


# ====================================================================
# the bond order and the ring, both from the library
# ====================================================================

def test_the_ring_set_is_derived_from_the_bond_lists_not_from_names():
    """Which components have a side chain closing on the main chain.

    Recomputed from the library here rather than read from the module,
    so the set named in the module's docstring is checked against the
    library on this machine. A list of names would have to be edited to
    stay right, and a derivation from the bond lists does not.
    """
    _library_or_skip()
    hit, seen = set(), []
    for comp in SCANNED:
        lib = library.restraints([comp])
        if comp not in lib:
            continue
        seen.append(comp)
        if S.ring_closes_on_main_chain(lib[comp].rt)["ring"]:
            hit.add(comp)
    assert seen, (
        "NOT A PASS: the library defined none of the components scanned, "
        "so nothing was tested.")
    print(f"  scanned {len(seen)} components defined by "
          f"{library.chosen()['path']}")
    print(f"  ring closing on the main chain: {', '.join(sorted(hit))}")
    assert hit == RING_EXPECTED & set(seen), (
        f"the components whose side chain closes a ring on the main chain "
        f"are {sorted(hit)}, and this control expects "
        f"{sorted(RING_EXPECTED & set(seen))}. If the library changed, the "
        f"module's docstring names the old set and must be corrected with "
        f"this line.")


def test_components_with_a_side_chain_ring_are_not_swept_in():
    """The test is a ring on the backbone, not a ring.

    The negative half of the control above. PHE, TYR, TRP and HIS all
    carry rings and none of them is refused, which distinguishes this
    test from "does this component contain a cycle".
    """
    _library_or_skip()
    for comp in ("PHE", "TYR", "TRP", "HIS", "PYL", "LLP"):
        lib = library.restraints([comp])
        if comp not in lib:
            continue
        r = S.ring_closes_on_main_chain(lib[comp].rt)
        assert not r["ring"], (
            f"{comp} was reported as closing a ring on the main chain "
            f"through {r['bonds_on_the_ring']}. Its ring lies inside the "
            f"side chain and it can be truncated.")


def test_the_hardcoded_bond_table_cannot_answer_the_ring_question():
    """Why the bond order is taken from the library and not from a table.

    `depverdict.diagnose.density.SIDECHAIN_BONDS` is the per-residue table
    this module does not use. It lists PRO as CB-CG and
    CG-CD, because the bond that closes the ring ends on a main-chain
    atom and the table is a side-chain table. Nothing derived from it
    could refuse a proline.
    """
    pro = D.SIDECHAIN_BONDS.get("PRO") or []
    assert pro, "the comparison table is empty, so nothing was compared"
    assert not any("N" in bond for bond in pro), (
        f"the hardcoded table now lists {pro}, which includes the ring "
        f"closure. The argument in the module docstring for deriving bond "
        f"order from the library needs re-stating against what the table "
        f"now says.")
    rt = _rt("PRO")
    assert "N" in S._heavy_library_graph(rt)["CD"], (
        "the library's own bond list does not join CD to N, so the ring "
        "test has nothing to find and the comparison above is vacuous")


def test_the_hydrogen_name_heuristic_agrees_with_the_elements():
    """The fallback is measured.

    The graph excludes hydrogen by element when it is given the component
    and by name when it is given only the restraint table. A component
    naming a heavy atom `D1` would be dropped by the second and kept by
    the first. The two are compared over every component this file
    scans, so a component on which they disagree fails here.
    """
    _library_or_skip()
    checked, disagree = 0, []
    for comp in SCANNED + ["EDO", "GOL", "HOH"]:
        lib = library.restraints([comp])
        if comp not in lib:
            continue
        checked += 1
        by_element = set(S._heavy_library_graph(lib[comp]))
        by_name = set(S._heavy_library_graph(lib[comp].rt))
        if by_element != by_name:
            disagree.append((comp, sorted(by_element ^ by_name)))
    assert checked, "NOT A PASS: no component was scanned"
    print(f"  {checked} components: the element rule and the name rule "
          f"agree on all of them" if not disagree else "")
    assert not disagree, (
        f"the name heuristic and the elements disagree on {disagree}. The "
        f"fallback in `_heavy_library_graph` is no longer safe for these "
        f"components and every caller passing only `rt` is affected.")


def test_the_two_thresholds_this_module_borrows_still_agree():
    """`MONOTONIC_TOLERANCE` is justified by two constants in other modules.

    The tolerance is 0.30, and `density_fit.MIN_GAIN_SIGMA` and
    `evidence.MAX_FALL_SIGMA` are required to equal it, so the
    justification holds for the values in the tree.
    """
    from depverdict.geometry import density_fit, evidence as gev
    assert S.MONOTONIC_TOLERANCE == pytest.approx(0.30), \
        S.MONOTONIC_TOLERANCE
    assert density_fit.MIN_GAIN_SIGMA == pytest.approx(
        S.MONOTONIC_TOLERANCE), density_fit.MIN_GAIN_SIGMA
    assert gev.MAX_FALL_SIGMA == pytest.approx(S.MONOTONIC_TOLERANCE), \
        gev.MAX_FALL_SIGMA


def test_bond_order_is_breadth_first_from_cb_and_branch_aware():
    """Depths, on a branched side chain and on a ring.

    ILE's CG2 hangs off CB and CD1 hangs off CG1, so a linear table would
    put CD1 and CG2 in one order and the bonds put them at different
    depths. TYR's ring atoms are reached by two paths and the depth is
    the shorter one.
    """
    _library_or_skip()
    ile = dict(S.bond_order(_rt("ILE"),
                            {"CB", "CG1", "CG2", "CD1"}))
    assert ile == {"CB": 0, "CG1": 1, "CG2": 1, "CD1": 2}, ile
    tyr = dict(S.bond_order(
        _rt("TYR"),
        {"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"}))
    assert tyr == {"CB": 0, "CG": 1, "CD1": 2, "CD2": 2, "CE1": 3,
                   "CE2": 3, "CZ": 4, "OH": 5}, tyr
    # An atom the model does not carry is simply absent, and an atom cut
    # off from CB by a missing one is reported with no depth rather than
    # dropped or given depth 0.
    broken = dict(S.bond_order(_rt("LYS"), {"CB", "CD", "CE", "NZ"}))
    assert broken["CB"] == 0 and broken["CD"] is None, broken


# ====================================================================
# Control 1: the negative control, a glutamate
# ====================================================================

def test_the_negative_control_reproduces_atom_by_atom():
    """The five values, in bond order from CB, against those held in `NEGATIVE`."""
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("negative"))
    got = [(r["atom"], r["map_2fofc_sigma"]) for r in ev["profile"]]
    print("  the negative control, 2mFo-DFc in bond order from CB:")
    for r in ev["profile"]:
        print(f"    {r['atom']:4} depth {r['bonds_from_cb']}  "
              f"2mFo-DFc {r['map_2fofc_sigma']:>6}  "
              f"mFo-DFc {r['map_fofc_sigma']:>6}  "
              f"B {r['b_iso']:>6}  B - chain median "
              f"{r['b_minus_chain_median']:>6}")
    assert [n for n, _ in got] == NEGATIVE_ORDER, (
        f"the profile is in the order {[n for n, _ in got]} and bond order "
        f"from CB is {NEGATIVE_ORDER}")
    for name, want in NEGATIVE.items():
        have = dict(got)[name]
        assert abs(have - want) < 0.02, (
            f"{name} reads {have} sigma against the recorded {want}. The "
            f"model or the map is not the pair this control was written "
            f"against.")


def test_the_negative_control_is_not_monotonic_and_rises_at_the_tip():
    """The tip is the strongest atom, so a minimum cannot decide."""
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("negative"))
    mono = ev["monotonic"]
    assert mono["monotonic_outward"] is False, (
        f"the negative control was reported as decaying outward: "
        f"{mono}")
    rises = {(s["from"], s["to"]): s["rise_sigma"]
             for s in mono["rises_past_tolerance"]}
    assert ("CD", "OE1") in rises, (
        f"the rise past tolerance is at {sorted(rises)} and the one that "
        f"matters is CD to OE1")
    assert rises[("CD", "OE1")] > 0.7, rises
    print(f"  max outward rise {mono['max_outward_rise_sigma']:+.2f} sigma "
          f"at {sorted(rises)}, tolerance {mono['tolerance_sigma']}")


def test_the_negative_control_gets_no_truncation_point():
    """The control: the evidence names no cut point here."""
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("negative"))
    rec = ev["recommendation"]
    print(f"  branch {rec['branch']} / action {rec['action']}")
    print(f"  because: {rec['because']}")
    assert rec["branch"] == "profile_not_monotonic", rec["branch"]
    assert rec["action"] == S.UNDECIDED, rec["action"]
    assert not rec.get("keep_through"), (
        f"a cut point {rec.get('keep_through')} was named on a profile "
        f"that does not decay, which is the error this control exists for")


def test_the_minimum_points_the_other_way_on_the_negative_control():
    """The minimum over the side chain, on the same residue.

    `sidechain_min_sigma` is below zero at OE2, and OE1 is the strongest
    atom in the side chain. Both are outermost, so a summary over the
    set does not answer a question about order.
    """
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("negative"))
    assert abs(ev["sidechain_min_sigma"]
               - E["negative"]["minimum"]) < 0.02
    depth = {r["atom"]: r["bonds_from_cb"] for r in ev["profile"]}
    sig = {r["atom"]: r["map_2fofc_sigma"] for r in ev["profile"]}
    weakest = min(sig, key=lambda n: sig[n])
    strongest = max(sig, key=lambda n: sig[n])
    assert depth[weakest] == max(depth.values())
    assert depth[strongest] == max(depth.values()), (
        f"the strongest side-chain atom is {strongest} at depth "
        f"{depth[strongest]}; the demonstration needs it to be outermost")
    print(f"  weakest {weakest} {sig[weakest]} and strongest {strongest} "
          f"{sig[strongest]} are both at depth {depth[strongest]}")


def test_the_pocket_around_the_negative_oe1_names_what_else_is_there():
    """Three candidate occupants inside 3.8 A, one across a symmetry image."""
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("negative"))
    near = ev["pocket"]["OE1"]
    want = {(c, a): d for c, a, d in E["negative"]["pocket"]}
    have = {(p["comp"], p["atom"]): p for p in near}
    for key, dist in want.items():
        assert key in have, (
            f"{key} is not in the pocket around OE1: "
            + ", ".join(f"{c}/{a} {p['distance_A']}"
                        for (c, a), p in sorted(have.items()))[:400])
        assert abs(have[key]["distance_A"] - dist) < 0.02, (
            f"{key} is at {have[key]['distance_A']} A against {dist}")
    assert have[tuple(E["negative"]["symmetry_partner"])][
        "symmetry_image"] != 0, (
        "the glutamate partner is in the asymmetric unit, so this model's "
        "pocket is not the one the record describes and the symmetry arm "
        "of this control proved nothing")
    assert all(p["partner_b_iso"] is not None for p in near)
    rec = ev["recommendation"]
    assert rec.get("contested_atoms"), (
        "the peak at the outer end of the rise was not reported as "
        "contested although three polar partners sit inside 3.8 A")
    print("  pocket around OE1: "
          + "; ".join(f"{p['chain']}/{p['seqid']} {p['comp']} {p['atom']} "
                      f"{p['distance_A']} A B {p['partner_b_iso']}"
                      + (" (symmetry)" if p["symmetry_image"] else "")
                      for p in near[:5]))


# ====================================================================
# Control 2: proline, refused on identity, before any density
# ====================================================================

def test_proline_is_refused_with_no_map_at_all():
    """With `maps=None` the refusal is still the ring one.

    A residue that is not a ring and is given no map is refused too, for
    a different reason: that its deletion would rest on nothing stated.
    The two refusals differ, which shows that the ring test runs first.
    """
    st = _synth()
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        pro = _synth_residue(st, "PRO")
        with pytest.raises(S.RingClosesOnMainChain) as exc:
            S.truncate(_synth_path(), str(out), chain="A", seqid=pro.seqid.num,
                       keep_through="CB", maps=None)
        assert "CA-CB" in str(exc.value) and "N-CD" in str(exc.value), (
            f"the refusal does not name the bonds that close the ring: "
            f"{exc.value}")
        print(f"  PRO A/{pro.seqid.num}: {str(exc.value)[:160]}")

        lys = _synth_residue(st, "LYS")
        with pytest.raises(S.EvidenceNotDeclared):
            S.truncate(_synth_path(), str(out), chain="A", seqid=lys.seqid.num,
                       keep_through="CE", maps=None)
        assert not list(out.glob("*.cif")), (
            f"a refused truncation wrote {[p.name for p in out.iterdir()]}")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_proline_refusal_reads_no_density():
    """Shown with a map that raises if it is sampled."""
    st = _synth()
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    trip = TripwireMap()
    try:
        pro = _synth_residue(st, "PRO")
        with pytest.raises(S.RingClosesOnMainChain):
            S.truncate(_synth_path(), str(out), chain="A", seqid=pro.seqid.num,
                       keep_through="CB", maps=trip)
        assert trip.samples == 0, (
            f"the map was sampled {trip.samples} time(s) before the ring "
            f"refusal, so the refusal does not come first")
        print(f"  the tripwire map was sampled {trip.samples} times before "
              f"the refusal")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_tripwire_would_fire_on_a_residue_that_is_not_refused():
    """Negative control for the control above.

    Zero samples shows an ordering only if sampling would otherwise have
    happened. The same map on a lysine is sampled, so the zero is about
    proline and not about the map never being used.
    """
    st = _synth()
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    trip = TripwireMap()
    try:
        lys = _synth_residue(st, "LYS")
        with pytest.raises(AssertionError) as exc:
            S.truncate(_synth_path(), str(out), chain="A", seqid=lys.seqid.num,
                       keep_through="CE", maps=trip)
        assert "density was sampled" in str(exc.value)
        assert trip.samples == 1, trip.samples
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_proline_recommendation_says_truncation_is_not_available():
    """And the evidence function says the same thing as the operation."""
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("proline"))
    rec = ev["recommendation"]
    assert ev["comp"] == "PRO", ev["comp"]
    assert rec["branch"] == "ring_closes_on_main_chain", rec["branch"]
    assert rec["action"] == S.NOT_AVAILABLE, rec["action"]
    assert ev["ring"]["bonds_on_the_ring"] == ["CA-CB", "N-CD"], ev["ring"]
    print(f"  the proline: ring bonds {ev['ring']['bonds_on_the_ring']}, "
          f"profile "
          + " ".join(f"{r['atom']}:{r['map_2fofc_sigma']}"
                     for r in ev["profile"]))


# ====================================================================
# Control 3: the positive control
# ====================================================================

def test_a_real_decaying_profile_is_identified():
    """A lysine on the case model: a cut point exists and is named.

    The counterpart to the negative control. A module that declined
    everything would
    pass the negative control by refusing to work, and this is what
    separates the two.
    """
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("decaying"))
    rec = ev["recommendation"]
    print("  the decaying lysine: "
          + " ".join(f"{r['atom']}:{r['map_2fofc_sigma']}"
                     for r in ev["profile"]))
    print(f"  branch {rec['branch']}, keep_through {rec.get('keep_through')}, "
          f"remove {rec.get('remove_would_be')}")
    assert ev["monotonic"]["monotonic_outward"] is True, ev["monotonic"]
    assert rec["branch"] == "truncation_candidate", rec["branch"]
    assert rec["action"] == S.CANDIDATE
    assert rec["keep_through"] == "CE", rec
    assert rec["remove_would_be"] == ["NZ"], rec


def test_a_half_carboxylate_is_not_a_cut_point():
    """An aspartate: one oxygen unsupported, the other strong.

    Monotonic, with an unsupported terminal atom, so a rule written on
    the minimum and the decay alone would name a cut. There is none: no
    single cut removes OD2 and nothing else, and removing one oxygen of a
    carboxylate makes a different group rather than a shorter side chain.
    """
    st, maps, lib, ns = _case()
    _res, ev = _case_residue(st, maps, lib, ns, *_site("half_carboxylate"))
    rec = ev["recommendation"]
    print("  the half carboxylate: "
          + " ".join(f"{r['atom']}:{r['map_2fofc_sigma']}"
                     for r in ev["profile"])
          + f" -> {rec['branch']}")
    assert ev["monotonic"]["monotonic_outward"] is True
    assert rec["branch"] == "no_cut_removes_exactly_the_unsupported_atoms"
    assert rec["action"] == S.UNDECIDED
    assert rec["remove_would_be"] == ["OD2"], rec


def test_the_truncation_writes_a_connected_fragment():
    """The positive control, end to end, on the portable fixture.

    A lysine is given a decaying profile by a map stub, the cut point it
    names is passed back to the operation, and the file that comes out is
    measured: one atom row fewer, the residue still present and still
    connected, every mmCIF category still there, and the input untouched.
    """
    st = _synth()
    lys = _synth_residue(st, "LYS")
    rt = _rt("LYS")
    decay = {"N": 2.2, "CA": 2.1, "C": 2.1, "O": 2.0,
             "CB": 2.0, "CG": 1.6, "CD": 1.4, "CE": 1.3, "NZ": 0.3}
    rec, rows, mono = _branch(lys, rt, decay)
    print("  stub profile: "
          + " ".join(f"{r['atom']}:{r['map_2fofc_sigma']}" for r in rows))
    assert mono["monotonic_outward"] is True, mono
    assert rec["branch"] == "truncation_candidate", rec
    assert rec["keep_through"] == "CE", rec

    before = gemmi.cif.read(_synth_path()).sole_block()
    cats_before = sorted(before.get_mmcif_category_names())
    atoms_before = st[0].count_atom_sites()

    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        from depverdict.safety import ReadOnlyGuard
        guard = ReadOnlyGuard()
        record = S.truncate(
            _synth_path(), str(out), chain="A", seqid=lys.seqid.num,
            keep_through=rec["keep_through"],
            maps=StubMap(lys, decay), guard=guard)
        assert guard.verify_unchanged()["intact"], (
            "the input file changed while being read")
        dest = pathlib.Path(record["output"])
        assert dest.is_file(), record
        assert record["atoms_removed"] == ["NZ"], record
        assert record["atom_rows_removed"] == 1, record
        assert record["mmcif_categories_unchanged"] is True, record
        assert record["density_assessed"] is True, record

        after = gemmi.read_structure(str(dest))
        after.setup_entities()
        assert after[0].count_atom_sites() == atoms_before - 1
        cats_after = sorted(gemmi.cif.read(str(dest)).sole_block()
                            .get_mmcif_category_names())
        assert cats_after == cats_before, (
            f"categories changed: lost "
            f"{sorted(set(cats_before) - set(cats_after))}, gained "
            f"{sorted(set(cats_after) - set(cats_before))}")
        kept = next(r for r in after[0]["A"] if r.seqid.num == lys.seqid.num)
        names = {a.name.strip() for a in kept}
        assert "NZ" not in names and "CE" in names, sorted(names)
        g = S._heavy_library_graph(rt)
        assert all(g[a] & names for a in names if a in g), (
            f"an atom is left bonded to nothing that stayed: {sorted(names)}")
        # Every other residue is untouched. A check on the one residue
        # does not establish that: a row delete addresses the file by
        # key, and a wrong key would remove another residue's atom.
        assert sum(1 for ch in after[0] for r in ch) == \
            sum(1 for ch in st[0] for r in ch)
        for ch0, ch1 in zip(st[0], after[0]):
            for r0, r1 in zip(ch0, ch1):
                if r0.seqid.num == lys.seqid.num and ch0.name == "A":
                    continue
                assert len(r0) == len(r1), (
                    f"{ch0.name}/{r0.seqid.num} {r0.name} went from "
                    f"{len(r0)} to {len(r1)} atoms")
        print(f"  wrote {dest.name}: {atoms_before} -> "
              f"{after[0].count_atom_sites()} atoms, "
              f"{len(cats_after)} mmCIF categories unchanged")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_a_truncation_that_removes_nothing_is_refused():
    """Keeping through the outermost atom is a no-op, and says so."""
    st = _synth()
    lys = _synth_residue(st, "LYS")
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        with pytest.raises(S.TruncationRefused) as exc:
            S.truncate(_synth_path(), str(out), chain="A", seqid=lys.seqid.num,
                       keep_through="NZ",
                       without_density_because="a control")
        assert "nothing lies beyond" in str(exc.value)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_an_unknown_atom_name_is_refused_and_names_what_is_there():
    st = _synth()
    lys = _synth_residue(st, "LYS")
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        with pytest.raises(S.TruncationRefused) as exc:
            S.truncate(_synth_path(), str(out), chain="A", seqid=lys.seqid.num,
                       keep_through="CQ",
                       without_density_because="a control")
        assert "CQ" in str(exc.value) and "CE" in str(exc.value)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_a_declared_run_without_a_map_says_so_in_the_record():
    """A truncation declared without a map is recorded as such.

    `density_assessed` is False, the stated reason is kept, and the
    recommendation branch is `density_not_read`.
    """
    st = _synth()
    lys = _synth_residue(st, "LYS")
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        record = S.truncate(
            _synth_path(), str(out), chain="A", seqid=lys.seqid.num,
            keep_through="CE",
            without_density_because="the depositor's own map, not read here")
        assert record["density_assessed"] is False
        assert "not read here" in record["density_not_assessed_because"]
        assert record["evidence"]["recommendation"]["branch"] == \
            "density_not_read", record["evidence"]["recommendation"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ====================================================================
# alternate conformations
# ====================================================================

def test_a_residue_with_two_conformers_says_which_one_was_read():
    """A profile keyed on atom name alone would depend on the row order.

    So the conformer is chosen deterministically, the choice is in the
    record with its reason, and both conformers are named.
    """
    st = _synth()
    gln = _synth_residue(st, ALT_COMP)
    rt = _rt(ALT_COMP)
    ev = S.evidence(st, gln, rt, None, chain_name="A")
    assert ev["alternate_conformations_present"] == ["A", "B"], ev
    assert ev["alternate_conformation_read"] == "A", ev
    assert "none was named" in ev["alternate_conformation_chosen_because"]
    names = [r["atom"] for r in ev["profile"]]
    assert len(names) == len(set(names)), (
        f"the profile lists an atom twice: {names}. Both conformers were "
        f"read into one profile.")
    assert all(r["altloc"] in ("", "A") for r in ev["profile"]), ev["profile"]
    print(f"  {ALT_COMP} carries {ev['alternate_conformations_present']}, "
          f"read {ev['alternate_conformation_read']}, "
          f"{len(names)} atoms")


def test_a_truncation_with_unnamed_conformers_is_refused():
    st = _synth()
    gln = _synth_residue(st, ALT_COMP)
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        with pytest.raises(S.AltlocAmbiguous) as exc:
            S.truncate(_synth_path(), str(out), chain="A",
                       seqid=gln.seqid.num, keep_through="CD",
                       without_density_because="a control")
        assert "A, B" in str(exc.value), exc.value
        assert not list(out.glob("*.cif"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_naming_a_conformer_that_does_not_exist_is_refused():
    """Naming conformer C on a residue carrying A and B selects no row.

    The request is refused by name, with the conformers that exist,
    rather than by a row-count mismatch further on, which would read as a
    fault in the package. Naming a conformer on a residue that has none
    is refused in the same way.
    """
    st = _synth()
    gln = _synth_residue(st, ALT_COMP)
    lys = _synth_residue(st, "LYS")
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        with pytest.raises(S.AltlocAmbiguous) as exc:
            S.truncate(_synth_path(), str(out), chain="A",
                       seqid=gln.seqid.num, keep_through="CD", altloc="C",
                       without_density_because="a control")
        assert "A, B" in str(exc.value), exc.value
        with pytest.raises(S.AltlocAmbiguous) as exc2:
            S.truncate(_synth_path(), str(out), chain="A",
                       seqid=lys.seqid.num, keep_through="CE", altloc="A",
                       without_density_because="a control")
        assert "no alternate conformation" in str(exc2.value), exc2.value
        assert not list(out.glob("*.cif"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_one_conformer_can_be_truncated_and_the_other_is_untouched():
    st = _synth()
    gln = _synth_residue(st, ALT_COMP)
    rt = _rt(ALT_COMP)
    before = {(a.name.strip(), S.measure.altloc_of(a)) for a in gln}
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_sidechain_"))
    try:
        rec = S.truncate(
            _synth_path(), str(out), chain="A", seqid=gln.seqid.num,
            keep_through="CD", altloc="A",
            without_density_because="a control over the conformers")
        after_st = gemmi.read_structure(rec["output"])
        after_st.setup_entities()
        res = next(r for r in after_st[0]["A"]
                   if r.seqid.num == gln.seqid.num)
        after = {(a.name.strip(), S.measure.altloc_of(a)) for a in res}
        gone = before - after
        assert gone == {("OE1", "A"), ("NE2", "A")}, sorted(gone)
        assert ("OE1", "B") in after and ("NE2", "B") in after, sorted(after)
        print(f"  removed {sorted(gone)}, conformer B intact")
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ====================================================================
# the structural predicates, exercised where they can fail
# ====================================================================

def test_the_connectivity_predicate_rejects_a_disconnecting_removal():
    """Negative control for the structural gate.

    With a cut point supplied the removal set is computed to leave a
    connected remainder, so the gate inside `truncate` cannot fire. The
    predicate it calls can, and it is exercised here on the removal that
    the gate exists to refuse: taking CG out of an aspartate while
    keeping both of its oxygens.
    """
    rt = _rt("ASP")
    present = {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"}
    bad = S.remainder_is_connected(rt, present, {"CG"})
    assert bad["connected"] is False, bad
    assert bad["orphaned"] == ["OD1", "OD2"], bad
    good = S.remainder_is_connected(rt, present, {"CG", "OD1", "OD2"})
    assert good["connected"] is True, good
    # An intact ring comes off as a unit, which the stricter reading of
    # "every removed atom is terminal" would refuse. Truncating a
    # tyrosine to CB is an ordinary operation.
    tyr = _rt("TYR")
    ring = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2",
            "CZ", "OH"}
    whole = S.remainder_is_connected(
        tyr, ring, {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"})
    assert whole["connected"] is True, whole
    assert S.descendants(tyr, ring, "CB") == {
        "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"}


def test_descendants_refuses_a_ring_on_the_main_chain():
    """"Beyond" is undefined in a ring, so the question raises rather than
    returning a set a caller would act on."""
    rt = _rt("PRO")
    with pytest.raises(S.RingClosesOnMainChain):
        S.descendants(rt, {"N", "CA", "C", "O", "CB", "CG", "CD"}, "CB")


def test_a_cut_through_a_ring_atom_removes_nothing():
    """A tyrosine cannot be cut at CD1: the rest of the ring reaches CB
    the other way round, so nothing lies beyond it."""
    rt = _rt("TYR")
    present = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2",
               "CZ", "OH"}
    assert S.descendants(rt, present, "CD1") == set()
    assert S.descendants(rt, present, "CZ") == {"OH"}


# ====================================================================
# Control 4: every branch fires
# ====================================================================

def _branch_names_in_the_source() -> set:
    """The branch names `recommend` emits, read out of its own source.

    Read from the module file rather than held as a list here, so a
    branch added later and never demonstrated fails this control.
    """
    f = pathlib.Path(S.__file__)
    if not f.is_file():                                    # pragma: no cover
        pytest.skip(f"NOT A PASS, nothing was compared: {f} could not be "
                    f"read, so the branch names were never collected")
    src = f.read_text()
    body = src[src.index("def recommend("):src.index("def _contested(")]
    return set(re.findall(r'"branch": "([a-z_]+)"', body))


def test_every_recommendation_branch_can_fire():
    """Every branch `recommend` can emit is fired once.

    The names are read out of `recommend`'s own source, so a branch added
    later and never demonstrated fails here. Each is fired from the
    portable fixture or from a residue built in memory, with a map stub,
    so this control runs on a clone with no case data.
    """
    _library_or_skip()
    st = _synth()
    fired = {}

    def fire(label, comp, two, dfc=None, chain="A"):
        res = _synth_residue(st, comp, chain)
        rec, rows, _m = _branch(res, _rt(comp), two, dfc=dfc)
        fired[rec["branch"]] = (comp, label,
                                [(r["atom"], r["map_2fofc_sigma"])
                                 for r in rows])
        return rec

    fire("glycine has no side chain", "GLY", {})
    fire("alanine's side chain is CB alone", "ALA", {"CB": 2.0})
    fire("proline's side chain is a ring on the backbone", "PRO",
         {"CB": 2.0, "CG": 2.0, "CD": 2.0})
    fire("no map was given", "LYS", None)
    fire("every atom is strong", "LYS",
         {"CB": 2.0, "CG": 2.0, "CD": 2.0, "CE": 2.0, "NZ": 2.0})
    fire("support rises at the tip", "GLU",
         {"CB": 0.8, "CG": 0.7, "CD": 0.8, "OE1": 1.6, "OE2": -0.4})
    fire("nothing in the side chain reaches the bar", "LYS",
         {"CB": 0.2, "CG": 0.2, "CD": 0.1, "CE": 0.1, "NZ": 0.1})
    fire("weak but present throughout", "LYS",
         {"CB": 1.0, "CG": 0.9, "CD": 0.8, "CE": 0.8, "NZ": 0.7})
    buried = fire("the unsupported atom is buried under a supported one",
                  "GLU",
                  {"CB": 1.0, "CG": 0.4, "CD": 0.6, "OE1": 0.65,
                   "OE2": 0.62})
    # The reason names each set separately: the unsupported atoms, CG
    # alone here, and the supported atoms beyond them, CD, OE1 and OE2.
    assert buried["unsupported_atoms"] == ["CG"], buried
    assert buried["supported_atoms_beyond_them"] == ["CD", "OE1", "OE2"], \
        buried
    assert "does not support, CG, lie inside CD" in buried["because"], \
        buried["because"]
    fire("one oxygen of a carboxylate is unsupported", "ASP",
         {"CB": 2.0, "CG": 1.5, "OD1": 1.0, "OD2": 0.3})
    fire("support decays to nothing at the tip", "LYS",
         {"CB": 2.0, "CG": 1.6, "CD": 1.4, "CE": 1.3, "NZ": 0.3})

    # A side chain with a hole in it. A lysine modelled as CB and NZ
    # only: NZ cannot be reached from CB through anything in the file, so
    # the profile has a gap and a cut point computed over it would
    # describe the gap rather than the density. Built in memory because
    # no real model here is broken this way.
    broken = gemmi.Residue()
    broken.name = "LYS"
    broken.seqid = gemmi.SeqId("1")
    for i, nm in enumerate(("N", "CA", "C", "O", "CB", "NZ")):
        a = gemmi.Atom()
        a.name = nm
        a.element = gemmi.Element("N" if nm in ("N", "NZ")
                                  else "O" if nm == "O" else "C")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.b_iso, a.occ = 40.0, 1.0
        broken.add_atom(a)
    rec, rows, _m = _branch(broken, _rt("LYS"), {"CB": 2.0, "NZ": 0.2})
    fired[rec["branch"]] = ("LYS", "an inner atom is missing from the model",
                            [(r["atom"], r["map_2fofc_sigma"])
                             for r in rows])
    assert rec["atoms_not_joined_to_cb"] == ["NZ"], rec

    # A component with no CB at all. Built in memory from the library's
    # own atom names, because the portable fixture carries no non-polymer.
    edo = gemmi.Residue()
    edo.name = "EDO"
    edo.seqid = gemmi.SeqId("1")
    for i, nm in enumerate(("C1", "C2", "O1", "O2")):
        a = gemmi.Atom()
        a.name = nm
        a.element = gemmi.Element("C" if nm.startswith("C") else "O")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.b_iso, a.occ = 30.0, 1.0
        edo.add_atom(a)
    rt_edo = _rt("EDO")
    rec, rows, _m = _branch(edo, rt_edo,
                            {"C1": 2.0, "C2": 2.0, "O1": 2.0, "O2": 2.0})
    fired[rec["branch"]] = ("EDO", "a cryoprotectant has no CB",
                            [(r["atom"], r["map_2fofc_sigma"])
                             for r in rows])

    want = _branch_names_in_the_source()
    assert want, "no branch name was found in the source, so nothing was "\
                 "compared"
    print(f"  {len(fired)} of {len(want)} branches fired:")
    for name in sorted(want):
        got = fired.get(name)
        print(f"    {'FIRED ' if got else 'NOT   '} {name:48} "
              + (f"{got[0]}: {got[1]}" if got else ""))
    missing = want - set(fired)
    assert not missing, (
        f"these recommendation branches were not demonstrated: "
        f"{sorted(missing)}. A branch that cannot fire is not a branch; "
        f"add the case that fires it or remove it.")
    extra = set(fired) - want
    assert not extra, (
        f"these branches fired and are not in the source scan: "
        f"{sorted(extra)}. The scan is not reading what recommend() emits.")


def test_the_branch_coverage_check_can_fail():
    """Negative control for the control above.

    The source scan is required to find at least 8 branch names, since a
    pattern that stopped matching would let the coverage check pass over
    an empty set. The set difference the coverage check uses is also
    evaluated here on a fabricated name added to the scanned names.
    """
    want = _branch_names_in_the_source()
    assert len(want) >= 8, (
        f"the source scan found only {sorted(want)}. A scan that stops "
        f"matching makes the coverage check vacuous.")
    fabricated = want | {"a_branch_nobody_demonstrated"}
    assert fabricated - want == {"a_branch_nobody_demonstrated"}, (
        "the comparison the coverage check makes cannot report a gap")
    print(f"  the scan reads {len(want)} branch names out of "
          f"{pathlib.Path(S.__file__).name}")


def test_the_branch_follows_the_map_and_not_the_residue():
    """The same residue, two maps, two branches.

    A recommendation that depends only on the residue would be a label on
    the residue type rather than a reading of the data.
    """
    st = _synth()
    lys = _synth_residue(st, "LYS")
    rt = _rt("LYS")
    strong, _r, _m = _branch(lys, rt, {"CB": 2.0, "CG": 2.0, "CD": 2.0,
                                       "CE": 2.0, "NZ": 2.0})
    decay, _r, _m = _branch(lys, rt, {"CB": 2.0, "CG": 1.6, "CD": 1.4,
                                      "CE": 1.3, "NZ": 0.3})
    gone, _r, _m = _branch(lys, rt, {"CB": 0.2, "CG": 0.2, "CD": 0.1,
                                     "CE": 0.1, "NZ": 0.1})
    got = [strong["branch"], decay["branch"], gone["branch"]]
    assert len(set(got)) == 3, got
    print(f"  one lysine, three maps, three branches: {got}")


def test_the_recommendation_quotes_the_numbers_it_rests_on():
    """The reason is derived, so it carries the values that produced it."""
    st = _synth()
    lys = _synth_residue(st, "LYS")
    rec, _rows, _m = _branch(lys, _rt("LYS"),
                             {"CB": 2.0, "CG": 1.6, "CD": 1.4, "CE": 1.3,
                              "NZ": 0.3})
    assert "0.30" in rec["because"], rec["because"]
    assert "NZ at 0.30" in rec["because"], rec["because"]
    assert "CE" in rec["because"], rec["because"]


if __name__ == "__main__":                                 # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
