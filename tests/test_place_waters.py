#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.refine.place_waters.

What each arm establishes:

  * **Every class fires.** The classes are parsed out of the module's own
    source as its `CLASS_*` constants, `CLASSES` must list exactly those, and
    every one must be produced by a demonstration here. A class that is added
    and not exercised fails this file.
  * **The side-chain class is the negative control.** A lobe 1.80 Angstrom
    from a phenylalanine CG must be refused and the refusal must name that
    class: a water placed there does not clash, so no later check would
    catch it.
  * **A lobe justified only by a residue in the disputed window is refused.**
    The window is the caller's (`WINDOW` here, invented): residue numbers
    where two models of the same protein assign different residues, and a
    water hydrogen bonded only to a residue of unsettled identity has no
    established partner. The arm beside it shows that the rule does not fire
    when a partner outside the window supports the same site, which
    distinguishes the refusal from a ban on the window, and another that the
    default window is empty, so the rule refuses nothing unless asked.
  * **The writer's assertions fail on demand.** Two are forced: an append
    that appends nothing, and an append that also moves an atom that was
    already there. Both must refuse and publish nothing.
  * **Map currency is measured and its absent case is not a pass.**

Not covered: a recovery rate. Whether placement recovers real waters is
measured by a deleted-water control, in which a solved structure's waters are
removed, the map is recomputed from the depleted model and the operation is
asked to put them back. That control needs REFMAC, a reflection file and
coordinates held outside this repository. The arms here are unit controls
and not a benchmark.

The fixture. `tests/synthetic/synthetic.cif` models the main chain and CB and
nothing further: 376 atoms over 76 residues. Every residue in it is therefore
incomplete, which makes the "a residue nearby does not model its whole side
chain" branch fire on everything and makes the two proximity classes
indistinguishable. Residues handed to the classifier are therefore built here
from the package's own `SIDECHAIN_ORDER`, and the structure is used only where
real coordinates are needed. The difference map is planted, so each arm is
deterministic. That demonstrates the behaviour of the rules and is not an
error rate on real depositions.

Run: ./.venv/bin/python -I -m pytest tests/test_place_waters.py -q
"""
from __future__ import annotations

import ast
import math
import pathlib

import gemmi
import pytest

from depverdict.refine import place_waters as pw
from depverdict.validate import molprobity

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "tests" / "synthetic" / "synthetic.cif"
SOURCE = ROOT / "depverdict" / "refine" / "place_waters.py"


# --------------------------------------------------------------- the fixture

def structure():
    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    return st


def polar_atom(st):
    """A modelled nitrogen or oxygen out of the fixture, whatever it carries.

    Chosen by element and not by atom name: the fixture models the main chain
    and CB only, so a search by side-chain atom name, such as a serine OG,
    finds nothing in it.
    """
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.element.name in ("N", "O"):
                    return a
    raise AssertionError(f"{MODEL} carries no nitrogen or oxygen")


def empty_site(st, *, bond=2.8, clearance=2.5):
    """A point `bond` A from a polar atom with nothing nearer than `clearance`.

    Searched in a fixed order over the atoms and over a fixed set of
    directions, so the arm is deterministic.

    The first polar atom and a step along +x are not enough: in a structure
    this dense that point lies 1.4 A from another atom, and the lobe finder's
    own 1.2 A exclusion then removes the planted peak. The search therefore
    requires the clearance.
    """
    ns = gemmi.NeighborSearch(st[0], st.cell, 6.0)
    ns.populate()
    steps = [(dx, dy, dz)
             for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
             if (dx, dy, dz) != (0, 0, 0)]
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.element.name not in ("N", "O"):
                    continue
                for dx, dy, dz in steps:
                    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
                    p = gemmi.Position(a.pos.x + bond * dx / norm,
                                       a.pos.y + bond * dy / norm,
                                       a.pos.z + bond * dz / norm)
                    near = [ns.dist(p, m.pos)
                            for m in ns.find_atoms(p, "\0", radius=clearance)]
                    if not near:
                        return a, p
    raise AssertionError(
        f"no point {bond} A from a polar atom of {MODEL} has {clearance} A "
        f"of clearance; this arm cannot be run on this fixture")


def residue(name: str):
    """A residue of this type carrying its whole side chain.

    Built here from the package's own `SIDECHAIN_ORDER` and not taken from
    the fixture, for the reason in the module docstring. Coordinates are not
    used: `_missing_sidechain` compares names, and they are set to the origin
    so nothing here can be read as a geometry.
    """
    r = gemmi.Residue()
    r.name = name
    for n in ("N", "CA", "C", "O") + tuple(pw.SIDECHAIN_ORDER.get(name, ())):
        a = gemmi.Atom()
        a.name = n
        a.element = gemmi.Element(n[0])
        a.pos = gemmi.Position(0.0, 0.0, 0.0)
        r.add_atom(a)
    assert not pw._missing_sidechain(r), (
        f"the {name} built here is itself incomplete, so it cannot stand for "
        f"a complete one")
    return r


def nb(resname, atom, element, distance, *, chain="A", resnum=10,
       mainchain=False, water=False, image=0, b_iso=25.0,
       strip_sidechain=()):
    """One neighbour record of the shape `_neighbourhood` produces.

    `strip_sidechain` removes named side-chain atoms from the residue handed
    to the classifier, which is how the "a residue nearby does not model its
    whole side chain" arm is exercised.
    """
    r = residue(resname)
    if strip_sidechain:
        for n in strip_sidechain:
            for i, a in enumerate(list(r)):
                if a.name.strip() == n:
                    del r[i]
                    break
    return {
        "chain": chain, "resnum": resnum, "icode": "", "resname": resname,
        "atom": atom, "altloc": "", "element": element, "b_iso": b_iso,
        "occ": 1.0, "distance_A": round(distance, 2), "symmetry_image": image,
        "is_mainchain": mainchain, "is_polar": element in pw.POLAR_ELEMENTS,
        "is_water": water, "_res": r,
    }


def lobe(peak=5.0, radius=1.2, volume=6.0, position=(10.0, 10.0, 10.0)):
    return {"peak_sigma": peak, "radius_A": radius, "volume_A3": volume,
            "position": list(position)}


# --------------------------------------------------- one scenario per class

#: An invented disputed window, passed explicitly wherever the rule is under
#: test. The package's default is empty.
WINDOW = (40, 41, 42, 43)


def demonstrations() -> dict:
    """`{class: (record, what the scenario was)}`, one per registered class.

    A function and not a side effect of the tests. Accumulating classes into a
    module global as the tests run would make the coverage arm depend on which
    tests ran, so `-k` on one name would pass it vacuously. Everything is
    produced in one call and the coverage arm calls it too.
    """
    out = {}

    # The side-chain class: 1.80 A from a phenylalanine CG, the geometry of
    # a lobe measured on a real structure.
    out[pw.CLASS_SIDE_CHAIN_DENSITY] = (
        pw.classify(lobe(peak=8.21, radius=2.88, volume=11.3),
                    [nb("PHE", "CG", "C", 1.80, resnum=131),
                     nb("PHE", "CB", "C", 2.60, resnum=131),
                     nb("SER", "OG", "O", 3.00, resnum=119)],
                    3.26),
        "8.21 sigma, 1.80 A from A/131 PHE CG")

    # Bonding distance to a backbone carbonyl is not a water site either, and
    # it is a different mechanism, so it gets a different class.
    out[pw.CLASS_TOO_CLOSE_TO_MODEL] = (
        pw.classify(lobe(peak=7.37, radius=1.4),
                    [nb("LEU", "O", "O", 1.80, resnum=135, mainchain=True),
                     nb("LEU", "N", "N", 2.90, resnum=136, mainchain=True)],
                    2.0),
        "7.37 sigma, 1.80 A from A/135 LEU O, a main-chain atom")

    # A metal-like shell above the floor, which no other class refuses.
    out[pw.CLASS_ION_SUSPECT] = (
        pw.classify(lobe(peak=6.0, radius=1.1),
                    [nb("ASP", "OD1", "O", 2.30, resnum=20),
                     nb("GLU", "OE1", "O", 2.40, resnum=24),
                     nb("SER", "OG", "O", 2.55, resnum=31)],
                    3.0),
        "nearest polar at 2.30 A with 3 polar atoms from 3 residues within "
        "2.6 A")

    # No donor or acceptor in range.
    out[pw.CLASS_UNSUPPORTED] = (
        pw.classify(lobe(peak=9.78, radius=1.3),
                    [nb("LEU", "CD1", "C", 3.60, resnum=6),
                     nb("VAL", "CG2", "C", 4.10, resnum=5)],
                    2.0),
        "9.78 sigma with no nitrogen, oxygen or sulphur in the neighbourhood")

    # A collision with something this water does not hydrogen bond to. The
    # floor above is about bonding distance and says nothing about an oxygen
    # 2.5 A from a carbon, which is 0.7 A inside their van der Waals sum.
    out[pw.CLASS_STERIC_CLASH] = (
        pw.classify(lobe(peak=6.05, radius=1.2),
                    [nb("LYS", "CE", "C", 2.50, resnum=148),
                     nb("SER", "OG", "O", 2.80, resnum=119)],
                    3.0),
        "2.50 A from a lysine CE while hydrogen bonded to a serine OG")

    # A feature larger than one atom.
    out[pw.CLASS_TOO_LARGE] = (
        pw.classify(lobe(peak=6.76, radius=4.04, volume=40.0),
                    [nb("ASN", "OD1", "O", 2.45, resnum=66)],
                    2.0),
        "a lobe reaching 4.04 A from its own peak")

    # Justified only by a residue in the caller's disputed window.
    out[pw.CLASS_DISPUTED_PARTNER] = (
        pw.classify(lobe(peak=4.30, radius=1.2),
                    [nb("ASN", "OD1", "O", 2.80, resnum=43),
                     nb("ASN", "ND2", "N", 3.10, resnum=43)],
                    2.4, disputed=WINDOW),
        "both partners at residue 43")

    # Good geometry, and the best map carries nothing there.
    out[pw.CLASS_WEAK_2FOFC] = (
        pw.classify(lobe(peak=4.0, radius=1.2),
                    [nb("SER", "OG", "O", 2.80, resnum=119)],
                    0.4),
        "2mFo-DFc 0.40 sigma at the site")

    # Below the difference-map cutoff. Reachable because the cutoff is a
    # parameter: a caller searching lower than it accepts gets these back
    # classified rather than dropped.
    out[pw.CLASS_BELOW_CUTOFF] = (
        pw.classify(lobe(peak=2.4, radius=1.1),
                    [nb("SER", "OG", "O", 2.80, resnum=119)],
                    2.0),
        "a 2.40 sigma peak against a 3.0 sigma cutoff")

    # And one that passes everything.
    out[pw.CLASS_WATER_CANDIDATE] = (
        pw.classify(lobe(peak=10.28, radius=1.62, volume=7.8),
                    [nb("SER", "OG", "O", 2.74, resnum=119),
                     nb("SER", "CB", "C", 3.10, resnum=119)],
                    4.69),
        "10.28 sigma, 2.74 A from a serine OG, 2mFo-DFc 4.69 sigma")
    return out


# ----------------------------------------------------------------- the arms

def test_every_registered_class_is_demonstrated():
    """The classes are parsed from the module's own source, so a new class
    is seen here.

    On an empty parse the result is NOT A PASS: finding no `CLASS_*`
    constant means the pattern stopped matching, not that every class is
    covered.
    """
    tree = ast.parse(SOURCE.read_text())
    declared = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id.startswith("CLASS_") \
                    and isinstance(node.value, ast.Constant):
                declared[t.id] = node.value.value
    assert declared, (
        f"no CLASS_* constant was found in {SOURCE}. The pattern stopped "
        f"matching; this is not a pass.")
    assert set(declared.values()) == set(pw.CLASSES), (
        f"CLASSES and the CLASS_* constants disagree. Only in CLASSES: "
        f"{set(pw.CLASSES) - set(declared.values())}; only as a constant: "
        f"{set(declared.values()) - set(pw.CLASSES)}")

    shown = demonstrations()
    for cls in pw.CLASSES:
        assert cls in shown, (
            f"{cls} is registered and no scenario in this file produces it")
        assert shown[cls][0]["class"] == cls, (
            f"the scenario for {cls} produced {shown[cls][0]['class']}")


def test_the_side_chain_lobe_is_refused_and_the_reason_names_the_class():
    """The negative control. A water here would not clash, so no later
    check would catch it."""
    rec, _ = demonstrations()[pw.CLASS_SIDE_CHAIN_DENSITY]
    assert rec["class"] == pw.CLASS_SIDE_CHAIN_DENSITY
    assert rec["class"] not in pw.PLACEABLE
    assert "PHE" in rec["why"] and "131" in rec["why"]
    assert rec["side_chain_that_would_reach_it"] == "A/131 PHE CG"
    assert "would not clash" in rec["why"].lower()


def test_an_incompletely_modelled_side_chain_also_claims_the_lobe():
    """The other half of the side-chain rule: a residue within reach whose
    side chain is not fully modelled is named even when the nearest atom is a
    main-chain one."""
    rec = pw.classify(
        lobe(peak=5.0, radius=1.2),
        [nb("LYS", "O", "O", 1.9, resnum=44, mainchain=True,
            strip_sidechain=("CE", "NZ"))],
        2.5)
    assert rec["class"] == pw.CLASS_SIDE_CHAIN_DENSITY
    named = rec["residues_with_unmodelled_side_chain_atoms"]
    assert named and named[0]["atoms_not_modelled"] == ["CE", "NZ"]
    assert rec["side_chain_that_would_reach_it"] is None, (
        "the nearest atom was a main-chain one, so no side chain reaches it "
        "directly and the record must not claim one does")


def test_a_lobe_with_no_partner_is_refused():
    rec, _ = demonstrations()[pw.CLASS_UNSUPPORTED]
    assert rec["class"] == pw.CLASS_UNSUPPORTED
    assert rec["hydrogen_bond_partners"] == []
    assert "examined here" in rec["why"], (
        "the message must name the neighbourhood it was handed, not a search "
        "radius this function did not apply")


def test_a_lobe_with_no_neighbours_at_all_is_refused():
    """An empty neighbourhood is not a pass. Nothing was found near this
    peak, so nothing justifies it."""
    rec = pw.classify(lobe(peak=6.0), [], 3.0)
    assert rec["class"] == pw.CLASS_UNSUPPORTED
    assert rec["nearest_modelled"] is None


def test_a_lobe_justified_only_by_residues_in_the_window_is_refused():
    """The window lists residue numbers whose identity is unsettled,
    where two models of the same protein assign different residues. A water
    bonded only to such a residue has no established partner."""
    rec, _ = demonstrations()[pw.CLASS_DISPUTED_PARTNER]
    assert rec["class"] == pw.CLASS_DISPUTED_PARTNER
    assert "43" in rec["why"]


def test_the_default_window_is_empty_and_refuses_nothing():
    """Which residues are unsettled is a fact about one structure, so no
    window applies unless the caller names one: the lobe the arm above
    refuses is a candidate under the default."""
    assert pw.DISPUTED_RESIDUES == ()
    assert pw.bars()["disputed_residues"]["value"] == []
    assert pw.bars(WINDOW)["disputed_residues"]["value"] == list(WINDOW)
    rec = pw.classify(lobe(peak=4.30, radius=1.2),
                      [nb("ASN", "OD1", "O", 2.80, resnum=43),
                       nb("ASN", "ND2", "N", 3.10, resnum=43)],
                      2.4)
    assert rec["class"] == pw.CLASS_WATER_CANDIDATE, rec["why"]
    assert rec["justified_only_by_disputed_residues"] is False


def test_assess_and_place_take_the_window():
    """The window reaches the classifier through both entry points, so
    a caller can name it at all."""
    import inspect
    for fn in (pw.assess, pw.place):
        p = inspect.signature(fn).parameters
        assert "disputed" in p, fn.__name__
        assert p["disputed"].default == pw.DISPUTED_RESIDUES, fn.__name__


def test_a_partner_outside_the_disputed_window_rescues_the_same_lobe():
    """The rule is `justified only by`, so it must not fire when a partner
    elsewhere supports the site. This arm distinguishes the refusal from a
    ban on the window."""
    rec = pw.classify(lobe(peak=4.30, radius=1.2),
                      [nb("ASN", "OD1", "O", 2.80, resnum=43),
                       nb("SER", "OG", "O", 3.00, resnum=119)],
                      2.4, disputed=WINDOW)
    assert rec["class"] == pw.CLASS_WATER_CANDIDATE


def test_the_floor_is_applied_to_a_symmetry_mate_too():
    """A water that collides with a symmetry copy collides in the crystal."""
    rec = pw.classify(lobe(peak=6.0),
                      [nb("THR", "OG1", "O", 1.9, resnum=7, image=3)],
                      3.0)
    assert rec["class"] in (pw.CLASS_SIDE_CHAIN_DENSITY,
                            pw.CLASS_TOO_CLOSE_TO_MODEL)
    assert rec["nearest_modelled"]["symmetry_image"] == 3


def test_an_unreadable_best_map_refuses_rather_than_passing():
    """`None` from the 2mFo-DFc map means nothing was measured. It is not a
    good value."""
    rec = pw.classify(lobe(peak=8.0),
                      [nb("SER", "OG", "O", 2.8, resnum=119)], None)
    assert rec["class"] == pw.CLASS_WEAK_2FOFC
    assert rec["map_2fofc_sigma"] is None
    assert "not a pass" in rec["why"]


def test_the_order_puts_the_floor_before_the_size():
    """A misplaced side chain leaves a large lobe. With the size test first
    the phenylalanine case would be classed `too_large`, which is true and
    does not name the phenylalanine. The floor is therefore tested before
    the size."""
    rec = pw.classify(lobe(peak=8.21, radius=2.88),
                      [nb("PHE", "CG", "C", 1.80, resnum=131)], 3.26)
    assert rec["class"] == pw.CLASS_SIDE_CHAIN_DENSITY, (
        "a lobe that is both too close to a side chain and too large must be "
        "reported as side-chain density, which is the actionable mechanism")


def test_every_record_carries_the_numbers_that_decided_it():
    for cls, (rec, _) in demonstrations().items():
        for key in ("peak_sigma", "lobe_radius_A", "map_2fofc_sigma",
                    "bars_applied", "why", "nearest_modelled",
                    "hydrogen_bond_partners"):
            assert key in rec, f"{cls} record has no {key}"
        assert rec["why"], f"{cls} record carries no reason"
        assert rec["bars_applied"]["min_any_atom_A"] == pw.MIN_ANY_ATOM_A


# ---------------------------------------------------------------- the bars

def test_every_bar_names_where_it_came_from():
    for name, entry in pw.bars().items():
        assert "source" in entry, f"{name} does not say where it came from"
        src = entry["source"]
        assert src, f"{name} has an empty source"
        # Applied to every bar, before the split below. A source string is
        # returned to a caller, so it must not name a record the caller
        # cannot open.
        assert "LIVE.md" not in src and "loop/" not in src, (  # shipped-ok: a refusal names the string it refuses
            f"{name} names one of this project's internal records in a "
            f"string the package returns to its caller: {src}")
        if "THIS PROJECT" in src:
            assert entry.get("why"), (
                f"{name} is this project's and gives no reason for its value")
        else:
            # A bar set per structure by the caller is not a published
            # bar, and a source that says so is complete. The accepted
            # forms are listed explicitly, so a bar with no source still
            # fails here.
            assert ("set by the caller" in src
                    or "mmtbx" in src or "watpeak" in src
                    or "state" in src), (
                f"{name} claims a published source that names no document "
                f"and does not say it is set by the caller: {src}")


def test_the_bars_in_the_record_are_the_bars_in_force():
    """The bars in the record are generated from the constants and not
    retyped, so the record cannot report a value the code does not apply."""
    b = pw.bars()
    assert b["peak_sigma_min"]["value"] == pw.PEAK_SIGMA_MIN
    assert b["map_2fofc_min"]["value"] == pw.MAP_2FOFC_MIN
    assert b["h_bond_max_A"]["value"] == pw.H_BOND_MAX_A
    assert b["min_any_atom_A"]["value"] == pw.MIN_ANY_ATOM_A
    assert b["lobe_radius_max_A"]["value"] == pw.LOBE_RADIUS_MAX_A
    assert b["lobe_search"]["sigma"] == pw.PEAK_SIGMA_MIN
    rec = pw.classify(lobe(), [nb("SER", "OG", "O", 2.8, resnum=119)], 2.0)
    assert rec["bars_applied"]["peak_sigma_min"] == \
        b["peak_sigma_min"]["value"]


# ----------------------------------------------------------- map currency

def test_map_currency_with_no_sibling_is_not_measured_and_not_a_pass(tmp_path):
    mtz = tmp_path / "nowhere.mtz"
    mtz.write_bytes(b"not an mtz")
    rec = pw.map_currency(str(MODEL), str(mtz))
    assert rec["status"] == "NOT MEASURED"
    assert rec["current"] is None, (
        "an unestablished currency must be None, because False would read as "
        "a measurement that the map is stale")
    assert "not a pass" in rec["reason"]


def test_map_currency_sees_an_identical_sibling(tmp_path):
    mtz = tmp_path / "refined.mtz"
    mtz.write_bytes(b"placeholder")
    (tmp_path / "refined.cif").write_text(MODEL.read_text())
    rec = pw.map_currency(str(MODEL), str(mtz))
    assert rec["status"] == "MEASURED" and rec["current"] is True
    assert rec["atoms_differing"] == 0
    assert rec["heavy_atoms_compared"] > 0


def test_map_currency_catches_a_moved_atom(tmp_path):
    """A map one round out of date is reported as not current. The arm moves
    16 heavy atoms by 0.3137 A, the size of a difference measured between a
    model and the model its map was computed from."""
    st = structure()
    moved = 0
    for ch in st[0]:
        for r in ch:
            for a in r:
                if moved < 16 and a.element.name != "H":
                    a.pos = gemmi.Position(a.pos.x + 0.3137, a.pos.y, a.pos.z)
                    moved += 1
    assert moved == 16
    mtz = tmp_path / "refined.mtz"
    mtz.write_bytes(b"placeholder")
    st.make_mmcif_document().write_file(str(tmp_path / "refined.cif"))
    rec = pw.map_currency(str(MODEL), str(mtz))
    assert rec["current"] is False
    assert rec["atoms_differing"] == 16
    assert rec["largest_difference_A"] == pytest.approx(0.3137, abs=1e-3)


def test_assess_refuses_a_map_whose_currency_is_unestablished(tmp_path):
    mtz = tmp_path / "x.mtz"
    mtz.write_bytes(b"placeholder")
    with pytest.raises(pw.MapNotCurrent) as e:
        pw.assess(str(MODEL), str(mtz))
    assert "matches_model" in str(e.value)


# ------------------------------------------------- the lobe finder, planted

class PlantedMaps:
    """A real gemmi difference grid with blobs put where this file wants them.

    The grid is real, so `lobes()` runs its own exclusion, its own connected
    grouping and its own symmetry de-duplication. Only the contents are
    chosen. A stub grid would test the stub.
    """

    def __init__(self, st, blobs, *, spacing=0.5, best_sigma=3.0):
        self.path = "planted"
        self.resolution = 2.0
        self.cell = st.cell
        self.spacegroup = st.find_spacegroup()
        g = gemmi.FloatGrid()
        g.setup_from(st, spacing=spacing)
        g.spacegroup = self.spacegroup
        g.set_unit_cell(st.cell)
        g.fill(0.0)
        for pos, height, width in blobs:
            g.set_points_around(gemmi.Position(*pos), radius=width,
                                value=height)
        self.diff = g
        self.best = g
        self._dm, self._ds = 0.0, 1.0
        self._bm, self._bs = 0.0, 1.0
        self._best_sigma = best_sigma

    def assert_matches_model(self, st, tol=0.02, model_path=None):
        return {"planted": True}

    def at(self, pos):
        return self._best_sigma, float(self.diff.interpolate_value(pos))


def test_the_lobe_finder_finds_a_planted_peak_and_measures_it():
    st = structure()
    target, p = empty_site(st)
    where = (p.x, p.y, p.z)
    maps = PlantedMaps(st, [(where, 8.0, 1.0)])
    found = pw.lobes(st, maps)
    assert found["n_lobes"] >= 1
    assert found["n_lobes"] == len(found["lobes"]), (
        "the list returned must not be capped; the denominator depends on it")
    best = found["lobes"][0]
    # Minimum image, not a plain distance. The reported position is the
    # periodic image nearest the atom it is listed beside, so a Euclidean
    # comparison against the planted point can be a whole cell edge out:
    # 95.55 A on a 96 A axis for this fixture.
    here = gemmi.Position(*best["position"])
    d = st.cell.find_nearest_image(here, gemmi.Position(*where)).dist()
    assert d < 1.0, f"the planted peak was reported {d:.2f} A from where it is"
    # The coordinates are finite. The minimum-image comparison above is the
    # one that answers where the peak is.
    assert all(math.isfinite(c) for c in best["position"]), best["position"]
    # And it is reported beside the atom it hydrogen bonds to.
    assert best["nearest_modelled"]["distance_A"] == pytest.approx(
        st.cell.find_nearest_image(here, target.pos).dist(), abs=0.4), (
        "the lobe must be reported beside the atom it hydrogen bonds to")
    assert best["peak_sigma"] >= pw.PEAK_SIGMA_MIN
    assert best["radius_A"] <= pw.LOBE_RADIUS_MAX_A


def test_the_lobe_finder_agrees_with_the_state_brief_it_borrows_from():
    """`orchestrate.state` computes the same lobes and caps its list at 50.
    The primitives and the bars are imported from it and not restated, so
    the totals must agree exactly, and the 50 strongest must agree in peak,
    position and nearest modelled atom."""
    from depverdict.orchestrate import state as st_mod
    st = structure()
    target, p = empty_site(st)
    maps = PlantedMaps(st, [((p.x, p.y, p.z), 8.0, 1.0)])
    mine = pw.lobes(st, maps)
    theirs = st_mod.unmodelled_positive_density(st, maps)
    assert theirs["n_lobes"]["status"] == "MEASURED"
    assert mine["n_lobes"] == theirs["n_lobes"]["value"], (
        f"this module found {mine['n_lobes']} lobes and orchestrate.state "
        f"found {theirs['n_lobes']['value']} over one map")
    for a, b in zip(mine["lobes"][:50], theirs["lobes"]["value"]):
        assert a["peak_sigma"] == b["peak_sigma"]
        assert a["position"] == b["position"]
        assert a["nearest_modelled"] == b["nearest_modelled"]


def test_lobes_without_a_difference_map_raises_rather_than_returning_none():
    class NoDiff:
        path, diff = "none", None
    with pytest.raises(pw.PlacementError) as e:
        pw.lobes(structure(), NoDiff())
    assert "MISSING" in str(e.value)


# -------------------------------------------------------------- the writer

def planted_assessment(st, n=2) -> dict:
    """An assessment with `n` candidates at real hydrogen-bonding sites.

    Built here and not measured, so the writer is what this exercises.
    """
    polars = []
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.element.name in ("N", "O"):
                    polars.append((ch.name, r.seqid.num, r.name, a))
    step = max(1, len(polars) // (n + 2))
    chosen = polars[::step][:n]
    assert len(chosen) == n, "the fixture has too few polar atoms"
    cands = []
    for i, (cname, num, rname, a) in enumerate(chosen):
        cands.append({
            "class": pw.CLASS_WATER_CANDIDATE,
            "why": "planted by the control",
            "peak_sigma": 7.0 - i, "lobe_radius_A": 1.2, "volume_A3": 6.0,
            "map_2fofc_sigma": 3.0,
            "position": [round(a.pos.x + 2.8, 2), round(a.pos.y, 2),
                         round(a.pos.z, 2)],
            "nearest_modelled": {"chain": cname, "resnum": num,
                                 "resname": rname, "atom": a.name,
                                 "element": a.element.name, "altloc": "",
                                 "distance_A": 2.8, "symmetry_image": 0,
                                 "is_mainchain": False, "b_iso": 30.0},
            "hydrogen_bond_partners": [
                {"chain": cname, "resnum": num, "resname": rname,
                 "atom": a.name, "element": a.element.name,
                 "distance_A": 2.8, "symmetry_image": 0, "b_iso": 30.0}],
            "bars_applied": {"peak_sigma_min": pw.PEAK_SIGMA_MIN,
                             "map_2fofc_min": pw.MAP_2FOFC_MIN,
                             "h_bond_max_A": pw.H_BOND_MAX_A,
                             "min_any_atom_A": pw.MIN_ANY_ATOM_A,
                             "lobe_radius_max_A": pw.LOBE_RADIUS_MAX_A},
        })
    return {
        "model": str(MODEL), "map": "planted", "resolution_A": 2.0,
        "map_frame": {},
        "map_currency": {"status": "MEASURED", "current": True},
        "map_currency_declared_unverified": False,
        "bars": pw.bars(), "lobes_found": len(cands),
        "lobes_classified": len(cands), "lobe_search": {},
        "counts_by_class": {pw.CLASS_WATER_CANDIDATE: len(cands)},
        "classified": list(cands), "candidates": cands, "cap": None,
        "species_assumption": "PLANTED, and place() must not copy this",
        "what_this_does_not_establish": "",
    }


def test_the_write_adds_exactly_the_waters_and_changes_nothing_else(tmp_path):
    st = structure()
    a = planted_assessment(st, n=3)
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=a, gate=False, prune_clashing=False)
    assert rec["waters_placed"] == 3
    assert rec["atoms_after"] == rec["atoms_before"] + 3
    assert rec["waters_after"] == rec["waters_before"] + 3
    assert rec["mmcif_categories_lost"] == []
    assert rec["mmcif_categories_gained"] == []
    out = pathlib.Path(rec["output"])
    assert out.is_file()
    # The written file is what is measured, not the document in memory.
    after = gemmi.read_structure(str(out))
    after.setup_entities()
    waters = [r for ch in after[0] for r in ch
              if r.name.strip().upper() == "HOH"]
    assert len(waters) == 3
    for r in waters:
        assert len(r) == 1 and r[0].name == "O"
        assert r[0].occ == pytest.approx(pw.START_OCCUPANCY)
        assert pw.B_ISO_MIN <= r[0].b_iso <= pw.B_ISO_MAX
    assert rec["molprobity_gate"]["verdict"] == molprobity.NOT_RUN
    assert "NOTHING was measured" in rec["molprobity_gate"]["why"]


def test_the_record_says_the_species_is_an_assumption(tmp_path):
    st = structure()
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=planted_assessment(st, n=1), gate=False, prune_clashing=False)
    assert rec["species_assumption"] == pw.SPECIES_ASSUMPTION, (
        "the record must carry the OPERATION's own statement, not whatever "
        "the assessment it was handed happened to say")
    assert "ASSUMPTION" in rec["species_assumption"].upper()
    assert all("ASSUMPTION" in p["species"].upper() for p in rec["placed"])
    assert "R-free" in rec["what_this_does_not_establish"]


def test_the_gate_coverage_states_what_the_clashscore_cannot_see(tmp_path):
    """The record states what the gate covers. Adding atoms enlarges the
    clashscore's denominator, so a fall in the clashscore is not evidence
    that no clash was added."""
    st = structure()
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=planted_assessment(st, n=1), gate=False, prune_clashing=False)
    cov = rec["gate_coverage"]
    assert "per 1000 atoms" in cov and "denominator" in cov
    assert "rotamer" in cov
    assert rec["new_clash_contacts_naming_a_placed_water"]["status"] == \
        "NOT MEASURED"


def test_an_append_that_appends_nothing_is_refused(tmp_path, monkeypatch):
    """Negative control for the writer. An append that adds no row is
    forced, and the row-count assertion refuses it and publishes nothing."""
    from depverdict.ligand import edit as edit_mod
    monkeypatch.setattr(edit_mod.AtomSiteEditor, "append",
                        lambda self, values: None)
    st = structure()
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=planted_assessment(st, n=2), gate=False, prune_clashing=False)
    assert "loop went from" in str(e.value)
    assert not list((tmp_path / "out").glob("*.cif"))


def test_an_append_that_moves_an_existing_atom_is_refused(tmp_path,
                                                          monkeypatch):
    """Negative control for the writer, second arm. The operation adds atoms
    and moves none. A row rewritten during the append is not visible to any
    count, so the atoms that were already there are compared as well."""
    from depverdict.ligand import edit as edit_mod
    real = edit_mod.AtomSiteEditor.append

    def sabotage(self, values):
        real(self, values)
        self.set_value(0, "Cartn_x",
                       "%.3f" % (float(self.value(0, "Cartn_x")) + 0.5))

    monkeypatch.setattr(edit_mod.AtomSiteEditor, "append", sabotage)
    st = structure()
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=planted_assessment(st, n=1), gate=False, prune_clashing=False)
    assert "moved" in str(e.value) and "NOTHING WAS PUBLISHED" in str(e.value)
    assert not list((tmp_path / "out").glob("*.cif"))


def test_no_candidate_raises_its_own_type_rather_than_returning_a_record(
        tmp_path):
    """An empty result returned as a record would read as a completed
    operation. Nothing placed is a measurement, and it travels on the
    exception."""
    st = structure()
    a = planted_assessment(st, n=1)
    a["candidates"] = []
    a["counts_by_class"] = {pw.CLASS_SIDE_CHAIN_DENSITY: 1}
    a["lobes_classified"] = 1
    with pytest.raises(pw.NothingToPlace) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=a, gate=False, prune_clashing=False)
    assert "not a failure" in str(e.value)
    assert e.value.record["counts_by_class"]


def test_a_pdb_model_is_refused_because_the_header_would_be_lost(tmp_path):
    st = structure()
    pdb = tmp_path / "model.pdb"
    st.write_pdb(str(pdb))
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(pdb), str(MODEL), str(tmp_path / "out"),
                 assessment=planted_assessment(st, n=1), gate=False, prune_clashing=False)
    assert "not mmCIF" in str(e.value)


def test_the_annotation_that_is_owed_is_stated_either_way(tmp_path):
    """A file with no `_chem_comp` loop cannot declare HOH without adding an
    mmCIF category, which this write asserts it does not do. The record must
    say which of the two states the file is in."""
    st = structure()
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=planted_assessment(st, n=1), gate=False, prune_clashing=False)
    assert isinstance(rec["chem_comp_declared"], bool)
    assert "annotator" in rec["annotation_owed"]


def test_the_steric_clash_names_the_overlap_and_the_partner():
    """A heavy-atom collision with an atom this water does not bond to. The
    radii, the 0.4 A floor and the hydrogen-bond exclusion are
    `refine.contacts`', imported rather than restated, so the quantity is the
    one a validation report counts."""
    from depverdict.refine import contacts as C
    rec, _ = demonstrations()[pw.CLASS_STERIC_CLASH]
    assert rec["class"] == pw.CLASS_STERIC_CLASH
    w = rec["steric_clashes"][0]
    assert w["atom"] == "CE" and w["resnum"] == 148
    expected = C.VDW["C"] + C.VDW["O"] - 2.50
    assert w["overlap_A"] == pytest.approx(expected, abs=0.01)
    assert w["overlap_A"] > C.CLASH_FLOOR


def test_a_hydrogen_bond_is_not_counted_as_a_steric_clash():
    """Without the exclusion every well-placed water collides with the
    partner it is bonded to: `refine.contacts` records that a water bonded to
    a backbone carbonyl oxygen necessarily sits about 2.9 A from that
    carbonyl carbon, 0.35 A inside the sum."""
    rec = pw.classify(lobe(peak=6.0),
                      [nb("SER", "OG", "O", 2.60, resnum=119),
                       nb("SER", "CB", "C", 2.95, resnum=119)],
                      3.0)
    assert rec["class"] == pw.CLASS_WATER_CANDIDATE, rec["why"]


def test_the_disputed_constraint_is_a_field_on_every_record():
    """The constraint is a field on every record as well as a class. A lobe
    justified only by the disputed window can be classed by a more specific
    mechanism, such as a steric clash, so a count of the class alone depends
    on the order of the branches and does not count the constraint."""
    rec = pw.classify(lobe(peak=4.3, radius=1.2),
                      [nb("ASN", "OD1", "O", 2.80, resnum=43),
                       nb("LEU", "CD1", "C", 2.40, resnum=99)],
                      2.4, disputed=WINDOW)
    assert rec["class"] == pw.CLASS_STERIC_CLASH, (
        "the more specific mechanism should win the class")
    assert rec["justified_only_by_disputed_residues"] is True, (
        "and the constraint must still be recorded")
    for cls, (r, _) in demonstrations().items():
        assert "justified_only_by_disputed_residues" in r
        assert "n_hydrogen_bond_partners" in r


def test_place_refuses_a_candidate_justified_only_by_a_disputed_residue(
        tmp_path):
    """`place` applies the check itself, because a caller may supply its own
    assessment."""
    st = structure()
    a = planted_assessment(st, n=1)
    a["candidates"][0]["justified_only_by_disputed_residues"] = True
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=a, gate=False, prune_clashing=False,
                 disputed=WINDOW)
    assert "40, 41, 42, 43" in str(e.value)
    assert not list((tmp_path / "out").glob("*.cif"))


def test_pruning_without_the_gate_is_refused(tmp_path):
    """The prune is driven by the gate's own program, so a request for one
    without the other cannot be met. It is refused with that reason."""
    st = structure()
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                 assessment=planted_assessment(st, n=1),
                 gate=False, prune_clashing=True)
    assert "nothing to prune on" in str(e.value)


def test_the_record_states_what_the_clash_stage_costs(tmp_path):
    """A stage that borrows the gate's instrument costs the gate its
    independence on that quantity, and the record must say so in the run
    where it happened and say the opposite in the run where it did not."""
    st = structure()
    rec = pw.place(str(MODEL), str(MODEL), str(tmp_path / "out"),
                   assessment=planted_assessment(st, n=1),
                   gate=False, prune_clashing=False)
    assert rec["clash_stage"]["ran"] is False
    assert "independent" in rec["clash_stage"]["what_it_costs"]
    assert rec["removed_by_the_clash_stage"] == 0


def test_a_water_named_in_a_new_contact_is_identified_from_the_lines():
    """The prune reads MolProbity's own output. Either side of a line may be
    the water, and where a line names two placed waters the weaker peak is
    the one removed, so the stronger evidence survives and the choice does
    not depend on which side the program printed first."""
    placed = [{"where": "A/324", "peak_sigma": 4.0},
              {"where": "B/294", "peak_sigma": 9.0}]
    before = [" A 10  LEU  HD1  A 11  VAL  HG2  :0.500"]
    after = before + [
        " A 271  GLU  HG2  A 324  HOH  O   :0.631",
        " B 294  HOH  O    A 324  HOH  O   :0.450",
    ]
    hits = pw._waters_named_in_new_contacts(before, after, placed)
    assert {h["where"] for h in hits} == {"A/324"}, (
        "both lines name A/324, and the second names B/294 too; the weaker "
        "peak is the one chosen")
    # A line the input already had is not new.
    assert pw._waters_named_in_new_contacts(after, after, placed) == []


def test_a_metal_contact_is_refused_and_the_reason_says_the_limit():
    """Metal coordination is not exempted from the steric-clash class, and
    the record says so.

    A water in a metal's first coordination shell sits 2.0 to 2.4 A from the
    metal by design. That is a coordinate bond, and it is read here as a van
    der Waals overlap. The refusal is conservative and the reason it gives
    does not apply to such a contact, so the record states the limit and
    carries a flag a reader can search on. The arm uses a water 2.37 A from
    a symmetry-related cadmium.
    """
    rec = pw.classify(lobe(peak=6.12, radius=1.2),
                      [nb("CD", "CD", "Cd", 2.37, chain="E", resnum=1,
                          image=1),
                       nb("SER", "OG", "O", 2.90, resnum=119)],
                      3.0)
    assert rec["class"] == pw.CLASS_STERIC_CLASH
    assert rec["metal_coordination_not_exempted"] is True
    assert "DOES NOT EXEMPT METAL COORDINATION" in rec["why"]
    assert "may be a legitimate first-shell" in rec["why"]
    assert pw.bars()["steric_clash"]["metal_coordination_exempted"] is False


def test_a_non_metal_clash_does_not_claim_the_metal_limit():
    """The other branch: a clash with a non-metal atom does not carry the
    sentence about metal coordination."""
    rec, _ = demonstrations()[pw.CLASS_STERIC_CLASH]
    assert rec["metal_coordination_not_exempted"] is False
    assert "collision and not a bond" in rec["why"]
    assert "METAL" not in rec["why"].upper()
