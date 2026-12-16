#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the ligand layer, in both directions.

A checker that only passes clean files has demonstrated nothing, and a checker
that fires on everything is worse than none. Every case here is therefore
either a planted defect that has to be caught or correct chemistry that has
to go unreported.

  python tests/test_ligands.py        # or: pytest tests/test_ligands.py
"""
from __future__ import annotations

import json
import atexit
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.run import run                                      # noqa: E402
from depverdict.ligand import ccd as ccdmod                         # noqa: E402
from depverdict.ligand import density as dens                       # noqa: E402
from depverdict.ligand import edit                                  # noqa: E402
from depverdict.ligand import graph as gr                           # noqa: E402
from depverdict.ligand import inventory as inv                      # noqa: E402
from depverdict.diagnose.density import Maps                        # noqa: E402

# ---------------------------------------------------------------------------
# Skipping, as distinct from passing or failing
# ---------------------------------------------------------------------------
# Most of these controls compare a model against the wwPDB Chemical Component
# Dictionary, which is reference data that CCP4 ships and that this suite does
# not download. On a machine without it they cannot run, and they skip with
# the reason. A control that could not run is neither a pass nor a failure, so
# a machine without CCP4 does not report a failing gate on correct code.


class Skipped(Exception):
    """This control cannot run on this machine."""


def skip(reason: str):
    """Skip, in a way both this file's own runner and pytest understand."""
    try:
        import pytest
    except ImportError:
        raise Skipped(reason)
    pytest.skip(reason)


def _skip_types() -> tuple:
    out = [Skipped]
    try:
        import _pytest.outcomes
        out.append(_pytest.outcomes.Skipped)
    except Exception:
        pass
    return tuple(out)


def have_ccd() -> bool:
    try:
        ccdmod.shared()
        return True
    except ccdmod.CCDNotFound:
        return False


def need_rdkit():
    """Skip where RDKit is absent, which is a property of the machine.

    A control that failed for want of an optional dependency would report
    the runner and not the code. The skip names what is missing, so the
    absence is visible in the output.
    """
    try:
        import rdkit                                              # noqa: F401
    except ImportError:
        skip("RDKit is not installed on this machine, so the chemistry "
             "this control compares cannot be computed")


def need_ccd():
    if not have_ccd():
        skip("no local Chemical Component Dictionary: set $DEPVERDICT_CCD or "
             "source CCP4. Ligand chemistry cannot be checked without it, and "
             "this control checks ligand chemistry.")


FIX = ROOT / "tests" / "ligand"
MAPS = FIX / "ligand_maps.mtz"
BLOB_MAPS = FIX / "ligand_blob_maps.mtz"
# The scratch directory is per process, so two runs of this file at the same
# time, for example the gate and a manual run, do not remove the directory
# the other is writing into.
# It is outside the source tree. The mutation-coverage scan fingerprints
# tests/ as part of its input set, so scratch written there would change that
# record and would appear as untracked files in the repository.
TMP = (pathlib.Path(tempfile.gettempdir())
       / f"depverdict_ligand_tmp_{os.getpid()}")


def _remove_scratch() -> None:
    """Remove this process's scratch when the interpreter exits.

    Each test clears TMP at its start, which protects it against the previous
    test in the same process and leaves the files of the last one in place.
    This function removes them.

    It is registered with `atexit` rather than called from a pytest fixture,
    because this file is run directly by the gate as well as collected by
    pytest. Errors are ignored, so that a failure to tidy does not turn a
    passing run into a failing one. The directory is per process, so nothing
    else depends on it.
    """
    try:
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
    except Exception:                                        # noqa: BLE001
        pass


atexit.register(_remove_scratch)


def _ensure_fixture():
    if not (FIX / "ligand_clean.cif").is_file():
        subprocess.run([sys.executable,
                        str(ROOT / "tests" / "make_ligand_fixture.py")],
                       check=True, capture_output=True)


PORTABLE = ROOT / "tests" / "portable" / "portable_ligand.cif"


def _ensure_portable_fixture():
    """A model with ligands in it, built without a dictionary.

    The fixture above takes its conformers from the CCD, so a control of
    behaviour with no dictionary cannot use it: on an installation without
    one, its generator fails. This fixture is generated from coordinates
    alone.
    """
    if not PORTABLE.is_file():
        subprocess.run(
            [sys.executable,
             str(ROOT / "tests" / "make_portable_ligand_fixture.py")],
            check=True, capture_output=True)
    return PORTABLE


def _findings(name: str, prefix: str = "ligand") -> list:
    _ensure_fixture()
    r = run(str(FIX / f"ligand_{name}.cif"), "", [])
    return [f for f in r["findings"] if f["check"].startswith(prefix)]


def _fired(name: str, check: str, severity: str = "") -> list:
    return [f for f in _findings(name)
            if f["check"] == check and (not severity
                                        or f["severity"] == severity)]


# ---------------------------------------------------------------------------
# positive controls: planted defects that must be caught
# ---------------------------------------------------------------------------

def test_unknown_atom_name_is_a_blocker():
    """An atom name absent from the CCD entry. OneDep validates names."""
    need_ccd()
    hits = _fired("unknown_atom", "ligand.atom_names", "BLOCKER")
    assert hits, "an atom name not in the CCD must be a BLOCKER"
    assert "X1" in hits[0]["evidence"], hits[0]["evidence"]


def test_wrong_element_is_a_blocker():
    """An element the CCD does not give that atom changes the scattering."""
    need_ccd()
    hits = _fired("wrong_element", "ligand.atom_names", "BLOCKER")
    assert hits, "a wrong element must be a BLOCKER"
    assert "PG" in hits[0]["evidence"] and "CCD says P" in hits[0]["evidence"]


def test_placeholder_code_severity_matches_what_the_archive_accepts():
    """UNL is REQUIRED, not BLOCKER. An unusable code is BLOCKER.

    UNL, UNK and UNX are released CCD components whose purpose is to model
    unidentified density, and OneDep accepts them. The registry defines
    BLOCKER as "OneDep will reject the file", which does not hold for a valid
    file carrying one of them. What is mandatory is the remark saying why the
    compound is unassigned, so the severity is REQUIRED.
    """
    need_ccd()
    hits = _fired("placeholder", "ligand.placeholder_code")
    assert hits, "a placeholder code must be reported"
    assert hits[0]["severity"] == "REQUIRED", hits[0]["severity"]
    assert "depositable" in hits[0]["fix"]

    # A code that is not a released component is not in the depositable set.
    from depverdict.checks import ligand as lc
    assert "LIG" not in lc.DEPOSITABLE_UNKNOWN
    assert "UNL" in lc.DEPOSITABLE_UNKNOWN
    assert "UNX" in lc.DEPOSITABLE_UNKNOWN


def test_missing_named_atom_is_reported_by_name():
    """Not an error on its own, and it must still be visible.

    Disorder is ordinary. The finding exists so that a missing atom is a
    decision rather than an oversight, which is why it is INFO and why it has
    to name the atom.
    """
    need_ccd()
    hits = [f for f in _fired("missing_atom", "ligand.atom_names")
            if "not modelled" in f["summary"]]
    atp = [f for f in hits if "ATP" in f["summary"]]
    assert atp, "a missing CCD atom must be reported"
    assert "N6" in atp[0]["evidence"], atp[0]["evidence"]


def test_undeclared_covalent_link_is_caught_once():
    """Exactly one contact is planted, so exactly one must be reported.

    The check also states, as a finding that measured nothing, which
    components its reactive-group scan could not read. Where RDKit is
    installed the scan reads every component here and that statement is
    absent; where it is not, the statement names what was not scanned.
    """
    need_ccd()
    fired = _fired("covalent", "ligand.undeclared_link")
    hits = [h for h in fired if h.get("measured") is not False]
    coverage = [h for h in fired if h.get("measured") is False]
    assert len(hits) == 1, f"expected one undeclared link, got {len(hits)}: " \
                           f"{[h['summary'] for h in hits]}"
    assert "EOH" in hits[0]["summary"] and "_struct_conn" in hits[0]["summary"]
    import importlib.util
    if importlib.util.find_spec("rdkit") is not None:
        assert coverage == [], [h["summary"] for h in coverage]
    else:
        assert len(coverage) == 1 and "were not scanned" in \
            coverage[0]["summary"], [h["summary"] for h in coverage]


def test_inverted_chirality_is_caught_at_every_centre():
    """The fixture is a mirror image, so every declared centre must invert."""
    need_ccd()
    hits = _fired("inverted", "ligand.chirality", "WARNING")
    assert hits, "a mirror-image ligand must be reported as inverted"
    comp = ccdmod.shared().get("NAG")
    n_centres = len([a for a in comp.atoms if a.stereo in ("R", "S")])
    assert f"{n_centres} stereocentre" in hits[0]["summary"], hits[0]["summary"]


def test_undeclared_component_is_required():
    need_ccd()
    hits = _fired("undeclared", "ligand.declared_as_entity", "REQUIRED")
    assert hits, "a modelled component with no _chem_comp row must be REQUIRED"
    assert "ATP" in hits[0]["summary"]


def test_ligand_in_no_density_is_unsupported():
    need_ccd()
    _ensure_fixture()
    st = gemmi.read_structure(str(FIX / "ligand_void.cif"))
    st.setup_entities()
    m = Maps(str(MAPS))
    m.assert_matches_model(st)
    calc = dens.calculated_map(st, m.best, m.resolution)
    base = dens.residue_baseline(st, m, calc)
    solvent = dens.solvent_baseline(st, m)
    verdicts = {}
    for i in inv.inventory(st):
        verdicts[i.key] = dens.assess_instance(i, st, m, calc, base, solvent)
    void = verdicts["L/ATP9"]
    assert void["verdict"] == "unsupported", void["verdict"]
    assert len(void["absent_atoms"]) == void["n_heavy_atoms"]
    assert void["rscc"] is not None and void["rscc"] < 0.5, void["rscc"]


def test_lost_ligand_raises():
    """The preservation guard raises rather than reports, so a lost ligand
    stops the step and does not depend on the output being read."""
    need_ccd()
    _ensure_fixture()
    st = gemmi.read_structure(str(FIX / "ligand_clean.cif"))
    st.setup_entities()
    before = inv.inventory(st)
    after = [i for i in before if i.code != "ATP"]
    try:
        inv.assert_preserved(before, after, "a made-up step")
    except inv.LigandLost as e:
        assert "ATP" in str(e)
        return
    raise AssertionError("losing a whole ligand must raise LigandLost")


def test_lost_atom_raises():
    need_ccd()
    _ensure_fixture()
    st = gemmi.read_structure(str(FIX / "ligand_clean.cif"))
    st.setup_entities()
    before = inv.inventory(st)
    after = [inv.Instance(chain=i.chain, seqid=i.seqid, icode=i.icode,
                          code=i.code, het_flag=i.het_flag,
                          atoms=[a for a in i.atoms if a.name != "O3G"])
             for i in before]
    try:
        inv.assert_preserved(before, after)
    except inv.LigandLost as e:
        assert "O3G" in str(e), str(e)
        return
    raise AssertionError("losing one ligand atom must raise LigandLost")


def test_unmodelled_blob_is_found_at_the_missing_ligand():
    """A difference blob is found where a ligand was removed from the model."""
    need_ccd()
    _ensure_fixture()
    full = gemmi.read_structure(str(FIX / "ligand_clean.cif"))
    full.setup_entities()
    ligs = inv.inventory(full)
    partial = full.clone()
    for ch in partial[0]:
        if ch.name == "L":
            for k in range(len(ch) - 1, -1, -1):
                if ch[k].name == "ATP":
                    del ch[k]
    _bm = Maps(str(BLOB_MAPS))
    _bm.assert_matches_model(partial)
    b = dens.unmodelled_blobs(partial, _bm, ligands=ligs)
    assert b["available"], b.get("why")
    rows = b["levels"]["3.0sigma"]["blobs"]
    assert rows, "a difference blob at the removed ligand must be found"
    at_lig = [r for r in rows if r.get("at_a_modelled_ligand")]
    assert at_lig, [r.get("nearest_modelled_ligand_A") for r in rows]
    assert at_lig[0]["nearest_modelled_ligand"] == "L/ATP1"
    # The volume test does not refute the blob left by the ligand itself,
    # which has 31 heavy atoms.
    room = dens.room_for(at_lig[0]["volume_A3"], 31)
    assert room["below_capacity_bar"] is False, room


# ---------------------------------------------------------------------------
# negative controls: correct chemistry that must stay quiet
# ---------------------------------------------------------------------------

def test_clean_fixture_has_no_ligand_blockers():
    need_ccd()
    hits = [f for f in _findings("clean")
            if f["severity"] in ("BLOCKER", "REQUIRED", "WARNING")]
    assert not hits, f"the clean fixture must raise nothing: " \
                     f"{[(h['check'], h['summary']) for h in hits]}"


def test_unmodelled_tail_is_not_called_the_wrong_compound():
    """A PG4 with its terminal O unmodelled is ordinary and correct."""
    need_ccd()
    pg4 = [f for f in _findings("clean") if "PG4" in f["summary"]]
    assert pg4, "the unmodelled atom should be recorded"
    assert all(f["severity"] == "INFO" for f in pg4), \
        [(f["severity"], f["summary"]) for f in pg4]


def test_clean_ligands_are_well_ordered_in_their_own_map():
    """Both ligands are in the model the map was calculated from, so every
    atom must be in density. This also guards two map hazards: structure
    factors computed without symmetry, and a calculated map that is not
    resolution-truncated."""
    need_ccd()
    _ensure_fixture()
    st = gemmi.read_structure(str(FIX / "ligand_clean.cif"))
    st.setup_entities()
    m = Maps(str(MAPS))
    m.assert_matches_model(st)
    calc = dens.calculated_map(st, m.best, m.resolution)
    base = dens.residue_baseline(st, m, calc)
    solvent = dens.solvent_baseline(st, m)
    assert base["median"] is not None and base["median"] > 0.95, base["median"]
    for i in inv.inventory(st):
        a = dens.assess_instance(i, st, m, calc, base, solvent)
        assert a["verdict"] == "well_ordered", (i.key, a["verdict"],
                                                a["absent_atoms"])
        assert a["rscc"] > 0.9, (i.key, a["rscc"])


def test_atp_perception_matches_its_own_ccd_definition():
    """Bond perception on ATP's ideal conformer gives exactly the bonds its CCD
    definition declares. At the conventional tolerance of 0.45 A, PA and PB,
    and PB and PG, fall inside the covalent-radii sum plus the tolerance,
    because phosphorus is large. A triphosphate has no P-P bond, and such a
    bond would make a correctly modelled ATP fail to match its own CCD
    definition, so spurious and missed bonds are both asserted absent."""
    need_ccd()
    comp = ccdmod.shared().get("ATP")
    ideal = comp.ideal_coords()
    heavy = [a for a in comp.atoms if a.element != "H"]
    names = [a.name for a in heavy]
    g = gr.graph_from_positions(names, [a.element for a in heavy],
                                [ideal[n] for n in names])
    ref = gr.graph_from_component(comp)
    perceived = {frozenset((names[i], names[j]))
                 for b in g.bonds for i, j in [tuple(b)]}
    declared = {frozenset((ref.names[i], ref.names[j]))
                for b in ref.bonds for i, j in [tuple(b)]}
    assert perceived == declared, {
        "spurious": sorted(tuple(sorted(x)) for x in perceived - declared),
        "missed": sorted(tuple(sorted(x)) for x in declared - perceived)}
    assert gr.match(g, ref), "ATP must match its own CCD graph"


def test_symmetry_ambiguity_is_distinguished_from_real_ambiguity():
    """A sulfate's four oxygens are interchangeable. That ambiguity must not
    block a renaming, because the experiment cannot tell them apart either."""
    need_ccd()
    comp = ccdmod.shared().get("SO4")
    ref = gr.graph_from_component(comp)
    ideal = comp.ideal_coords()
    names = [a.name for a in comp.atoms if a.element != "H"]
    g = gr.graph_from_positions(names, [comp.element_of(n) for n in names],
                                [ideal[n] for n in names])
    cmp_ = gr.compare_by_graph(g, ref)
    assert cmp_["skeleton_matches"] and cmp_["complete"]
    assert cmp_["n_mappings"] > 1, "a sulfate has interchangeable oxygens"
    assert cmp_["ambiguity_is_symmetry_only"] is True
    assert len(cmp_["atoms_assigned_arbitrarily"]) == 4


def test_smiles_resolves_to_its_own_ccd_code():
    """The CCD's own SMILES must resolve back to the CCD's own code, through an
    independently computed InChIKey. This is a cross-check between RDKit's
    chemistry and the archive's, not a self-test of either."""
    need_ccd()
    try:
        import rdkit                                              # noqa: F401
    except ImportError:
        print("  (skipped: RDKit not installed)")
        return
    lib = ccdmod.shared()
    for code in ("ATP", "NAG", "SO4", "GOL"):
        comp = lib.get(code)
        res = lib.codes_for_smiles(comp.smiles())
        assert res["method"] == "inchikey", res
        assert code in res["exact_matches"] + res["skeleton_matches"], \
            (code, res["exact_matches"], res["skeleton_matches"][:5])
    # RDKit returns an empty InChIKey for HEM, the iron porphyrin. The
    # resolver falls back to the heavy-atom formula and says that it did, so
    # a metal-containing component still resolves.
    hem = lib.get("HEM")
    res = lib.codes_for_smiles(hem.smiles())
    assert res["method"] == "formula", res
    assert "HEM" in res["skeleton_matches"], res["skeleton_matches"][:8]
    assert "WEAKER" in res["note"]


def test_mislabelled_ligand_is_identified_and_fixable():
    """End to end: a UNL whose skeleton is a complete ATP."""
    need_ccd()
    _ensure_fixture()
    from depverdict import ligand as L
    r = L.identity(str(FIX / "ligand_placeholder.cif"), expect_code="ATP")
    unl = [x for x in r["ligands"] if x["code"] == "UNL"][0]
    vs = [c for c in unl["against_expected"] if c["code"] == "ATP"][0]
    assert vs["skeleton_matches"] and vs["complete"]
    assert vs["rename_available"], vs
    assert vs["n_atoms_to_rename"] == 0, vs["renaming"]


def test_edit_preserves_every_other_mmcif_category():
    """An edit keeps every mmCIF category it does not change. Writing an
    edited structure through gemmi's model drops the categories that model
    does not hold, among them the source organism, the crystallisation
    conditions, the wavelength and the refinement statistics, and rewrites
    the entity declaration so that the SEQRES is lost. The edit record lists
    any category lost, and the list is required to be empty."""
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    src = FIX / "ligand_placeholder.cif"
    rec = edit.apply(str(src),
                     [{"op": "set_code", "chain": "L", "seqid": 1,
                       "code": "UNL", "to": "ATP"},
                      {"op": "rename_atoms", "chain": "L", "seqid": 1,
                       "code": "ATP"}],
                     str(TMP))
    assert rec["mmcif_categories_lost"] == [], rec["mmcif_categories_lost"]
    before = run(str(src), "", [])
    after = run(rec["output"], "", [])
    new_blockers = (after["counts"].get("BLOCKER", 0)
                    - before["counts"].get("BLOCKER", 0))
    new_required = (after["counts"].get("REQUIRED", 0)
                    - before["counts"].get("REQUIRED", 0))
    assert new_blockers <= 0 and new_required <= 0, (before["counts"],
                                                     after["counts"])
    assert not [f for f in after["findings"]
                if f["check"] == "ligand.placeholder_code"], \
        "the placeholder code should be resolved"
    # A requested code change is a change to the ligand set, so the record
    # reports it as one. `preserved` says what the step did to the ligands and
    # `losses_were_requested` reconciles that against what was asked for, and
    # the pair is what the CLI's exit status follows.
    dd = rec["ligand_diff"]
    assert dd["preserved"] is False, dd["changed"]
    assert dd["changed"] == ["code_changed"], dd["changed"]
    assert dd["losses_were_requested"] is True, dd
    assert dd["code_changed"] == [{"from": "L/UNL1", "to": "L/ATP1"}], \
        dd["code_changed"]
    assert "component code changed" in inv.summarise_diff(dd), \
        inv.summarise_diff(dd)
    assert rec["inputs_unchanged"]["intact"] is True
    # _chem_comp must follow the coordinates, or the file contradicts itself.
    assert any("_chem_comp.id: UNL -> ATP" in n for n in rec["notes"]), \
        rec["notes"]


def test_edit_refuses_an_ambiguous_target():
    """An operation that matched nothing, or matched two residues, must raise."""
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    for op, why in (
            ({"op": "set_code", "chain": "L", "seqid": 99, "to": "ATP"},
             "a seqid that does not exist"),
            ({"op": "remove_atoms", "chain": "L", "seqid": 1,
              "atoms": ["NOPE"]}, "an atom that does not exist"),
            ({"op": "set_occupancy", "chain": "L", "seqid": 1, "to": 1.5},
             "an occupancy above 1")):
        try:
            edit.apply(str(FIX / "ligand_clean.cif"), [op], str(TMP))
        except edit.EditError:
            continue
        raise AssertionError(f"{why} must raise EditError")


def test_restraint_coverage_distinguishes_unknown_from_unchecked():
    """None is not False. Reporting 'not in the library' when there is no
    library would send a user to generate restraints they already have."""
    need_ccd()
    from depverdict.ligand import restraints as R
    cov = R.coverage(["ATP", "UNL"])
    assert cov["available"]
    assert cov["components"]["ATP"]["in_monomer_library"] in (True, None)
    lib = ccdmod.shared()
    if lib.monomer_library is None:
        assert lib.in_monomer_library("ATP") is None
    else:
        assert lib.in_monomer_library("ATP") is True
        assert lib.in_monomer_library("ZZZQ") is False


def test_no_ccd_is_reported_not_skipped():
    """Every dictionary-dependent check reports that it did not run.

    The assertion is made on a whole run rather than on the helper. A helper
    that returns the right finding establishes nothing about the checks that
    call it: a call site can ignore it and return an empty list, and the
    report is then silent in a way indistinguishable from a pass. The run is
    therefore read for every dictionary-dependent check, for the verdict and
    for the coverage line.
    """
    import depverdict.ligand.ccd as c
    from depverdict import run as dcrun

    NEEDS_CCD = {"ligand.component_known", "ligand.atom_names",
                 "ligand.restraint_coverage", "ligand.chirality"}

    saved, orig = c._SHARED, c.find_ccd
    try:
        c._SHARED = None
        c.find_ccd = lambda: None
        res = dcrun.run(str(_ensure_portable_fixture()))
    finally:
        c.find_ccd = orig
        c._SHARED = saved

    by_check = {}
    for f in res["findings"]:
        by_check.setdefault(f["check"], []).append(f["severity"])

    missing = sorted(NEEDS_CCD - set(by_check))
    assert not missing, (
        f"with no dictionary these checks reported nothing at all, which is "
        f"indistinguishable from reporting that all is well: {missing}")

    for name in sorted(NEEDS_CCD):
        assert "UNCHECKED" in by_check[name], (
            f"{name} reported {by_check[name]} with no dictionary; the "
            f"dictionary is an input, so its absence means the check did not "
            f"run, and only UNCHECKED makes the verdict account for it")

    # The severity decides the verdict, which is computed after coverage: a
    # WARNING here would leave the run readable as ready.
    from depverdict import report as rep
    verdict = [l for l in rep.text(res).splitlines() if "VERDICT" in l]
    assert verdict, "no verdict line in the report"
    assert "READY" not in verdict[0] or "NOT READY" in verdict[0], (
        f"a package whose ligand chemistry was never examined reads as "
        f"ready: {verdict[0]}")
    assert "COULD NOT RUN" in verdict[0], (
        f"the verdict does not say how many checks did not run: {verdict[0]}")

    # No finding is attributed to a name the registry does not carry. Such a
    # finding cannot be traced to a check and is not counted in the coverage.
    import depverdict.run  # noqa: F401
    from depverdict.checks.registry import _REGISTRY
    registered = {n for n, _, _ in _REGISTRY}
    stray = sorted(set(by_check) - registered)
    assert not stray, (
        f"finding(s) attributed to unregistered check name(s): {stray}. A "
        f"reader cannot trace them and the coverage count cannot see them.")


def test_linkage_explains_an_absent_linking_atom():
    """An atom absent because a covalent bond took its place is not missing.

    Tested on the logic directly with explicit inputs, because building a
    realistic glycosidic linkage in a synthetic fixture needs a rotation
    search, which this package does not include.

    The commonest case does not reach this code: the CCD flags a sugar's O1
    as a leaving atom, and the name comparison separates those out. This
    covers the rest, where a component is linked through an atom the CCD
    does not flag.
    """
    need_ccd()
    from depverdict.checks import ligand as lc
    comp = ccdmod.shared().get("BGC")
    # C1 is bonded here to a neighbouring residue, so O1 (bonded to C1 in the
    # CCD) is accounted for; O6 is bonded to nothing and stays missing.
    got = lc.explained_by_linkage(comp, ["O1", "O6"], {"C1"})
    assert got == ["O1"], got
    assert lc.explained_by_linkage(comp, ["O1", "O6"], set()) == []
    assert lc.explained_by_linkage(comp, [], {"C1"}) == []


def test_covalent_partners_sees_the_planted_link():
    need_ccd()
    _ensure_fixture()
    from depverdict.checks import ligand as lc
    st = gemmi.read_structure(str(FIX / "ligand_covalent.cif"))
    st.setup_entities()
    insts = inv.inventory(st)
    links = lc.covalent_partners(st, insts)
    eoh = [i for i in insts if i.code == "EOH"][0]
    found = links.get((eoh.chain, eoh.seqid), {})
    assert "O" in found, found
    assert found["O"][0]["partner_is_ligand"] is False
    assert found["O"][0]["distance_A"] < 1.7


def test_ccp4_programs_can_actually_be_run_or_we_say_why():
    """Finding a CCP4 binary on disk is not the same as being able to run it.

    A CCP4 program run directly, without the CCP4 environment, stops with a
    message that names neither CCP4 nor the variable it lacks: refmac5 with
    "Cannot open environ.def", AceDRG with KeyError 'CBIN'. The drivers
    therefore run CCP4 programs through CCP4's own setup script in a
    subshell, from one shared module, and `describe()` reports whether that
    is possible.

    The assertion is that the capability is reported correctly, not that
    CCP4 is installed: on a machine without it, `can_run_ccp4_programs` is
    False and that is the correct answer.
    """
    from depverdict import ccp4
    d = ccp4.describe()
    assert set(d) >= {"ccp4_root", "setup_script",
                      "environment_already_sourced",
                      "can_run_ccp4_programs"}
    if d["ccp4_root"] is None:
        assert d["can_run_ccp4_programs"] is False
        print("  (no CCP4 on this machine, which is reported as such)")
        return
    # With CCP4 present, the programs can be run when a setup script was
    # found or the environment is already sourced, and not otherwise.
    assert d["can_run_ccp4_programs"] == bool(d["setup_script"]
                                              or d["environment_already_sourced"])


def _dict_version(path: pathlib.Path) -> str:
    """The dictionary's own declared version, read from the file."""
    import gzip
    import re
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", errors="replace") as fh:
            for _ in range(4000):
                line = fh.readline()
                if not line:
                    break
                m = re.search(r"_dictionary\.version\s+(\S+)", line)
                if m:
                    return m.group(1).strip("'\"")
    except Exception:
        pass
    return ""


def _pdbx_dictionary():
    """The most current PDBx/mmCIF DDL2 dictionary on this machine.

    Chosen by the version the file declares, not by path order and not by
    modification time. In a CCP4 9 installation, measured 2026-10-08:

        share/libcifpp/mmcif_pdbx.dic          version 5.362, file dated 2024-01-04
        share/pdb-extract-data/..._v5_next.dic.gz version 5.343, file dated 2026-01-16

    The file with the newer modification time declares the older dictionary,
    because the modification time records when CCP4 packaged it. A choice by
    date would select the older standard, so the version is read from the
    file. Both are copies bundled with CCP4 rather than the dictionary the
    wwPDB serves, and the version in use is printed with the result.
    """
    from depverdict import ccp4
    r = ccp4.root()
    if r is None:
        return None
    found = []
    for cand in ("share/libcifpp/mmcif_pdbx.dic",
                 "share/pdb-extract-data/mmcif_pdbx_v5_next.dic.gz",
                 "share/pdb-extract-data/mmcif_pdbx_items.dic"):
        p_ = r / cand
        if p_.is_file():
            found.append((p_, _dict_version(p_)))
    if not found:
        return None

    def key(item):
        v = item[1]
        try:
            return tuple(int(x) for x in v.split("."))
        except ValueError:
            return (0,)

    return max(found, key=key)[0]


def test_edited_file_is_schema_valid_mmcif():
    """An external validator accepts what the edit layer writes.

    The other controls in this suite compare depverdict with itself. This one
    runs `gemmi validate` against the PDBx DDL2 dictionary, a different
    program applying the archive's own schema, so it can detect the edit
    layer writing something structurally wrong that gemmi's reader
    tolerates.

    A planted violation is checked first, in the same run, and the test
    fails if the validator does not report it, so a clean result is one the
    validator was able to withhold.
    """
    need_ccd()
    import subprocess
    _ensure_fixture()
    dic = _pdbx_dictionary()
    if dic is None:
        print("  (skipped: no PDBx dictionary on this machine)")
        return
    exe = shutil.which("gemmi")
    if exe is None:
        from depverdict import ccp4
        r = ccp4.root()
        exe = str(r / "bin" / "gemmi") if r and (r / "bin" / "gemmi").is_file() \
            else None
    if exe is None:
        print("  (skipped: no gemmi executable)")
        return

    version = _dict_version(dic)
    assert version, f"could not read a version from {dic}; the claim that a " \
                    f"file passes schema validation has to name its standard"
    print(f"  (schema: {dic.name} version {version})")

    def validate(path):
        p = subprocess.run([exe, "validate", "-d", str(dic), "--no-mandatory",
                            str(path)], capture_output=True, text=True,
                           timeout=600)
        return p.returncode, (p.stdout + p.stderr).strip()

    if TMP.exists():
        shutil.rmtree(TMP)
    src = FIX / "ligand_placeholder.cif"
    rec = edit.apply(str(src),
                     [{"op": "set_code", "chain": "L", "seqid": 1,
                       "code": "UNL", "to": "ATP"},
                      {"op": "set_occupancy", "chain": "L", "seqid": 1,
                       "to": 0.75},
                      {"op": "add_instance", "code": "EDO", "chain": "L",
                       "centre": [30.0, 40.0, 50.0]}],
                     str(TMP))

    # Positive control first: the validator must reject a planted violation.
    probe = TMP / "probe.cif"
    text = pathlib.Path(rec["output"]).read_text()
    lines = text.splitlines()
    planted = False
    for i, line in enumerate(lines):
        if line.startswith(("ATOM ", "HETATM ")):
            f = line.split()
            f[0] = "NOTANATOM"
            lines[i] = " ".join(f)
            planted = True
            break
    assert planted, "no coordinate line found to plant a violation in"
    probe.write_text("\n".join(lines) + "\n")
    code, out = validate(probe)
    assert code != 0 and "NOTANATOM" in out, (
        "the validator did not complain about a planted violation, so its "
        f"silence on the real file proves nothing: exit {code}, output {out!r}")

    # Now the real file.
    code, out = validate(rec["output"])
    assert code == 0 and not out, (code, out[:2000])
    shutil.rmtree(TMP)


def test_metal_components_match_their_own_ccd_definition():
    """A metal-containing component matches its own CCD definition.

    `graph_from_positions` does not perceive metal coordination, and `match`
    is an induced isomorphism in which a bond present only in the reference
    is a mismatch. `graph_from_component` therefore drops the coordination
    bonds the CCD declares, so that the reference and the perceived graph
    follow the same rule. The comparison reports the exclusion and states
    that it says nothing about the metal.
    """
    need_ccd()
    lib = ccdmod.shared()
    for code in ("HEM", "HEC", "FES", "SF4", "CLA", "B12"):
        comp = lib.get(code)
        if comp is None:
            continue
        ideal = comp.ideal_coords()
        heavy = [a for a in comp.atoms if a.element != "H"]
        names = [a.name for a in heavy]
        if not all(n in ideal for n in names):
            continue
        g = gr.graph_from_positions(names, [a.element for a in heavy],
                                    [ideal[n] for n in names])
        res = gr.compare_by_graph(g, gr.graph_from_component(comp))
        assert res["skeleton_matches"] and res["complete"], (code, res)
        # The exclusion is declared in the result.
        assert res["coordination_bonds_excluded"], code
        assert "says nothing about the metal" in res["limits"], code


def test_formula_parses_both_spellings_and_keeps_cobalt_apart():
    """Two formula spellings, parsed separately because together they are
    ambiguous. A parser that prefers single-letter elements reads "FE3 NI
    S4" as fluorine, iodine and nitrogen and drops the metals, and a greedy
    one reads every "CO" as cobalt."""
    need_ccd()
    from depverdict.ligand.ccd import canonical_formula as cf
    assert cf("C34 H32 Fe N4 O4") == cf("C34H32FeN4O4-2")
    assert cf("FE3 NI S4") == cf("Fe3 Ni S4")
    assert cf("CO") == cf("C O")          # RDKit run-together: C + O
    assert cf("Co") == cf("Co1")          # cobalt
    assert cf("CO") != cf("Co")
    assert cf("O4 S") == "O4S1"


def test_edit_refuses_an_ambiguous_insertion_code():
    """`select` takes the insertion code into account. Two residues with the
    same chain, number and component and different insertion codes are two
    matches, so the ambiguity guard raises rather than one edit changing
    both, and naming the insertion code selects one of them."""
    need_ccd()
    import gemmi as g
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    # Two EDO residues differing only by insertion code.
    src = gemmi.cif.read(str(FIX / "ligand_clean.cif"))
    blk = src.sole_block()
    from depverdict.ligand.edit import AtomSiteEditor
    ed = AtomSiteEditor(blk)
    rows = ed.select("L", 1, "ATP")
    base = {t: ed.value(rows[0], t) for t in ed.tags}
    nid = ed.next_atom_id()
    for k, ic in enumerate(("A", "B")):
        for j in range(3):
            v = dict(base)
            v.update({"id": str(nid + k * 3 + j), "label_comp_id": "EDO",
                      "auth_comp_id": "EDO", "label_atom_id": f"C{j + 1}",
                      "auth_atom_id": f"C{j + 1}", "type_symbol": "C",
                      "auth_seq_id": "77", "label_seq_id": ".",
                      "pdbx_PDB_ins_code": ic, "group_PDB": "HETATM",
                      "Cartn_x": "%.3f" % (5.0 + j), "Cartn_y": "5.000",
                      "Cartn_z": "%.3f" % (5.0 + k * 10)})
            ed.append(v)
    probe = TMP / "icode.cif"
    probe.write_text(src.as_string())

    doc = gemmi.cif.read(str(probe))
    ed2 = AtomSiteEditor(doc.sole_block())
    try:
        ed2.select("L", 77, "EDO")
    except edit.EditError as e:
        assert "2 residues match" in str(e), str(e)
        assert "insertion code" in str(e), str(e)
    else:
        raise AssertionError("two residues differing only by insertion code "
                             "must raise, not be edited together")
    # Naming one of them selects it.
    assert len(ed2.select("L", 77, "EDO", icode="A")) == 3
    shutil.rmtree(TMP)


def test_set_occupancy_refuses_to_double_a_two_altloc_ligand():
    """One occupancy written to every conformer of a two-altloc ligand gives
    a per-atom total of 2.00, which is unphysical, and a check that tests
    occupancy per atom row rather than per atom name does not see it.
    `set_occupancy` therefore refuses unless the conformer is named."""
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    doc = gemmi.cif.read(str(FIX / "ligand_clean.cif"))
    from depverdict.ligand.edit import AtomSiteEditor
    ed = AtomSiteEditor(doc.sole_block())
    rows = ed.select("L", 1, "ATP")
    # Split the ATP into two half-occupancy conformers.
    for r in rows:
        ed.set_value(r, "label_alt_id", "A")
        ed.set_value(r, "occupancy", "0.50")
    src = {t: [ed.value(r, t) for r in rows] for t in ed.tags}
    nid = ed.next_atom_id()
    for k in range(len(rows)):
        v = {t: src[t][k] for t in ed.tags}
        v.update({"id": str(nid + k), "label_alt_id": "B", "occupancy": "0.50"})
        ed.append(v)
    # The input and the output are in separate trees, because
    # `assert_outside_inputs` refuses an output directory inside the
    # directory of an input.
    indir = TMP / "in"
    outdir = TMP / "out"
    indir.mkdir(parents=True, exist_ok=True)
    probe = indir / "altloc.cif"
    probe.write_text(doc.as_string())

    try:
        edit.apply(str(probe), [{"op": "set_occupancy", "chain": "L",
                                 "seqid": 1, "code": "ATP", "to": 1.0}],
                   str(outdir))
    except edit.EditError as e:
        assert "alternative conformations" in str(e), str(e)
        assert "2.00" in str(e), str(e)
    else:
        raise AssertionError("setting one occupancy across two conformers "
                             "must raise")
    # Naming the conformer is accepted. Both conformers are named in the one
    # operation list, because the list is applied as a single transaction and
    # the file it leaves has to be physical: A at 0.6 with B left at 0.50
    # sums to 1.10 on every atom, which OneDep rejects. The control for that
    # refusal is in tests/test_edit_semantics.py.
    rec = edit.apply(str(probe), [{"op": "set_occupancy", "chain": "L",
                                   "seqid": 1, "code": "ATP",
                                   "altloc": "A", "to": 0.6},
                                  {"op": "set_occupancy", "chain": "L",
                                   "seqid": 1, "code": "ATP",
                                   "altloc": "B", "to": 0.4}],
                     str(TMP / "out2"))
    # Likewise for a requested occupancy: an occupancy that changes without
    # an atom moving is one of the changes no atom count would notice, so it
    # clears `preserved` and the record names it.
    dd = rec["ligand_diff"]
    assert dd["preserved"] is False, dd["changed"]
    assert dd["changed"] == ["occupancy_changed"], dd["changed"]
    assert dd["losses_were_requested"] is True, dd
    assert "0.6" in inv.summarise_diff(dd), inv.summarise_diff(dd)
    assert rec["mmcif_categories_lost"] == []
    shutil.rmtree(TMP)


def test_pairing_names_the_ligand_that_actually_went():
    """The position pass of the diff takes candidate pairs in order of
    distance, so the pairing does not depend on the order of the lists. With
    two copies 1 A apart, of which one survives, the copy named as lost is
    the one that went. A greedy walk in list order would name the survivor
    while `preserved` stayed correct."""
    def mk(chain, seqid, code, x):
        return inv.Instance(
            chain=chain, seqid=seqid, icode=" ", code=code,
            atoms=[inv.Atom(name="C1", element="C", occ=1.0, b_iso=20.0,
                            altloc="", x=x, y=0.0, z=0.0),
                   inv.Atom(name="C2", element="C", occ=1.0, b_iso=20.0,
                            altloc="", x=x + 1.5, y=0.0, z=0.0)])
    before = [mk("A", 601, "MPD", 0.0), mk("A", 602, "MPD", 1.0)]
    after = [mk("A", 701, "MPD", 1.0)]          # physically the second one
    d = inv.diff(before, after)
    assert d["preserved"] is False
    lost = [i["key"] for i in d["instances_lost"]]
    assert lost == ["A/MPD601"], lost


def test_unknown_preservation_raises_rather_than_passing():
    """`_ligand_diff` returns `preserved: None`, with a note, when it could
    not run. None is distinct from False and from True, so a comparison that
    did not run is not read as one that found no change."""
    from depverdict.refine import refmac
    d = refmac._ligand_diff("/nonexistent/in.cif", "/nonexistent/out.pdb")
    assert d.get("preserved") is None, d
    assert "not a pass" in (d.get("note") or "").lower(), d
    # Two empty inventories are preserved: `assert_preserved` does not raise.
    try:
        inv.assert_preserved([], [], "a step")
    except inv.LigandLost:
        raise AssertionError("two empty inventories are preserved, not lost")


def test_water_clashes_see_symmetry():
    """`water_clashes` measures each contact through the symmetry image by
    which the neighbour search found it. The distance between the two
    positions in the asymmetric unit, `atom.pos.dist(cra.atom.pos)`, is too
    long for a contact made through a symmetry operator, and the clash would
    be missed. The control reads the function's source for the image-aware
    distance call."""
    import inspect
    from depverdict.refine import contacts
    src = inspect.getsource(contacts.water_clashes)
    assert "find_nearest_pbc_image" in src, \
        "water_clashes must measure through the symmetry image it found"
    assert "mark.image_idx" in src


def test_add_from_smiles_uses_the_ccd_conformer_for_a_known_compound():
    """A SMILES that is in the dictionary uses the dictionary's own
    conformer, because its atom names are the ones deposition validates."""
    need_rdkit()
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    rec = edit.apply(str(FIX / "ligand_clean.cif"),
                     [{"op": "add_instance", "code": "EDO", "chain": "L",
                       "centre": [30.0, 40.0, 50.0], "smiles": "OCCO"}],
                     str(TMP))
    assert any("CCD component EDO" in n for n in rec["notes"]), rec["notes"]
    added = [i for i in rec["inventory_after"] if i["code"] == "EDO"]
    assert len(added) == 1 and added[0]["n_heavy"] == 4, added
    assert rec["mmcif_categories_lost"] == []
    shutil.rmtree(TMP)


def test_add_from_smiles_refuses_a_code_that_belongs_to_something_else():
    """A novel compound is not added under the code of a released component.

    A file that models a new compound under an existing CCD code states that
    it contains a compound it does not contain. Three-character codes
    collide readily: of NV1-NV9 and XX1-XX9, every one is taken.
    """
    need_rdkit()
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    novel = "CC(=O)Nc1ccc(OCC(F)(F)F)cc1"
    lib = ccdmod.shared()
    assert not lib.codes_for_smiles(novel)["exact_matches"], \
        "this control needs a compound that is NOT in the CCD"
    try:
        edit.apply(str(FIX / "ligand_clean.cif"),
                   [{"op": "add_instance", "code": "ATP", "chain": "L",
                     "centre": [30.0, 40.0, 50.0], "smiles": novel}],
                   str(TMP))
    except edit.EditError as e:
        assert "already a CCD component" in str(e), str(e)
        assert "ADENOSINE" in str(e).upper(), str(e)
    else:
        raise AssertionError("modelling a novel compound under an existing "
                             "CCD code must be refused")
    # The refusal says "Nothing was written". The consequence is asserted
    # here, not the sentence.
    assert not list(TMP.glob("**/*_ligands_fixed.cif")), \
        "the refusal wrote a model anyway"
    assert not list(TMP.glob("**/ligand_edits.json")), \
        "the refusal wrote an edit record anyway"
    # The placeholder codes are exempt: modelling under UNL asserts nothing
    # about identity, so it is not a collision, and the refusal is able to
    # recommend UNL.
    from depverdict.ligand import ccd as _c
    assert "UNL" in _c.DEPOSITABLE_UNKNOWN
    from depverdict.checks import ligand as _lc
    assert _lc.DEPOSITABLE_UNKNOWN is _c.DEPOSITABLE_UNKNOWN, \
        "the check and the edit layer must share one list of placeholder codes"


def test_add_from_smiles_generates_a_conformer_for_a_novel_compound():
    """A compound with no CCD entry, the usual case for a novel inhibitor.

    AceDRG produces the restraint dictionary and a 3D conformer in one run, and
    refinement needs the dictionary, so the edit returns both. The conformer is
    chemically correct and carries no information about the bound pose, which
    the record states.
    """
    need_ccd()
    from depverdict.ligand import restraints as R
    if not R.available().get("can_generate_restraints"):
        skip("AceDRG is not available on this machine, so a conformer cannot "
             "be generated from a SMILES. It ships with CCP4.")
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    rec = edit.apply(
        str(FIX / "ligand_clean.cif"),
        [{"op": "add_instance", "code": "UNL", "chain": "L",
          "centre": [30.0, 40.0, 50.0],
          "smiles": "CC(=O)Nc1ccc(OCC(F)(F)F)cc1"}],
        str(TMP))
    added = [i for i in rec["inventory_after"] if i["code"] == "UNL"]
    assert len(added) == 1, rec["inventory_after"]
    # C10 N O2 F3 heavy atoms
    assert added[0]["n_heavy"] == 16, added[0]
    assert rec["mmcif_categories_lost"] == []
    assert rec["inputs_unchanged"]["intact"] is True
    joined = " ".join(rec["notes"])
    assert "restraint dictionary" in joined, rec["notes"]
    assert "no relationship to the one it adopts" in joined, \
        "the record must say the conformer is not a pose"
    assert "AceDRG" in joined

    # The placed molecule must be chemically sane and in one piece.
    import math
    st = gemmi.read_structure(rec["output"])
    st.setup_entities()
    unl = [i for i in inv.inventory(st) if i.code == "UNL"][0]
    g = gr.graph_from_residue_like(unl)
    assert g.element_counts() == {"C": 10, "N": 1, "O": 2, "F": 3}, \
        g.element_counts()
    # The conformer lands on the centre that was asked for, which is the job
    # of `_place_atoms`. The placed coordinates are read back from the output,
    # and the residual allowed is the %.3f rounding of one uniform shift.
    cen = [sum(c[i] for c in g.coords) / len(g.coords) for i in range(3)]
    want = [30.0, 40.0, 50.0]
    assert all(abs(cen[i] - want[i]) < 2e-3 for i in range(3)), (cen, want)

    # The placement is a rigid translation, so every pairwise distance is
    # unchanged by it. Pairwise distances are compared, rather than perceived
    # bond lengths against an upper bound of 2.0 A, because that bound cannot
    # fail: `graph_from_positions` only admits a bond below r_i + r_j + 0.35,
    # so for a C/N/O/F molecule the longest perceivable bond is 1.87 A.
    import itertools
    # From the structured field, not by parsing a note: two different
    # notes contain the words "restraint dictionary", so matching on the
    # text picks whichever comes first.
    gen = rec.get("generated") or []
    assert len(gen) == 1 and gen[0]["component"] == "UNL", gen
    assert gen[0]["source"] == "smiles" and gen[0]["smiles"], gen
    dict_path = gen[0]["dictionary"]
    ref = {}
    rdoc = gemmi.cif.read(dict_path)
    for blk in rdoc:
        for row in blk.find("_chem_comp_atom.",
                            ["atom_id", "type_symbol", "?x", "?y", "?z"]):
            try:
                if gemmi.cif.as_string(row[1]).strip().upper() in ("H", "D"):
                    continue
                ref[gemmi.cif.as_string(row[0]).strip()] = (
                    float(gemmi.cif.as_string(row[2])),
                    float(gemmi.cif.as_string(row[3])),
                    float(gemmi.cif.as_string(row[4])))
            except Exception:
                continue
        if ref:
            break
    placed = {nm: g.coords[i] for i, nm in enumerate(g.names)}
    common = sorted(set(ref) & set(placed))
    assert len(common) == len(placed), (len(common), len(placed))
    worst = 0.0
    for a, b in itertools.combinations(common, 2):
        worst = max(worst, abs(math.dist(ref[a], ref[b])
                               - math.dist(placed[a], placed[b])))
    assert worst < 1e-3, f"placement distorted the conformer by {worst} A"
    lengths = [math.dist(g.coords[i], g.coords[j])
               for b in g.bonds for i, j in [tuple(b)]]
    assert lengths and min(lengths) > 1.0, min(lengths)
    adj, seen, comps = g.adjacency(), set(), 0
    for s0 in range(g.n):
        if s0 in seen:
            continue
        comps += 1
        stack = [s0]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack += list(adj[x])
    assert comps == 1, f"the placed conformer is in {comps} pieces"
    shutil.rmtree(TMP)


def test_add_from_smiles_validates_the_component_code():
    """A component code is validated before anything is generated. AceDRG
    truncates the name it is given to five characters, so under a longer code
    such as MYCPD01 the model would name MYCPD01 and the dictionary would
    define MYCPD, and REFMAC stops on an unknown monomer when it is given
    that dictionary. Such a file passes mmCIF schema validation, so the code
    is refused at the edit."""
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    for bad in ("MYCPD01", "A B", "AT-P", "", "TOOLONGCODE"):
        try:
            edit.apply(str(FIX / "ligand_clean.cif"),
                       [{"op": "add_instance", "code": bad, "chain": "L",
                         "centre": [30.0, 40.0, 50.0], "smiles": "OCCO"}],
                       str(TMP))
        except edit.EditError:
            continue
        raise AssertionError(f"code {bad!r} must be refused")
    assert not list(TMP.glob("**/*_ligands_fixed.cif"))


def test_add_from_smiles_refuses_when_the_collision_guard_cannot_run():
    """A guard that cannot run does not pass.

    With no dictionary the collision guard cannot compare the code with the
    released components. The edit is refused, with what to do instead,
    rather than a novel compound being accepted under the code ATP into a
    file that already holds ATP.
    """
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    import depverdict.ligand.ccd as c
    saved, shared = c.find_ccd, c._SHARED
    try:
        c.find_ccd = lambda: None
        c._SHARED = None
        try:
            edit.apply(str(FIX / "ligand_clean.cif"),
                       [{"op": "add_instance", "code": "ATP", "chain": "L",
                         "centre": [30.0, 40.0, 50.0],
                         "smiles": "CC(=O)Nc1ccc(OCC(F)(F)F)cc1"}],
                       str(TMP))
        except edit.EditError as e:
            assert "could not be loaded" in str(e), str(e)
            assert "UNL" in str(e), "the refusal must say what to do instead"
        else:
            raise AssertionError(
                "with no dictionary the code cannot be checked, so the edit "
                "must be refused rather than written")
        assert not list(TMP.glob("**/*_ligands_fixed.cif"))
    finally:
        c.find_ccd = saved
        c._SHARED = shared


def test_smiles_resolution_accepts_a_connectivity_match():
    """A component's own SMILES is accepted with its own code on a
    connectivity match. Querying CCD components with their own deposited
    SMILES, 7 to 8 percent are absent from `exact_matches`, because RDKit's
    InChIKey differs from the deposited one below the skeleton layer.
    `skeleton_matches` is therefore read as well, so that a user who supplies
    a component's own SMILES with its correct code is not told to model it as
    UNL."""
    need_ccd()
    lib = ccdmod.shared()
    import random
    rng = random.Random(99)
    found = None
    for code in rng.sample(lib.codes(), 400):
        comp = lib.get(code)
        if comp is None or not comp.smiles() or not comp.ideal_coords():
            continue
        try:
            r = lib.codes_for_smiles(comp.smiles())
        except Exception:
            continue
        # The InChIKey skeleton path specifically. The method is required to
        # be `inchikey`, because a component that resolves by heavy-atom
        # formula (GS0 is one) is not a connectivity match, and the note this
        # control reads below distinguishes the two.
        if (r.get("method") == "inchikey"
                and code not in (r["exact_matches"] or [])
                and code in (r["skeleton_matches"] or [])):
            found = (code, comp.smiles())
            break
    if found is None:
        skip("no skeleton-only component in this sample, so there is nothing "
             "to test here")
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    rec = edit.apply(str(FIX / "ligand_clean.cif"),
                     [{"op": "add_instance", "code": found[0], "chain": "L",
                       "centre": [30.0, 40.0, 50.0], "smiles": found[1]}],
                     str(TMP))
    joined = " ".join(rec["notes"])
    assert "connectivity match" in joined, rec["notes"]
    assert any(i["code"] == found[0] for i in rec["inventory_after"]), \
        rec["inventory_after"]
    shutil.rmtree(TMP)


def test_placement_reports_a_clash_and_a_nonsense_centre():
    """The tool places where it is told and does not refuse, so the record
    says what the placement landed on: a clash with an existing atom, or a
    centre outside the unit cell. A centre taken from a blob centroid, or a
    mistyped one, is reported this way."""
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    st = gemmi.read_structure(str(FIX / "ligand_clean.cif"))
    st.setup_entities()
    first = [a for ch in st[0] for r in ch for a in r][0]
    rec = edit.apply(str(FIX / "ligand_clean.cif"),
                     [{"op": "add_instance", "code": "EDO", "chain": "L",
                       "centre": [first.pos.x, first.pos.y, first.pos.z]}],
                     str(TMP / "clash"))
    site = [n for n in rec["notes"] if n.startswith("SITE:")]
    assert site and "THAT IS A CLASH" in site[0], rec["notes"]

    rec = edit.apply(str(FIX / "ligand_clean.cif"),
                     [{"op": "add_instance", "code": "EDO", "chain": "L",
                       "centre": [99999.0, 0.0, 0.0]}],
                     str(TMP / "far"))
    site = [n for n in rec["notes"] if n.startswith("SITE:")]
    assert site and "outside the unit cell" in site[0], rec["notes"]
    shutil.rmtree(TMP)


def test_from_file_plus_centre_says_the_pose_was_moved():
    """Coordinates read from a file are the one source with a relationship to
    the density. When a `centre` is given together with `from_file`, the pose
    is translated to it, and the provenance note says that it was translated
    and that a fitted pose in the file has been discarded."""
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    rec = edit.apply(str(FIX / "ligand_clean.cif"),
                     [{"op": "add_instance", "code": "ATP", "chain": "L",
                       "seqid": 77, "centre": [10.0, 10.0, 10.0],
                       "from_file": str(FIX / "ligand_clean.cif")}],
                     str(TMP))
    added = [n for n in rec["notes"] if "added L/ATP77" in n]
    assert added, rec["notes"]
    assert "TRANSLATED" in added[0], added[0]
    assert "discarded it" in added[0], added[0]
    shutil.rmtree(TMP)


def test_a_refusal_explains_anything_it_left_behind():
    """A refused edit withholds the model and the edit record. An operation
    may have generated something before a later one failed: a conformer from
    a SMILES means AceDRG has run and left a restraint dictionary in
    `out_dir`. That file remains, and `GENERATED_BUT_NOT_APPLIED.json` beside
    it records what it is and which operations were requested."""
    need_ccd()
    from depverdict.ligand import restraints as R
    if not R.available().get("can_generate_restraints"):
        skip("AceDRG is not available on this machine")
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    try:
        edit.apply(str(FIX / "ligand_clean.cif"),
                   [{"op": "add_instance", "code": "UNL", "chain": "L",
                     "centre": [30.0, 40.0, 50.0],
                     "smiles": "CC(=O)Nc1ccc(OCC(F)(F)F)cc1"},
                    {"op": "set_code", "chain": "L", "seqid": 999,
                     "code": "ZZZ", "to": "ATP"}],
                   str(TMP))
    except edit.EditError:
        pass
    else:
        raise AssertionError("the second operation cannot match and must raise")
    # the model and the record are withheld
    assert not list(TMP.glob("*_ligands_fixed.cif"))
    assert not list(TMP.glob("ligand_edits.json"))
    # and what remains is explained
    note = TMP / "GENERATED_BUT_NOT_APPLIED.json"
    assert note.is_file(), sorted(p.name for p in TMP.iterdir())
    rec = json.loads(note.read_text())
    assert rec["generated"] and rec["generated"][0]["component"] == "UNL"
    assert "no model was written" in rec["what_this_is"]
    assert rec["operations_requested"], rec
    shutil.rmtree(TMP)


def test_ambiguous_resolution_is_reported_and_named_honestly():
    """A SMILES that matches several components is reported as matching
    several, with the others named, when the user's code is one of them. The
    match is described by the method that made it: a resolution that fell
    back to the heavy-atom formula is reported as a formula match, which is
    weaker than an InChIKey skeleton match and is not a statement about
    connectivity."""
    need_rdkit()
    need_ccd()
    _ensure_fixture()
    lib = ccdmod.shared()
    hem = lib.get("HEM")
    if hem is None or not hem.smiles():
        skip("HEM is not in this dictionary")
    r = lib.codes_for_smiles(hem.smiles())
    if r.get("method") != "formula" or len(r.get("skeleton_matches") or []) < 2:
        skip("this dictionary does not reproduce the multi-match formula case")
    if TMP.exists():
        shutil.rmtree(TMP)
    rec = edit.apply(str(FIX / "ligand_clean.cif"),
                     [{"op": "add_instance", "code": "HEM", "chain": "L",
                       "centre": [30.0, 40.0, 50.0],
                       "smiles": hem.smiles()}],
                     str(TMP))
    joined = " ".join(rec["notes"])
    assert "FORMULA match only" in joined, rec["notes"][:2]
    assert "not one" in joined, "the other matching components must be named"
    assert "HEB" in joined, joined[:300]
    shutil.rmtree(TMP)


def test_rename_refuses_when_the_symmetry_search_truncated():
    """A rename is refused when the symmetry search was truncated.

    The symmetry conclusion is what licenses permuting atom names. When the
    mapping search reaches its cap, that conclusion rests on an incomplete
    automorphism set, so the rename fails closed and asks for an explicit
    mapping.

    The cap is lowered here rather than a molecule being found that reaches
    the real one. The branch is what is under test, and reaching 256 mappings
    needs a molecule with hundreds of automorphisms, which takes minutes to
    search. Real components do reach the cap: over 600 sampled CCD entries,
    VCH at 35 heavy atoms, WC1 at 30 and 46I at 28 each return exactly 256.
    That measurement was made once and is recorded here.
    """
    need_ccd()
    _ensure_fixture()
    if TMP.exists():
        shutil.rmtree(TMP)
    saved = gr.MATCH_LIMIT
    try:
        # A sulfate has 24 automorphisms, so a cap of 2 truncates instantly.
        gr.MATCH_LIMIT = 2
        comp = ccdmod.shared().get("SO4")
        ideal = comp.ideal_coords()
        names = [a.name for a in comp.atoms if a.element != "H"]
        g = gr.graph_from_positions(
            names, [comp.element_of(n) for n in names],
            [ideal[n] for n in names])
        cmp_ = gr.compare_by_graph(g, gr.graph_from_component(comp))
        assert cmp_["mappings_truncated"], cmp_
        try:
            edit.apply(str(FIX / "ligand_clean.cif"),
                       [{"op": "rename_atoms", "chain": "L", "seqid": 1,
                         "code": "ATP"}],
                       str(TMP))
        except edit.EditError as e:
            assert "hit its limit" in str(e), str(e)
            assert "explicit 'mapping'" in str(e), str(e)
        else:
            raise AssertionError(
                "a truncated symmetry search must refuse the rename, not "
                "treat the conclusion as provisional and rename anyway")
        assert not list(TMP.glob("*_ligands_fixed.cif"))
    finally:
        gr.MATCH_LIMIT = saved
    if TMP.exists():
        shutil.rmtree(TMP)


def test_density_blocker_uses_the_registry_and_says_where_it_lives():
    """The density blocker takes its severity from the registry and comes
    from the ligand route.

    The findings of the ligand report have the shape of the registry's
    `Finding` and take their severity from the registry's `BLOCKER`, so the
    most serious finding the ligand layer produces has one definition.

    The blocker is not produced by `check_deposition`. It comes from
    `--ligands --maps` and from the `check_ligands` and `ligand_density`
    tools. The separation is deliberate. It is asserted here on a run, and
    README.md and AGENT_BRIEF.md are read for a statement of it.
    """
    need_ccd()
    _ensure_fixture()
    from depverdict.checks.registry import BLOCKER, Finding
    from depverdict.ligand.report import full_report
    r = full_report(str(FIX / "ligand_void.cif"), maps=str(MAPS))
    dens_findings = [f for f in r["findings"] if f["check"] == "ligand.density"]
    assert dens_findings, "the void ligand must produce a density finding"
    assert any(f["severity"] == BLOCKER for f in dens_findings)
    # the registry's shape, not a hand-written dict
    expected_keys = set(Finding("x", BLOCKER, "y").as_dict())
    for f in dens_findings:
        assert set(f) == expected_keys, (set(f), expected_keys)

    # The deposition check does not produce it, which the documents state.
    plain = run(str(FIX / "ligand_void.cif"), "", [])
    assert not [f for f in plain["findings"]
                if f["check"] == "ligand.density"], \
        "the ligand density verdict is computed on a different route, so " \
        "check_deposition must not produce one; if this starts passing, " \
        "the docs need updating too"

    # The document arm. Each document is required to state the conclusion
    # ("cannot produce it") and not to give a false reason for it. The
    # phrases "check_deposition" and "cannot produce it" are also present
    # in the false sentence "check_deposition takes no maps and therefore
    # cannot produce it", so that reason is refused explicitly.
    #
    # `check_deposition` accepts `maps`. On the shipped fixture the same 18
    # checks report with and without them, and no ligand-density check
    # appears on either run: the verdict is computed on a different route.
    # The arms below also require the document to say that maps are
    # accepted.
    FALSE_REASONS = ("takes no maps", "take no maps", "accepts no maps")
    for doc in ("GUIDE.md", "AGENT_BRIEF.md"):
        txt = (ROOT / doc).read_text()
        assert "check_deposition" in txt, doc
        assert "cannot produce it" in txt, (
            f"{doc} does not state that check_deposition does not "
            f"produce the ligand density verdict, which is the claim "
            f"this arm and the behavioural arm above together support")
        bad = [q for q in FALSE_REASONS if q in txt]
        assert not bad, (
            f"{doc} gives a false reason {bad}: check_deposition "
            f"accepts `maps`. The true reason is that the verdict is "
            f"computed on a different route, which the behavioural "
            f"arm above measures.")
        assert "accept" in txt.lower(), (
            f"{doc} does not say anywhere that maps are accepted on "
            f"that route, so a reader cannot tell why the verdict is "
            f"absent")


def test_an_unreadable_input_is_reported_not_a_traceback():
    """An input that cannot be read is reported as that, not as a traceback.
    `ReadOnlyGuard.register` digests every input before anything else
    happens, so an unreadable file is met there first. It raises
    `UnreadableInput`, an OSError whose message names the permissions, and
    the command line prints that message and exits 2."""
    import subprocess
    import stat
    model = _ensure_portable_fixture()      # no dictionary needed for this
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    bad = TMP / "unreadable.md"
    bad.write_text("Wavelength 1.23456 A.\n")
    try:
        bad.chmod(0)
        if os.access(bad, os.R_OK):
            skip("cannot make a file unreadable here (running as root?)")
        from depverdict.safety import ReadOnlyGuard, UnreadableInput
        try:
            ReadOnlyGuard().register(str(bad))
        except UnreadableInput as e:
            assert "cannot be read" in str(e), str(e)
            assert "permissions" in str(e).lower(), str(e)
        else:
            raise AssertionError("an unreadable input must raise")
        # and it must be an OSError, so a caller catching that gets it
        assert issubclass(UnreadableInput, OSError)

        # End to end through the CLI: a message, not a traceback. Invoked as
        # a module, because the console script is bin/depverdict on one
        # platform and Scripts/depverdict.exe on another and a path built from
        # one of them is absent on the other.
        r = subprocess.run(
            [sys.executable, "-I", "-m", "depverdict.cli", str(model),
             "--notes", str(bad)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        out = r.stdout + r.stderr
        assert "Traceback" not in out, out[-400:]
        assert "cannot be read" in out, out[-400:]
        assert r.returncode == 2, r.returncode
    finally:
        bad.chmod(stat.S_IRUSR | stat.S_IWUSR)
        shutil.rmtree(TMP)


def test_a_failed_density_lookup_is_recorded_not_dropped():
    """A map lookup that fails inside `waters.triage` is recorded on the
    verdict. The verdict then rests on contacts alone, and its note says that
    the lookup failed and that the verdict is not a statement about the
    density, so a caller who supplied maps can tell they were not used."""
    from depverdict.refine import waters
    rows = [{"resname": "HOH", "chain": "A", "resnum": 1, "n_clashes": 0,
             "worst_clash": 0.0, "rscc": None, "rsrz": None, "ediam": None,
             "owab": 20.0}]

    def broken(chain, resnum):
        raise RuntimeError("map grid not loaded")

    v = waters.triage(rows, model_mean_b=25.0, maps_lookup=broken)[0]
    assert "density_not_available" in v["reasons"], v
    assert "density_lookup_failed" in v["evidence"], v
    assert v["verdict"] == "KEEP"
    assert "FAILED" in v["note"], v["note"]
    assert "not a statement about the density" in v["note"], v["note"]

    # A working lookup adds no such reason and leaves the note empty.
    v2 = waters.triage(rows, model_mean_b=25.0,
                       maps_lookup=lambda c, r: (2.0, 0.1))[0]
    assert "density_not_available" not in v2["reasons"], v2
    assert v2["verdict"] == "KEEP" and not v2["note"], v2


def test_the_most_complete_dictionary_is_chosen_not_the_first_found():
    """The dictionary is chosen by content, not by the order of a path list.

    The first candidate by location on a CCP4 machine is
    $CCP4/share/libcifpp/components.cif. That file is a snapshot bundled with
    libcifpp, not the archive's current dictionary. As of 2026-10-08 it held
    49,897 components, dated 2026-05-09, against 51,389 in the wwPDB file, with
    1,492 components in the archive and absent from the snapshot and none the
    other way. `ligand.component_known` raises a BLOCKER for a code it cannot
    find, so with the snapshot in use a structure containing any of those
    1,492, 0AQ for example, is told that its valid, released component is not
    in the dictionary. The copy with the most components is therefore chosen.
    """
    need_ccd()
    from depverdict.ligand import ccd as c
    cands = c.ccd_candidates()
    if len(cands) < 2:
        skip("only one dictionary on this machine, so there is no choice to "
             "get wrong")
    chosen = c.find_ccd()
    best = max(cands, key=lambda x: x["components"])
    assert chosen == best["path"], (
        f"chose {chosen} with {[x['components'] for x in cands if x['path'] == chosen]} "
        f"over {best['path']} with {best['components']}")
    # An explicit choice through $DEPVERDICT_CCD overrides the content rule.
    other = [x for x in cands if x["path"] != best["path"]][0]
    os.environ["DEPVERDICT_CCD"] = str(other["path"])
    try:
        assert c.find_ccd() == other["path"], \
            "$DEPVERDICT_CCD must override the content rule"
    finally:
        os.environ.pop("DEPVERDICT_CCD", None)
    # `available()` warns when a fuller copy is installed and not in use.
    os.environ["DEPVERDICT_CCD"] = str(other["path"])
    c._SHARED = None
    try:
        a = c.available()
        if other["components"] < best["components"]:
            assert "ccd_staleness_warning" in a, a
            assert "BLOCKER" in a["ccd_staleness_warning"]
    finally:
        os.environ.pop("DEPVERDICT_CCD", None)
        c._SHARED = None


def test_an_unknown_component_names_the_dictionary_it_consulted():
    """"Not in the CCD" is only as current as the file consulted, and a
    component released after that file was built looks exactly like a code
    that does not exist. The blocker therefore says which copy was consulted
    and how old it is. This control asserts that a date is available for the
    copy in use."""
    need_ccd()
    _ensure_fixture()
    r = run(str(FIX / "ligand_clean.cif"), "", [])
    # the clean fixture has no unknown component, so drive the text directly
    from depverdict.checks import ligand as lc
    lib = ccdmod.shared()
    assert lib.get("ZZZQ") is None, "this control needs an absent code"
    date = lc._ccd_date(lib)
    assert date != "date unknown" and len(date) == 10, date


# ---------------------------------------------------------------------------
# The empirical cluster null
# ---------------------------------------------------------------------------
# The blocker is decided against an empirical null, built by placing the
# ligand's own shape in the empty space of the same map, rather than against a
# binomial over independent atoms. The reason is a statement about variance:
# spatial correlation makes clustered samples over-dispersed relative to the
# binomial.
#
# These controls are built from a synthetic field whose correlation length is
# an input, so the truth is known rather than assumed. A control built only
# from the dataset it validates cannot detect that the dataset is wrong, and
# the benchmark measures the same quantity on real maps, where nothing is
# known in advance.


class _StubMaps:
    """Just enough of Maps for cluster_null: a value in sigma at a point."""

    def __init__(self, grid):
        self.grid = grid

    def at(self, pos):
        return (self.grid.interpolate_value(pos), None)


def _correlated_field(corr_A: float, size: int = 60, edge: float = 60.0,
                      seed: int = 1):
    """A Gaussian random field with a known correlation length.

    White noise low-pass filtered in reciprocal space. The correlation length
    is the filter width, so it is an input to the control rather than something
    measured from the output.
    """
    import math
    import numpy as np
    cell = gemmi.UnitCell(edge, edge, edge, 90, 90, 90)
    g = gemmi.FloatGrid(size, size, size)
    g.set_unit_cell(cell)
    g.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    rs = np.random.default_rng(seed)
    white = rs.standard_normal((size, size, size))
    k = np.fft.fftfreq(size, d=edge / size)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    filt = np.exp(-2 * (math.pi * corr_A) ** 2 * (kx**2 + ky**2 + kz**2))
    arr = np.real(np.fft.ifftn(np.fft.fftn(white) * filt)).astype("float32")
    g.array[:] = (arr - arr.mean()) / arr.std()
    return g


def _sparse_structure(edge: float = 60.0, sg: str = "P 1"):
    """One atom in a large cell, so almost the whole cell is empty space."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(edge, edge, edge, 90, 90, 90)
    st.spacegroup_hm = sg
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = "ALA", gemmi.SeqId(1, " ")
    atom = gemmi.Atom()
    atom.name, atom.element = "CA", gemmi.Element("C")
    atom.pos = gemmi.Position(0.5, 0.5, 0.5)
    atom.occ, atom.b_iso = 1.0, 20.0
    res.add_atom(atom)
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    # setup_entities does not populate cell.images, and without them a
    # neighbour search sees the asymmetric unit only: a point 5.778 A from a
    # symmetry image of an atom is then called empty at a clearance of 6.0 A.
    st.setup_cell_images()
    return st


def _lattice_shape(n: int, spacing: float = 1.5):
    """n points at bonding spacing: a ligand's geometry without a ligand."""
    pts = []
    for x in range(10):
        for y in range(10):
            for z in range(10):
                if len(pts) >= n:
                    return pts
                pts.append(gemmi.Position(x * spacing, y * spacing,
                                          z * spacing))
    return pts


def _dispersion_of_independent_points(grid, empty, n, thr, placements,
                                      seed=0):
    """The negative control: n points drawn independently, not as a cluster.

    Same field, same threshold, same count, same number of placements. The only
    thing removed is the spatial clustering, which is the variable under test.
    The binomial assumes exactly this, so the dispersion here is expected at
    about 1, and the comparison with the clustered case rests on that.
    """
    import random
    rng = random.Random(seed)
    counts, total = [], 0
    for _ in range(placements):
        k = 0
        for _ in range(n):
            p = empty.origins[rng.randrange(len(empty.origins))]
            if grid.interpolate_value(p) >= thr:
                k += 1
        counts.append(k)
        total += k
    m = total / (placements * n)
    mean = sum(counts) / len(counts)
    var = sum((c - mean) ** 2 for c in counts) / (len(counts) - 1)
    bv = n * m * (1.0 - m)
    return var / bv if bv > 0 else None


def test_random_rotation_is_uniform_on_so3():
    """Proper rotations, and actually uniform.

    Uniform random Euler angles are not uniform rotations: they pile up near
    the poles. A biased orientation set would narrow the null, which would make
    the blocker fire more often than it should, so this is checked rather than
    assumed. The test is the one that catches the Euler mistake: the z
    component of a rotated unit vector is uniform on [-1, 1] under a uniform
    rotation (Archimedes), and strongly non-uniform under Euler sampling.
    """
    import random
    rng = random.Random(7)
    v = gemmi.Vec3(0, 0, 1)
    zs = []
    for _ in range(4000):
        rot = dens._random_rotation(rng)
        w = rot.multiply(v)
        assert abs(w.length() - 1.0) < 1e-6, "rotation changed the length"
        # orthonormal with determinant +1, not a reflection
        a = rot.multiply(gemmi.Vec3(1, 0, 0))
        b = rot.multiply(gemmi.Vec3(0, 1, 0))
        c = rot.multiply(gemmi.Vec3(0, 0, 1))
        det = (a.x * (b.y * c.z - b.z * c.y)
               - a.y * (b.x * c.z - b.z * c.x)
               + a.z * (b.x * c.y - b.y * c.x))
        assert abs(det - 1.0) < 1e-5, f"determinant {det}, not a rotation"
        zs.append(w.z)
    # ten equal-width buckets on [-1, 1]; uniform means 400 each
    buckets = [0] * 10
    for z in zs:
        buckets[min(9, int((z + 1.0) / 0.2))] += 1
    worst = max(abs(b - 400) for b in buckets)
    assert worst < 110, f"not uniform on SO(3): bucket counts {buckets}"


def test_cluster_placements_are_rigid():
    """Every placement is the same molecule, moved.

    If the rotation were applied wrongly the cluster would be sheared or
    rescaled, and the null would then describe a shape that is not the ligand.
    Every pairwise distance is therefore asserted unchanged across placements.
    """
    import random
    shape = _lattice_shape(12)
    ref = [round(shape[i].dist(shape[j]), 6)
           for i in range(len(shape)) for j in range(i + 1, len(shape))]
    rng = random.Random(3)
    n = len(shape)
    cx = sum(p.x for p in shape) / n
    cy = sum(p.y for p in shape) / n
    cz = sum(p.z for p in shape) / n
    local = [gemmi.Vec3(p.x - cx, p.y - cy, p.z - cz) for p in shape]
    for _ in range(50):
        rot = dens._random_rotation(rng)
        o = gemmi.Position(rng.uniform(0, 50), rng.uniform(0, 50),
                           rng.uniform(0, 50))
        placed = []
        for v in local:
            w = rot.multiply(v)
            placed.append(gemmi.Position(o.x + w.x, o.y + w.y, o.z + w.z))
        got = [round(placed[i].dist(placed[j]), 6)
               for i in range(n) for j in range(i + 1, n)]
        for a, b in zip(ref, got):
            assert abs(a - b) < 1e-4, f"placement is not rigid: {a} vs {b}"


def test_empty_space_origins_are_genuinely_empty():
    """Checked against explicit symmetry expansion, not against itself.

    `EmptySpace.is_empty` uses a gemmi NeighborSearch and a periodic image from
    the mark. Verifying it with the same NeighborSearch would show only that
    the call is deterministic. The control therefore expands the space group's
    operations explicitly, over the 27 neighbouring cells, and takes the true
    minimum distance, which detects a distance measured to image 0 alone.
    """
    st = _sparse_structure(edge=40.0, sg="P 21 21 21")
    # four atoms, deliberately off the special positions
    chain = st[0]["A"]
    for i, (x, y, z) in enumerate([(3.1, 4.2, 5.3), (11.7, 2.4, 19.1),
                                   (25.3, 31.8, 8.6)], start=2):
        res = gemmi.Residue()
        res.name, res.seqid = "ALA", gemmi.SeqId(i, " ")
        a = gemmi.Atom()
        a.name, a.element = "CA", gemmi.Element("C")
        a.pos = gemmi.Position(x, y, z)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
        chain.add_residue(res)
    st.setup_entities()
    st.setup_cell_images()
    clearance = 6.0
    empty = dens.EmptySpace(st, clearance=clearance, n=200, seed=0)
    assert empty.usable, "no empty space found in a nearly empty cell"

    ops = list(gemmi.find_spacegroup_by_name(st.spacegroup_hm).operations())
    atoms = [a.pos for ch in st[0] for r in ch for a in r]
    assert len(atoms) == 4 and len(ops) >= 4, (len(atoms), len(ops))

    def true_min_distance(pos):
        fr = st.cell.fractionalize(pos)
        best = 1e9
        for ap in atoms:
            af = st.cell.fractionalize(ap)
            for op in ops:
                t = op.apply_to_xyz([af.x, af.y, af.z])
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        for dw in (-1, 0, 1):
                            d = st.cell.orthogonalize(gemmi.Fractional(
                                t[0] + du - fr.x, t[1] + dv - fr.y,
                                t[2] + dw - fr.z)).length()
                            if d < best:
                                best = d
        return best

    # Positive direction: every origin is clear.
    for p in empty.origins[:60]:
        d = true_min_distance(p)
        assert d >= clearance - 1e-6, (
            f"EmptySpace returned a point {d:.3f} A from an atom, "
            f"which is inside the {clearance} A clearance")
    # Negative direction: an atom's own position is not empty. Without this
    # arm the control above would pass on a function that returns True for
    # everything.
    for ap in atoms:
        assert not empty.is_empty(ap), "an atom's own position reported empty"


def test_cluster_null_is_over_dispersed_only_when_the_samples_are_clustered():
    """The reasoning behind the empirical null, with a positive and a negative control.

    The claim is that spatial correlation inflates the variance of the
    exceedance count for clustered samples, which is why the binomial is
    anti-conservative for a ligand. Both halves are needed:

      positive  the ligand-shaped cluster over-disperses, and does so more as
                the field's correlation length grows
      negative  the same n points drawn independently from the same field at
                the same threshold stay at about 1, which is what the binomial
                assumes

    Without the negative control this would only show that the estimator
    returns a number above 1, which a bug in the estimator would also do.
    """
    st = _sparse_structure()
    empty = dens.EmptySpace(st, clearance=3.0, n=1500, seed=0)
    assert empty.usable
    n = 28
    shape = _lattice_shape(n)
    got = {}
    for corr in (0.5, 2.5):
        grid = _correlated_field(corr)
        maps = _StubMaps(grid)
        vals = sorted(grid.interpolate_value(p) for p in empty.origins)
        thr = vals[int(0.99 * (len(vals) - 1))]
        null = dens.cluster_null(shape, thr, maps, empty, placements=300,
                                 seed=0)
        assert null["usable"], null.get("why")
        indep = _dispersion_of_independent_points(grid, empty, n, thr, 300)
        got[corr] = (null["dispersion"], indep)

    (d_short, i_short), (d_long, i_long) = got[0.5], got[2.5]
    # Negative control first: independent samples follow the binomial whatever
    # the correlation length. Measured 1.02 and 1.18.
    for name, val in (("short", i_short), ("long", i_long)):
        assert 0.7 <= val <= 1.4, (
            f"independent samples gave dispersion {val:.3f} at {name} "
            f"correlation length. The binomial assumes about 1, so either the "
            f"estimator or this control is wrong, and the positive result "
            f"below means nothing until that is resolved.")
    # Positive control: clustered samples over-disperse, and more so as the
    # correlation length grows. Measured 1.13 at 0.5 A and 5.28 at 2.5 A.
    assert d_long >= 2.0, (
        f"a 28-point cluster in a field correlated over 2.5 A gave dispersion "
        f"{d_long:.3f}. The reasoning behind the empirical null predicts "
        f"clearly over 1, and if this is near 1 the binomial is adequate and "
        f"that reasoning does not hold.")
    assert d_long >= 2.0 * d_short, (
        f"dispersion did not grow with correlation length: {d_short:.3f} at "
        f"0.5 A against {d_long:.3f} at 2.5 A. A dose response is the part of "
        f"this that cannot be produced by a constant bias in the estimator.")


def test_cluster_null_cannot_see_where_the_ligand_is():
    """The null uses the shape and the map's empty space, never the position.

    This is the circularity check. If the null were computed from anything
    about where the ligand sits, moving the ligand would change it, and the
    displacement arm of the benchmark would be measuring its own null. Moving
    the whole shape leaves the null bit-identical.
    """
    st = _sparse_structure()
    empty = dens.EmptySpace(st, clearance=3.0, n=1500, seed=0)
    grid = _correlated_field(1.5)
    maps = _StubMaps(grid)
    shape = _lattice_shape(20)
    vals = sorted(grid.interpolate_value(p) for p in empty.origins)
    thr = vals[int(0.99 * (len(vals) - 1))]
    here = dens.cluster_null(shape, thr, maps, empty, placements=200, seed=0)
    moved = [gemmi.Position(p.x + 17.3, p.y - 11.9, p.z + 6.4) for p in shape]
    there = dens.cluster_null(moved, thr, maps, empty, placements=200, seed=0)
    assert here["usable"] and there["usable"]
    for k in ("counts_sorted", "mean", "variance", "dispersion",
              "per_point_exceedance"):
        assert here[k] == there[k], (
            f"the null changed when the ligand moved, on {k}: "
            f"{here[k]} against {there[k]}. It must depend on the shape and "
            f"the map's empty space only.")
    # Rotating the whole shape does not change the null either, but this
    # half is distributional and not exact: exact equality would fail on the
    # control's own sampling noise. Composing a fixed pre-rotation with the
    # placement rotations re-orders which orientations the fixed seed visits,
    # so the realised counts differ while the distribution does not.
    #
    # Measured over six pre-rotations: spread 0.085 at 200 placements and
    # 0.026 at 1000, around a mean of 0.165. The bar is 0.08 at 1000, three
    # times the observed spread. It still catches a placement routine that
    # computes a rotation and does not apply it, because the shape and the
    # pre-rotated shape would then each sample one orientation rather than
    # the sphere.
    import random
    means = [dens.cluster_null(shape, thr, maps, empty,
                               placements=1000, seed=0)["mean"]]
    for seed in range(5):
        rot = dens._random_rotation(random.Random(100 + seed))
        turned = [gemmi.Position(*(rot.multiply(gemmi.Vec3(p.x, p.y, p.z))))
                  for p in shape]
        means.append(dens.cluster_null(turned, thr, maps, empty,
                                       placements=1000, seed=0)["mean"])
    spread = max(means) - min(means)
    assert spread <= 0.08, (
        f"the null depends on how the shape was oriented before placement, "
        f"spread {spread:.3f} over {len(means)} pre-rotations against a "
        f"sampling spread of 0.026. The placements are not covering "
        f"orientations: means {[round(m, 3) for m in means]}")


def test_binomial_fallback_is_reported_not_hidden():
    """When no empirical null could be built, the record says which rule ran.

    A threshold whose meaning differs between runs gives verdicts that cannot
    be compared across them, so the method is carried in the verdict rather
    than inferred from the code version.
    """
    unusable = {"usable": False, "why": "only 3 placements fitted"}
    out = dens.consistent_with_solvent(20, 0, 0.01, null=unusable)
    assert out["method"].startswith("binomial"), out["method"]
    assert "3 placements" in out["why_not_empirical"], out
    # and with no null argument at all, still named
    bare = dens.consistent_with_solvent(20, 0, 0.01)
    assert bare["method"].startswith("binomial"), bare["method"]
    # the empirical branch names itself and its sample size
    usable = {"usable": True, "counts_sorted": [0] * 150 + [1] * 50,
              "mean": 0.25, "max": 1, "dispersion": 1.4}
    emp = dens.consistent_with_solvent(20, 0, 0.01, null=usable)
    assert emp["method"].startswith("empirical"), emp["method"]
    assert "200 placements" in emp["method"], emp["method"]
    assert emp["null_dispersion_vs_binomial"] == 1.4


def test_empirical_p_value_is_bounded_and_oriented():
    """The p-value runs the right way, and cannot be zero on a finite sample.

    `consistent` means indistinguishable from solvent, which is the BLOCKER.
    An observation at the bottom of the null therefore blocks, and one above
    everything the null produced does not. The orientation is asserted
    because reversing it would invert the one density verdict this package
    promotes to a blocker.
    """
    counts = [0] * 240 + [1] * 50 + [2] * 10
    null = {"usable": True, "counts_sorted": counts, "mean": 0.233,
            "max": 2, "dispersion": 1.6}
    n = 300

    nothing = dens.consistent_with_solvent(28, 0, 0.01, null=null)
    assert nothing["p_value"] == 1.0
    assert nothing["consistent"] is True, "no atoms in density must BLOCK"

    everything = dens.consistent_with_solvent(28, 28, 0.01, null=null)
    floor = round(1 / (n + 1), 5)
    assert everything["p_value"] == floor, everything
    assert everything["consistent"] is False, (
        "28 of 28 atoms above a threshold that solvent clears 0.23 times must "
        "NOT be called indistinguishable from solvent")

    # monotone, and never zero
    last = 2.0
    for k in range(0, 29):
        pv = dens.consistent_with_solvent(28, k, 0.01, null=null)["p_value"]
        # Compared with the rounded floor: the returned value is rounded to
        # five places, so a comparison with the unrounded 1/301 would fail by
        # 2e-8 on the rounding alone.
        assert floor <= pv <= 1.0, (k, pv)
        assert pv <= last + 1e-12, f"p-value rose with k at {k}"
        last = pv

    # The empirical null takes precedence over the binomial: the binomial
    # would call three of 28 atoms significant here, and the measured null
    # would not.
    three = dens.consistent_with_solvent(28, 3, 0.01, null=null)
    binom = dens.consistent_with_solvent(28, 3, 0.01)
    assert three["method"].startswith("empirical")
    assert binom["method"].startswith("binomial")

def test_a_structure_with_no_symmetry_images_is_refused_not_searched():
    """A structure whose cell has no symmetry images is refused by the search.

    `gemmi.read_structure` populates the unit cell's symmetry images, so a
    structure read from a file has them. `setup_entities()` does not, so a
    structure built or rebuilt in memory has none, and `NeighborSearch` then
    reports only the asymmetric unit and raises nothing. On a four-atom
    structure in P 21 21 21 with the images unset, a point the search calls
    empty at a 6.0 Angstrom clearance is 5.778 Angstrom from a symmetry image
    of an atom.

    The error runs in the unsafe direction. A point beside a neighbouring
    molecule counted as solvent adds real density to the solvent
    distribution, which raises the per-atom threshold, which puts real ligand
    atoms below it: a false blocker.

    Every shipped path reads its structure from a file, so the guard applies
    to a structure built in memory.
    """
    from depverdict import symmetry

    st = _sparse_structure(edge=40.0, sg="P 21 21 21")
    assert len(st.cell.images) == 3, (
        "the fixture itself must have images, or this control proves nothing")
    symmetry.assert_symmetry_set_up(st)          # must not raise

    # A structure built in memory, whose cell has no images.
    bare = gemmi.Structure()
    bare.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    bare.spacegroup_hm = "P 21 21 21"
    bare.add_model(gemmi.Model("1"))
    bare.setup_entities()
    assert len(bare.cell.images) == 0, (
        "gemmi now populates images in setup_entities, so this guard may be "
        "obsolete. Check before removing it.")
    try:
        symmetry.neighbor_search(bare, 6.0)
    except symmetry.SymmetryNotSetUp as e:
        assert "setup_cell_images" in str(e), (
            "the error must name the remedy, or the next caller has to guess")
    else:
        raise AssertionError(
            "a search was built on a cell with no symmetry images, so it can "
            "only see the asymmetric unit and every distance it reports is "
            "wrong for a crystal")

    # A P 1 structure is not refused: no images is correct there, and the
    # guard does not fire on correct input.
    p1 = gemmi.Structure()
    p1.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    p1.spacegroup_hm = "P 1"
    p1.add_model(gemmi.Model("1"))
    p1.setup_entities()
    symmetry.assert_symmetry_set_up(p1)
    assert symmetry.n_symmetry_operations(p1) == 1


# ---------------------------------------------------------------------------
# The magnitude statistic
# ---------------------------------------------------------------------------
# The blocker is decided on the mean density over the ligand, scored against
# the same shape-matched empty-space null, rather than on a count of atoms
# above a threshold. A count discards the magnitudes, and the threshold it
# counts against moves with the map's noise: across 34 entries the per-atom
# threshold rises from 0.600 to 0.882 sigma in the noisiest quartile, and the
# fraction of ligands the archive scores above 0.7 that the count statistic
# calls partly absent rises from 0.23 to 0.42 with the archive's own score
# flat.


def test_the_two_statistics_disagree_where_they_must():
    """The case that motivates the magnitude statistic, as a control.

    A ligand whose every atom sits at a consistent positive level below an
    inflated threshold. The count statistic sees zero atoms above threshold,
    which is what empty solvent also gives, and calls it indistinguishable. The
    magnitude statistic sees a mean far above anything empty space produced.

    This is `1BVR A/THT1302` in miniature: mean +0.517 sigma, beyond the maximum
    of 300 empty-space placements of its own shape (+0.342), with only 2 of 24
    atoms above a threshold the map's noise pushed to 1.059.

    The control requires the two statistics to disagree on this case. Were
    they to agree, the magnitude statistic would add nothing to the count.
    """
    n = 24
    # the count null: empty space puts about 0.2 atoms of 24 above threshold
    count_null = {"usable": True,
                  "counts_sorted": [0] * 250 + [1] * 45 + [2] * 5,
                  "mean": 0.1833, "max": 2, "dispersion": 1.2}
    # the magnitude null: empty space means scatter about zero
    import random
    rng = random.Random(0)
    means = sorted(rng.gauss(0.0, 0.12) for _ in range(300))
    mag_null = {"usable": True, "means_sorted": means,
                "mean_of_means": round(sum(means) / len(means), 4),
                "sd": 0.12, "max": round(means[-1], 4), "q99": means[296]}

    # zero atoms above the inflated threshold, but every atom at +0.52 sigma
    count = dens.consistent_with_solvent(n, 0, 0.01, null=count_null)
    mag = dens.distinguishable_from_solvent(0.517, mag_null)

    assert count["consistent"] is True, (
        "the count test must call this indistinguishable from solvent, "
        "otherwise this control is not reproducing the motivating case")
    assert mag["consistent"] is False, (
        f"the magnitude test must NOT call a ligand averaging 0.517 sigma "
        f"indistinguishable from empty space that averages "
        f"{mag_null['mean_of_means']} with sd 0.12. p = {mag.get('p_value')}")
    assert mag["observed_mean"] > mag["null_max"], (
        "the observed mean should exceed every one of the 300 empty-space "
        "placements in this constructed case")
    assert mag["z_against_null"] > 3.0, mag["z_against_null"]

    # The negative half: a ligand that is in empty space is called
    # indistinguishable by the magnitude test as well, so the statistic still
    # blocks.
    nothing = dens.distinguishable_from_solvent(0.069, mag_null)
    assert nothing["consistent"] is True, (
        f"a ligand averaging 0.069 sigma against empty space averaging "
        f"{mag_null['mean_of_means']} must still be blocked. "
        f"p = {nothing.get('p_value')}. This is 1BVR F/THT1310, whose per-atom "
        f"densities agree with the blocker.")


def test_magnitude_p_value_is_bounded_and_oriented():
    """`consistent` True is the BLOCKER, so the orientation decides the one
    density verdict this package promotes to a blocker. Both directions are
    asserted."""
    means = sorted([0.0] * 150 + [0.1] * 100 + [0.3] * 50)
    null = {"usable": True, "means_sorted": means,
            "mean_of_means": 0.0733, "sd": 0.1, "max": 0.3, "q99": 0.3}
    n = len(means)
    floor = round(1 / (n + 1), 5)

    high = dens.distinguishable_from_solvent(5.0, null)
    assert high["p_value"] == floor and high["consistent"] is False

    low = dens.distinguishable_from_solvent(-9.0, null)
    assert low["p_value"] == 1.0 and low["consistent"] is True, (
        "density far BELOW empty space must still be blocked, not treated as "
        "a different kind of evidence")

    last = 2.0
    for x in (-1.0, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        pv = dens.distinguishable_from_solvent(x, null)["p_value"]
        assert floor <= pv <= 1.0, (x, pv)
        assert pv <= last + 1e-12, f"p-value rose with the observed mean at {x}"
        last = pv

    # unusable null: no verdict, and the reason is carried
    bad = dens.distinguishable_from_solvent(0.5, {"usable": False,
                                                  "why": "only 4 placements"})
    assert bad["usable"] is False and bad["consistent"] is None
    assert "4 placements" in bad["why"]


def test_magnitude_null_cannot_see_where_the_ligand_is():
    """Same circularity check as for the count null: translating the whole
    shape leaves the null bit-identical, because it is a property of the
    shape and of the map's empty space and of nothing else."""
    st = _sparse_structure()
    empty = dens.EmptySpace(st, clearance=3.0, n=1500, seed=0)
    grid = _correlated_field(1.5)
    maps = _StubMaps(grid)
    shape = _lattice_shape(20)
    here = dens.magnitude_null(shape, maps, empty, placements=200, seed=0)
    moved = [gemmi.Position(p.x + 17.3, p.y - 11.9, p.z + 6.4) for p in shape]
    there = dens.magnitude_null(moved, maps, empty, placements=200, seed=0)
    assert here["usable"] and there["usable"]
    for k in ("means_sorted", "mean_of_means", "sd", "max", "q99"):
        assert here[k] == there[k], (
            f"the magnitude null changed when the ligand moved, on {k}: "
            f"{here[k]} against {there[k]}")


def test_an_inflated_threshold_gets_the_caveat_not_a_changed_verdict():
    """An inflated threshold changes the advice and not the verdict.

    In the noisiest quartile of 34 entries the per-atom threshold rises to
    0.88 sigma, and 42% of ligands the archive scores above 0.7 come back
    `atoms_absent`, against 23% elsewhere, with the archive's score flat.
    Those ligands are present, so the recommendation does not tell a
    depositor to consider changing the compound.

    Gating the verdict on the magnitude test would remove the verdict
    entirely: measured, `atoms_absent` goes from 154 of 543 to 0 of 543. The
    verdict therefore stands, and the message carries the magnitude evidence
    beside it.

    Both halves are asserted: the verdict is still `atoms_absent`, and the
    recommendation gives the magnitude evidence as context and says not to
    change the compound on the strength of the atom list.
    """
    need_ccd()
    _ensure_fixture()
    st = gemmi.read_structure(str(FIX / "ligand_clean.cif"))
    st.setup_entities()
    m = Maps(str(MAPS))
    m.assert_matches_model(st)
    calc = dens.calculated_map(st, m.best, m.resolution)
    base = dens.residue_baseline(st, m, calc)
    empty = dens.EmptySpace(st)
    # A solvent baseline with an inflated 99th percentile, as on the map of
    # 1BVR: q99 1.059 against a median of 0.600 over 34 entries. Nothing else
    # about the map changes.
    #
    # The threshold is derived from this fixture rather than held as a
    # literal. It is set 0.05 sigma above the largest of the per-ligand
    # weakest-atom values, so at least one atom of every ligand is below it
    # while the ligand means stay far above empty space, which is the
    # situation of 1BVR constructed. A literal is right only for the fixture
    # it was measured on, and a fixture value that falls exactly on it turns
    # a strict comparison into a boundary coincidence. The condition is
    # asserted below.
    probe = dens.solvent_baseline(st, m)
    weakest = {}
    for _i in inv.inventory(st):
        _a = dens.assess_instance(_i, st, m, calc, base, probe, empty)
        _s = [x["map_2fofc_sigma"] for x in _a["atoms"]
              if x.get("map_2fofc_sigma") is not None]
        assert _s, f"{_i.key} has no atom with a map value, so this control " \
                   f"would exercise nothing"
        weakest[_i.key] = min(_s)
    want = max(weakest.values()) + 0.05
    inflated = dict(probe)
    inflated["q99"] = want
    thr, _p, how = dens.atom_threshold(inflated)
    assert thr == want, (thr, how)
    # Every ligand must now have at least one atom below it, which is the
    # condition the rest of this control rests on.
    assert all(v < thr for v in weakest.values()), (
        f"the derived threshold {thr} does not put an atom of every ligand "
        f"below it: weakest per ligand {weakest}")

    seen = 0
    for i in inv.inventory(st):
        a = dens.assess_instance(i, st, m, calc, base, inflated, empty)
        if not a["absent_atoms"]:
            continue
        seen += 1
        # The verdict stands.
        assert a["verdict"] == "atoms_absent", (
            f"{i.key} has atoms below {thr} sigma, so the per-atom verdict "
            f"must still fire. Gating it away took `atoms_absent` from 154 of "
            f"543 to 0 of 543: {a['verdict']}")
        assert a["magnitude_test"]["consistent"] is False, a["magnitude_test"]
        # the atoms are named
        for name in a["absent_atoms"][:8]:
            assert name in a["recommendation"], (
                f"atom {name} is below the threshold and is NOT named in the "
                f"recommendation: {a['recommendation']}")
        # So is the evidence that bears the other way. It is stated as a
        # measurement and not as a conclusion: a message ending "so it IS
        # present" directly after a verdict saying the opposite would give
        # the reader a contradiction and no means of choosing between its
        # halves.
        rec = a["recommendation"]
        assert "CONTEXT:" in rec, rec
        assert str(a["magnitude_test"]["observed_mean"]) in rec, rec
        assert str(a["magnitude_test"]["null_mean_of_means"]) in rec, rec
        assert "it IS present" not in rec, rec
        assert "not as a count of missing atoms" in rec, rec
        assert "do not change the compound" in rec, rec
    assert seen == 2, (
        f"expected BOTH fixture ligands to have an atom below {thr} sigma, "
        f"got {seen}. A control that exercises nothing proves nothing.")


def test_blocker_says_which_statistic_decided_it():
    """The record names the statistic that decided the blocker. Two
    statistics can decide the same verdict, and a verdict whose deciding
    statistic is not recorded cannot be compared across runs."""
    need_ccd()
    _ensure_fixture()
    st = gemmi.read_structure(str(FIX / "ligand_void.cif"))
    st.setup_entities()
    m = Maps(str(MAPS))
    m.assert_matches_model(st)
    calc = dens.calculated_map(st, m.best, m.resolution)
    base = dens.residue_baseline(st, m, calc)
    solvent = dens.solvent_baseline(st, m)
    empty = dens.EmptySpace(st)

    with_mag = dens.assess_instance(
        [i for i in inv.inventory(st) if i.key == "L/ATP9"][0],
        st, m, calc, base, solvent, empty)
    assert with_mag["verdict"] == "unsupported", with_mag["verdict"]
    # The count test decides. The magnitude statistic is measured and
    # reported and decides nothing: as the deciding statistic it lowers
    # detection in every size band.
    assert with_mag["blocker_decided_by"].startswith(
        "count above threshold"), with_mag
    assert with_mag["magnitude_test"]["usable"] is True, with_mag
    assert with_mag["magnitude_test"]["consistent"] is True, (
        "a ligand in a verified void must be indistinguishable from empty "
        "space by the magnitude statistic too, even though it decides "
        "nothing")

    # With no EmptySpace the magnitude statistic is unavailable, and the
    # record says so.
    without = dens.assess_instance(
        [i for i in inv.inventory(st) if i.key == "L/ATP9"][0],
        st, m, calc, base, solvent, None)
    assert without["verdict"] == "unsupported", without["verdict"]
    assert without["blocker_decided_by"].startswith("count above threshold")
    assert without["magnitude_test"]["usable"] is False


# ---------------------------------------------------------------------------
# the inventory diff: what a step may do to a ligand, and what it may not
# ---------------------------------------------------------------------------
# `inv.diff` reports about ten categories of change and `preserved` gates two
# callers that raise on it: a refinement, which moves atoms by design, and a
# water prune, which may change nothing at all. So the boolean cannot mean
# "nothing changed", and it must not mean "nothing was lost" either: a
# duplicated instance, a changed component code, a halved occupancy, an
# atom-name exchange and a displacement across the cell each leave every atom
# present, and each is a damaged ligand set.
#
# One case per name in `inv.MUST_NOT_HAPPEN`, and the table is asserted to
# cover every one of them, so a category added to the record without a case
# here fails this control rather than going untested.


def _diff_atom(name="C1", element="C", x=0.0, y=0.0, z=0.0, occ=1.0):
    return inv.Atom(name=name, element=element, occ=occ, b_iso=20.0,
                    altloc="", x=x, y=y, z=z)


def _diff_lig(chain="L", seqid=1, code="ATP", dx=0.0, occ=1.0,
              names=("C1", "C2", "O1"), elements=("C", "C", "O")):
    """A three-atom instance spanning 3 A, so its own extent is 1.5 A."""
    return inv.Instance(
        chain=chain, seqid=seqid, icode=" ", code=code,
        atoms=[_diff_atom(n, e, x=1.5 * k + dx, occ=occ)
               for k, (n, e) in enumerate(zip(names, elements))])


# name -> (before, after, the categories that case must populate, the wording
# `summarise_diff` must use for it)
def _diff_cases() -> dict:
    return {
        "instances_lost": (
            [_diff_lig()], [], {"instances_lost"}, "ligands gone"),
        "instances_gained": (
            [_diff_lig()], [_diff_lig(), _diff_lig(seqid=2)],
            {"instances_gained"}, "ligands appeared"),
        # Removing or adding a heavy atom also changes the element counts, so
        # these two cases name both categories.
        "atoms_lost": (
            [_diff_lig()],
            [_diff_lig(names=("C1", "C2"), elements=("C", "C"))],
            {"atoms_lost", "element_counts_changed"}, "atoms gone"),
        "atoms_gained": (
            [_diff_lig()],
            [_diff_lig(names=("C1", "C2", "O1", "O2"),
                       elements=("C", "C", "O", "O"))],
            {"atoms_gained", "element_counts_changed"}, "atoms appeared"),
        # A name-for-name exchange at unchanged positions: every atom is
        # present, the composition is identical, and the two atoms are no
        # longer the atoms they were.
        "atoms_renamed": (
            [_diff_lig()], [_diff_lig(names=("C2", "C1", "O1"))],
            {"atoms_renamed"}, "atoms renamed"),
        "element_counts_changed": (
            [_diff_lig()], [_diff_lig(elements=("C", "C", "N"))],
            {"element_counts_changed"}, "element composition changed"),
        "occupancy_changed": (
            [_diff_lig()], [_diff_lig(occ=0.5)],
            {"occupancy_changed"}, "occupancy changed"),
        "code_changed": (
            [_diff_lig(code="UNL")], [_diff_lig(code="ATP")],
            {"code_changed"}, "component code changed"),
        "relocated": (
            [_diff_lig()], [_diff_lig(dx=50.0)],
            {"relocated"}, "relocated"),
    }


def test_preserved_is_derived_from_every_category_that_must_not_happen():
    """Each category, alone, clears `preserved` and raises in the guard.

    `preserved` gates a refinement and a water prune, and a boolean taken from
    the loss categories alone reports a duplicated, re-identified, re-weighted,
    relabelled or displaced ligand set as an intact one. The summary sentence
    is checked in the same control, because it is the only report of the diff
    that the two drivers' records carry.
    """
    cases = _diff_cases()
    assert set(cases) == set(inv.MUST_NOT_HAPPEN), (
        "every category `preserved` is derived from needs a case here: "
        f"missing {sorted(set(inv.MUST_NOT_HAPPEN) - set(cases))}, "
        f"unknown {sorted(set(cases) - set(inv.MUST_NOT_HAPPEN))}")
    for name, (before, after, expect, wording) in sorted(cases.items()):
        d = inv.diff(before, after)
        assert d[name], f"{name}: the case did not populate it: {d['changed']}"
        assert set(d["changed"]) == expect, (name, d["changed"], expect)
        assert d["preserved"] is False, (
            f"{name} left preserved True: {inv.summarise_diff(d)}")
        s = inv.summarise_diff(d)
        assert wording in s, (name, s)
        assert "every component and atom present" not in s, (
            f"{name} is populated and the sentence calls the ligand set "
            f"unchanged: {s}")
        # The guard raises, and names the category rather than a narrower set.
        try:
            inv.assert_preserved(before, after, "a made-up step")
        except inv.LigandLost as e:
            assert name in str(e), (name, str(e))
        else:
            raise AssertionError(f"{name} must raise LigandLost")
    return (f"{len(cases)} categories, each one alone clears `preserved`, is "
            f"named in the summary and raises in the guard")


def test_a_refinement_scale_shift_is_still_preserved():
    """The negative control for the gate: ordinary movement is preserved.

    A refinement moves atoms, so a boolean that refused movement would refuse
    every refinement and both callers would raise on correct work. The largest
    ligand centroid shift in a 10-cycle refinement of the package's own
    refinement fixture is 0.60 A, over the 5 ligand instances of that one
    entry.
    """
    d = inv.diff([_diff_lig()], [_diff_lig(dx=0.3)])
    assert d["preserved"] is True, d["changed"]
    assert d["moved_beyond_tolerance"] == [] and d["relocated"] == []

    # Beyond the reporting tolerance and inside the relocation bound: reported
    # and not a failure, because a 2 A shift of a poorly ordered ligand at 3 A
    # resolution can be correct.
    d = inv.diff([_diff_lig()], [_diff_lig(dx=2.0)])
    assert d["preserved"] is True, d["changed"]
    assert d["moved_beyond_tolerance"] and d["relocated"] == []
    s = inv.summarise_diff(d)
    assert "moved beyond 1.0 A" in s and "2.0 A" in s, s
    assert "every component and atom present" not in s, s
    return ("a 0.3 A shift is silent, a 2.0 A shift is reported and still "
            "preserved, and the sentence does not call it unchanged")


def test_the_relocation_bound_is_the_extent_of_the_component_or_the_floor():
    """Both halves of the bound are reachable.

    A one-atom component has an extent of zero, so a bound taken from the
    extent alone would call an ordinary refinement shift a relocation. A
    component whose own extent exceeds the floor sets its own bound, because
    the same displacement means different things for an ion and for a ligand
    18 A across.
    """
    def ion(dx):
        return [inv.Instance(chain="A", seqid=2, icode=" ", code="MG",
                             atoms=[_diff_atom("MG", "MG", x=dx)])]
    assert ion(0.0)[0].extent == 0.0
    assert inv.diff(ion(0.0), ion(0.5))["relocated"] == []
    assert inv.diff(ion(0.0), ion(2.0))["relocated"] == []
    r = inv.diff(ion(0.0), ion(6.0))["relocated"]
    assert r and r[0]["bound_A"] == inv.RELOCATED_FLOOR_A, r
    assert r[0]["own_extent_A"] == 0.0 and r[0]["shift_A"] == 6.0, r

    def big(dx):
        return [inv.Instance(chain="L", seqid=9, icode=" ", code="BIG",
                             atoms=[_diff_atom(f"C{k}", "C", x=1.5 * k + dx)
                                    for k in range(13)])]
    assert round(big(0.0)[0].extent, 2) == 9.0, big(0.0)[0].extent
    # 7.0 A, not a multiple of the 1.5 A atom spacing: a shift that lands one
    # atom exactly on another's old position is a name-for-name exchange to the
    # renaming detector, which is a different category and not what this case
    # is about.
    d = inv.diff(big(0.0), big(7.0))
    assert d["relocated"] == [] and d["moved_beyond_tolerance"], d["changed"]
    assert d["preserved"] is True, d["changed"]
    d = inv.diff(big(0.0), big(9.5))
    assert d["preserved"] is False, d["changed"]
    assert d["relocated"][0]["bound_A"] == 9.0, d["relocated"]
    return ("a 6 A shift relocates a one-atom ion, and 7 A does not relocate "
            "a ligand 18 A "
            "across, whose own extent sets the bound at 9.0 A")


def test_summarise_diff_names_every_category_and_states_its_denominator():
    """The sentence is the whole report of the diff in both drivers' records,
    so a category it omits is reported nowhere, and a truncated list that does
    not say what it stands for is a capped scan reported as a total."""
    before = [_diff_lig(seqid=k, dx=20.0 * k) for k in range(1, 11)]
    s = inv.summarise_diff(inv.diff(before, []))
    assert "ligands gone:" in s, s
    assert f"({inv.NAMED_PER_CATEGORY} of 10 named)" in s, s
    assert "10 -> 0 ligand instance(s)" in s and "30 -> 0 heavy atoms" in s, s

    # Two categories at once, each named, with both counts in front of them.
    d = inv.diff([_diff_lig(), _diff_lig(seqid=2, code="UNL", dx=20.0)],
                 [_diff_lig(occ=0.5), _diff_lig(seqid=2, code="EDO", dx=20.0)])
    assert set(d["changed"]) == {"occupancy_changed",
                                "code_changed"}, d["changed"]
    s = inv.summarise_diff(d)
    assert "occupancy changed" in s and "component code changed" in s, s
    assert "\n" not in s, "the sentence is embedded in both callers' messages"

    s = inv.summarise_diff(inv.diff([_diff_lig()], [_diff_lig()]))
    assert "every component and atom present" in s, s
    assert "none moved beyond 1.0 A" in s, s
    return ("every populated category is named, lists longer than "
            f"{inv.NAMED_PER_CATEGORY} carry their denominator, and the clean "
            "sentence states the movement bound it cleared")


def test_diff_declares_what_it_does_on_two_empty_inventories():
    """Declared behaviour on absent input. A model with no ligands has nothing
    to compare, and a category firing there would accuse correct work, so the
    diff is silent and `preserved` is True. That is a statement about a model
    with no ligands, not evidence about one that has them: whether the model
    has ligands is established by `inv.inventory`, which selects by name as
    well as by flag so that an empty inventory is not reachable from a lookup
    that found nothing."""
    d = inv.diff([], [])
    assert d["preserved"] is True and d["changed"] == [], d
    assert d["n_instances_before"] == 0 and d["n_instances_after"] == 0
    assert "0 ligand instance(s)" in inv.summarise_diff(d)
    return ("two empty inventories are silent and preserved, which is a "
            "statement about a model with no ligands")


def _cases() -> list:
    """Every `test_` function in this module, collected when main runs.

    Collection is deferred to the call. A list built at the point where
    this function is defined would omit every control defined below it, and
    those controls would not run under the direct runner.
    """
    return [v for k, v in sorted(globals().items())
            if k.startswith("test_") and callable(v)]


def main() -> int:
    CASES = _cases()
    if have_ccd():
        _ensure_fixture()
    failed, skipped = 0, 0
    SKIPS = _skip_types()
    for fn in CASES:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except SKIPS as e:
            skipped += 1
            print(f"  SKIP  {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    if TMP.exists():
        shutil.rmtree(TMP)
    ran = len(CASES) - skipped
    print(f"\n{ran - failed} of {ran} ligand controls passed"
          + (f", {skipped} SKIPPED (not run, not passed)" if skipped else ""))
    if skipped and not have_ccd():
        print("  The skips are all the same cause: no local Chemical "
              "Component Dictionary.\n  CCP4 ships it as "
              "$CCP4/share/libcifpp/components.cif, or set $DEPVERDICT_CCD.")
    return 1 if failed else 0


def test_blob_volume_is_reported_as_a_heavy_atom_capacity():
    """A blob's volume in cubic Angstrom is reported as the number of heavy
    atoms it could hold, and `density.room_for` compares that capacity with
    the size of a compound."""
    from depverdict.ligand import density as D
    per = D.VOLUME_PER_HEAVY_ATOM_A3
    cap = D._blob_capacity(10 * per + 1.0)
    assert cap["heavy_atoms_it_could_hold"] == 10, cap
    assert cap["per_heavy_atom_A3"] == per
    assert D._blob_capacity(0.0)["heavy_atoms_it_could_hold"] == 0

    # room_for decides in one direction: a blob too small is below the
    # capacity bar, and a blob large enough does not support the compound.
    # Both branches are exercised, and the bar declares itself uncalibrated.
    small = D.room_for(2.0 * per, 20)
    big = D.room_for(40.0 * per, 20)
    assert small["below_capacity_bar"] is True, small
    assert big["below_capacity_bar"] is False, big
    assert "refuted" not in small and small["calibrated"] is False, small
    assert big["ratio"] > 1.0 and "is not evidence" in big["note"], big
    return ("a blob volume converts to a heavy-atom capacity, and room_for "
            "reports a compound too large for the density as below the bar, without supporting "
            "one that fits")


if __name__ == "__main__":
    sys.exit(main())
