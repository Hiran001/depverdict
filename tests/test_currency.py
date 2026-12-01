#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls on the map-currency measurement.

Two properties are under test: a map that is not current cannot be
reported as current, and a comparison that could not be made cannot be read
as one that passed. A match of cell and space group holds for a map any
number of rounds out of date, so the controls here check the shape of the
answer as well as the answer.

Every control has a negative arm: each positive control below is paired
with a planted defect the same call has to refuse.

Requires no CCP4, no REFMAC, no network and no external coordinates. The
model is `tests/synthetic/synthetic.cif` and the map is
`tests/synthetic/synthetic_maps.mtz`, which share a cell and a space group,
and every variant is built here in a temporary directory.

Not covered: a real deposition, where a refinement wrote the map beside
the model it used. Two pairs of that kind were measured and are not in
this repository: a model against the map computed from it returns CURRENT
over 4400 heavy atoms with nothing differing, and a model one round ahead
of its map returns NOT CURRENT with 16 atoms and a largest displacement of
0.3137 A.

Run: ./.venv/bin/python -m pytest -q tests/test_currency.py
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import gemmi
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import currency as C                  # noqa: E402
from depverdict.diagnose import density as D                   # noqa: E402
from depverdict.orchestrate.state import (MEASURED,            # noqa: E402
                                        NOT_MEASURED, walk)

SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
MAPS = ROOT / "tests" / "synthetic" / "synthetic_maps.mtz"
REFL = ROOT / "tests" / "synthetic" / "synthetic.mtz"


# --------------------------------------------------------------- helpers

def _write(st, path):
    st.setup_entities()
    doc = st.make_mmcif_document()
    doc.write_file(str(path))
    return pathlib.Path(path)


def _model(path, move=None, delete=None, cell=None, add_hydrogen=False,
           duplicate=False):
    """A copy of the synthetic model with one planted change."""
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    if cell:
        st.cell = gemmi.UnitCell(*cell)
    for ch in st[0]:
        for res in ch:
            if move and (ch.name, res.seqid.num) == move[0]:
                for at in res:
                    if at.name == move[1]:
                        at.pos = gemmi.Position(at.pos.x + move[2],
                                                at.pos.y, at.pos.z)
            if delete and (ch.name, res.seqid.num) == delete[0]:
                for i, at in enumerate(res):
                    if at.name == delete[1]:
                        del res[i]
                        break
            if duplicate and (ch.name, res.seqid.num) == duplicate:
                res.add_atom(res[0])
            if add_hydrogen and ch.name == "A" and res.seqid.num == 5:
                h = gemmi.Atom()
                h.name, h.element = "HZ9", gemmi.Element("H")
                h.pos = gemmi.Position(res[0].pos.x + 1.0, res[0].pos.y,
                                       res[0].pos.z)
                res.add_atom(h)
    return _write(st, path)


@pytest.fixture()
def bench(tmp_path):
    """A map, and a model beside it under the map's own stem."""
    shutil.copy(MAPS, tmp_path / "refined.mtz")
    _model(tmp_path / "refined.cif")
    return tmp_path


# ------------------------------------------------- the shape of a record

def _assert_shape(rec):
    """No bare values, and every absence indexed."""
    nodes = walk(rec)
    assert nodes, "the record carries no measurement nodes at all"
    absent = []
    for path, n in nodes:
        assert "value" in n, f"{path} has no `value` key"
        if n["status"] == MEASURED:
            assert "measured_by" in n and n["measured_by"], path
        else:
            assert n["value"] is None, f"{path} is NOT MEASURED with a value"
            assert n["reason"], path
            absent.append(path)
    indexed = {e["path"] for e in rec["not_measured"]}
    assert indexed == set(absent), (
        f"the not_measured index is {sorted(indexed)} and the NOT MEASURED "
        f"nodes are {sorted(absent)}")
    assert rec["verdict"]
    assert "current" in rec


def test_record_shape_on_every_branch(bench, tmp_path):
    """Four different outcomes, and all four carry the same shape."""
    cases = [
        C.map_currency(bench / "refined.cif", bench / "refined.mtz"),
        C.map_currency(_model(tmp_path / "moved.cif",
                              move=(("A", 7), "CA", 0.5)),
                       bench / "refined.mtz"),
        C.map_currency(bench / "refined.cif", REFL),
        C.map_currency(_model(tmp_path / "othercell.cif",
                              cell=(40, 68, 96, 90, 90, 90)),
                       bench / "refined.mtz"),
    ]
    for rec in cases:
        _assert_shape(rec)


# ------------------------------------------------------ current, and not

def test_a_map_of_this_model_reads_current(bench):
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    assert rec["current"]["status"] == MEASURED
    assert rec["current"]["value"] is True
    assert rec["verdict"].startswith("CURRENT")
    assert rec["atoms_compared"]["value"] == 376
    assert rec["atoms_differing"]["value"] == 0
    assert rec["max_displacement_A"]["value"] == 0.0


def test_one_moved_atom_refuses_it(bench, tmp_path):
    """Negative arm: one moved atom is enough for the same call to refuse."""
    moved = _model(tmp_path / "moved.cif", move=(("A", 7), "CA", 0.5))
    rec = C.map_currency(moved, bench / "refined.mtz")
    assert rec["current"]["value"] is False
    assert rec["verdict"].startswith("NOT CURRENT")
    assert rec["atoms_differing"]["value"] == 1
    assert rec["max_displacement_A"]["value"] == pytest.approx(0.5, abs=1e-3)
    assert rec["residues_affected"]["value"] == ["A/7/THR"]
    assert rec["atoms_differing"]["largest"][0]["where"] == "A/7/THR/CA"


def test_a_displacement_below_the_bar_reads_current(bench, tmp_path):
    """And the record says how close to its own bar the verdict sat."""
    nudged = _model(tmp_path / "nudged.cif", move=(("A", 7), "CA", 0.0004))
    rec = C.map_currency(nudged, bench / "refined.mtz")
    assert rec["current"]["value"] is True
    dist = rec["displacement_distribution"]["value"]
    assert dist["n_nonzero"] == 1
    assert dist["count_above"]["0.0"] == 1
    assert dist["count_above"]["0.001"] == 0
    # The verdict sits near its bar here. On the module's measured stale
    # pair the smallest displacement is 0.061 A. The record reports the
    # counts so a reader can tell the two cases apart.
    assert dist["max_A"] == pytest.approx(0.0004, abs=1e-4)


def test_a_missing_atom_refuses_it(bench, tmp_path):
    cut = _model(tmp_path / "cut.cif", delete=(("A", 7), "CA"))
    rec = C.map_currency(cut, bench / "refined.mtz")
    assert rec["current"]["value"] is False
    assert "atom sets differ" in rec["verdict"]
    assert rec["atoms_only_in_map_model"]["value"] == 1
    assert rec["atoms_only_in_model"]["value"] == 0


def test_hydrogens_are_excluded_on_both_sides(bench, tmp_path):
    """A refinement that uses hydrogens and writes none is the ordinary
    case, so an atom-for-atom comparison would report every hydrogen as
    lost and hide whatever else moved."""
    with_h = _model(tmp_path / "with_h.cif", add_hydrogen=True)
    rec = C.map_currency(with_h, bench / "refined.mtz")
    assert rec["current"]["value"] is True
    assert rec["atoms_compared"]["value"] == 376


# ------------------------------------------- an absence is not a pass

def test_a_reflection_file_is_not_measured_not_a_pass(bench):
    rec = C.map_currency(bench / "refined.cif", REFL)
    assert rec["current"]["status"] == NOT_MEASURED
    assert rec["current"]["value"] is None
    assert rec["verdict"].startswith("NOT MEASURED")
    assert "no 2mFo-DFc coefficient pair" in \
        rec["map_coefficients"]["reason"]
    assert rec["map_coefficients"]["what_would_supply_it"]


def test_no_candidate_model_is_not_measured_not_a_pass(tmp_path):
    """A map on its own establishes nothing, because a map file carries no
    coordinates. The verdict says UNKNOWN, never CURRENT."""
    shutil.copy(MAPS, tmp_path / "alone.mtz")
    model = _model(tmp_path / "elsewhere" / "m.cif"
                   if (tmp_path / "elsewhere").mkdir() or True else None)
    rec = C.map_currency(model, tmp_path / "alone.mtz")
    assert rec["current"]["status"] == NOT_MEASURED
    assert rec["current"]["value"] is None
    assert "no candidate" in rec["verdict"].lower()
    assert "It is not a pass" in rec["verdict"]
    assert rec["map_model"]["status"] == NOT_MEASURED
    assert "map_model" in {e["path"] for e in rec["not_measured"]}


def test_a_non_map_file_is_decided_before_the_crystal(bench, tmp_path):
    """Currency is undefined for a file that is not a map, so that is the
    verdict even when the cell also disagrees. Both facts are reported."""
    other = _model(tmp_path / "othercell.cif",
                   cell=(40, 68, 96, 90, 90, 90))
    rec = C.map_currency(other, REFL)
    assert rec["crystal_matches"]["value"] is False
    assert rec["current"]["status"] == NOT_MEASURED
    assert rec["verdict"].startswith("NOT MEASURED: the file supplied is a "
                                     "reflection file")


def test_a_different_crystal_is_refuted_not_skipped(bench, tmp_path):
    """A cell mismatch decides currency without any coordinates, so
    `current` is MEASURED False while the atom comparison is NOT
    MEASURED and says why it was not attempted."""
    other = _model(tmp_path / "othercell.cif",
                   cell=(40, 68, 96, 90, 90, 90))
    rec = C.map_currency(other, bench / "refined.mtz")
    assert rec["crystal_matches"]["value"] is False
    assert rec["current"]["status"] == MEASURED
    assert rec["current"]["value"] is False
    assert rec["verdict"].startswith("NOT CURRENT: the map is not of this "
                                     "crystal")
    assert rec["atoms_compared"]["status"] == NOT_MEASURED
    assert "meaningless" in rec["atoms_compared"]["reason"]


def test_a_duplicate_atom_key_refuses_rather_than_answering(bench, tmp_path):
    dup = _model(tmp_path / "dup.cif", duplicate=("A", 7))
    rec = C.map_currency(dup, bench / "refined.mtz")
    assert rec["current"]["status"] == NOT_MEASURED
    assert "already taken" in rec["current"]["reason"]


# ------------------------------------------------------- the route taken

def test_the_route_is_named_and_the_sibling_route_says_what_it_rests_on(
        bench):
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    assert rec["map_model"]["route"] == "sibling_stem"
    assert "INFERENCE FROM A FILENAME" in rec["map_model"]["strength"]
    assert rec["map_model"]["rests_on"] in rec["verdict"]
    assert rec["map_model"]["strength"] in rec["verdict"]


def test_a_refinement_record_naming_this_map_is_preferred(bench, tmp_path):
    elsewhere = _model(tmp_path / "from_refmac.cif")
    (bench / "refine_record.json").write_text(json.dumps(
        {"hklout": str(bench / "refined.mtz"), "xyzout": str(elsewhere),
         "refmac": "/opt/xtal/ccp4-9/bin/refmac5"}))
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    assert rec["map_model"]["route"] == "refine_record"
    assert rec["map_model"]["value"] == str(elsewhere)
    # The record lists every key of the refinement record beside the keys
    # this function reads, so a field that is present and unread is
    # visible.
    assert set(rec["refine_record"]["keys"]) == {"hklout", "xyzout", "refmac"}
    assert rec["refine_record"]["keys_this_function_reads"] == ["hklout",
                                                                "xyzout"]


def test_a_refinement_record_for_another_map_is_declined_and_says_so(
        bench, tmp_path):
    """Negative arm for the route. A record naming a different hklout
    describes a different run and does not supply the model."""
    elsewhere = _model(tmp_path / "other_run.cif")
    (bench / "refine_record.json").write_text(json.dumps(
        {"hklout": str(tmp_path / "some_other.mtz"),
         "xyzout": str(elsewhere)}))
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    assert rec["map_model"]["route"] == "sibling_stem"
    assert any("is not the map supplied" in n
               for n in rec["map_model_search"])


def test_every_candidate_is_compared_and_a_disagreement_is_reported(
        bench, tmp_path):
    """Two candidates that answer differently are reported as a
    disagreement, not resolved by choosing one."""
    moved = _model(bench / "refined.pdb" if False else tmp_path / "moved.cif",
                   move=(("A", 7), "CA", 0.9))
    (bench / "refine_record.json").write_text(json.dumps(
        {"hklout": str(bench / "refined.mtz"), "xyzout": str(moved)}))
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    assert rec["map_model"]["route"] == "refine_record"
    assert rec["current"]["value"] is False
    assert rec["map_model"]["candidates_disagreeing"] == [
        str(bench / "refined.cif")]
    assert "CANDIDATES DISAGREE" in rec["verdict"]
    assert len(rec["map_model_candidates"]) == 2


# ----------------------------------------------- the mirrored definitions

def test_the_coefficient_labels_agree_with_the_module_that_samples():
    """The mirrored definition is checked against its source.
    `BEST_LABEL_PAIRS` is a second copy of a list held inside
    `density.Maps.__init__`, so the two are compared by behaviour: a file
    this module calls a map is one `Maps` opens, and a file it calls
    amplitudes-only is one `Maps` refuses."""
    mtz = gemmi.read_mtz_file(str(MAPS))
    assert C.map_coefficient_pairs(mtz)["best"], MAPS
    D.Maps(str(MAPS))                       # opens without raising

    refl = gemmi.read_mtz_file(str(REFL))
    assert not C.map_coefficient_pairs(refl)["best"], REFL
    with pytest.raises(ValueError, match="no 2mFo-DFc coefficients"):
        D.Maps(str(REFL))


def test_the_cell_tolerance_agrees_with_the_module_that_samples(bench,
                                                                tmp_path):
    """`assert_matches_model` is the package's own refusal. The tolerances
    here are mirrored from it and have to give the same answer."""
    maps = D.Maps(str(bench / "refined.mtz"))
    good = gemmi.read_structure(str(bench / "refined.cif"))
    good.setup_entities()
    maps.assert_matches_model(good)                 # does not raise
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    assert rec["crystal_matches"]["value"] is True

    bad_path = _model(tmp_path / "bad.cif", cell=(40, 68, 96, 90, 90, 90))
    bad = gemmi.read_structure(str(bad_path))
    bad.setup_entities()
    with pytest.raises(Exception):
        maps.assert_matches_model(bad)
    assert C.map_currency(bad_path,
                          bench / "refined.mtz")["crystal_matches"]["value"] \
        is False


# ------------------------------------------------------------ provenance

def test_only_model_zero_is_read_and_the_count_is_reported(bench):
    """Only the first model of each file is compared, and the record
    states how many models each file carries."""
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    node = rec["models_in_file"]
    assert node["value"] == {"model_under_assessment": 1, "map_model": 1}
    assert node["note"] == "only model 0 of each file was compared"


def test_a_second_model_in_the_file_is_said_so(bench, tmp_path):
    """Negative arm: the branch that warns of a second model fires.

    Written as PDB text with two MODEL blocks: gemmi's own mmCIF writer
    collapses a second model added through `add_model`, so building it
    through the library does not reproduce the case.
    """
    st = gemmi.read_structure(str(bench / "refined.cif"))
    st.setup_entities()
    src = tmp_path / "one.pdb"
    st.write_pdb(str(src))
    lines = src.read_text().splitlines()
    body = [ln for ln in lines
            if ln.startswith(("ATOM", "HETATM", "TER"))]
    out = [ln for ln in lines if ln.startswith(("CRYST1", "SCALE"))]
    for i in (1, 2):
        out += [f"MODEL     {i:>4}"] + body + ["ENDMDL"]
    two = tmp_path / "two_models.pdb"
    two.write_text("\n".join(out + ["END"]) + "\n")
    rec = C.map_currency(two, bench / "refined.mtz")
    node = rec["models_in_file"]
    assert node["value"]["model_under_assessment"] == 2
    assert "MORE THAN ONE MODEL IS PRESENT" in node["note"]
    # And the comparison itself still answers, about model 0.
    assert rec["current"]["value"] is True
    assert rec["atoms_compared"]["value"] == 376


def test_the_thresholds_are_printed_with_where_they_came_from(bench):
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    for name in ("same_position_A", "cell_tolerance_fraction",
                 "cell_angle_tolerance_deg"):
        assert rec["thresholds"][name]["provenance"], name
    assert rec["model_digest"] and rec["map_digest"]
    assert [r["route"] for r in rec["map_model_routes"]] == [
        "supplied", "refine_record", "sibling_stem"]


def test_map_provenance_names_the_writer_and_not_the_coordinates(bench):
    rec = C.map_currency(bench / "refined.cif", bench / "refined.mtz")
    node = rec["map_provenance"]
    assert node["status"] in (MEASURED, NOT_MEASURED)
    if node["status"] == MEASURED:
        assert "never establishes one" in node["note"]


# ----------------------------------------------------------- exit status

@pytest.mark.parametrize("case,expected", [("current", 0), ("stale", 1),
                                           ("unknown", 3)])
def test_exit_status_lets_an_action_be_chained_to_it(bench, tmp_path,
                                                     capsys, case, expected):
    """An orchestrator that cannot read prose chains on the exit code, and
    NOT MEASURED has its own status so it cannot be mistaken for either."""
    if case == "current":
        argv = ["x", str(bench / "refined.cif"), str(bench / "refined.mtz")]
    elif case == "stale":
        moved = _model(tmp_path / "moved.cif", move=(("A", 7), "CA", 0.5))
        argv = ["x", str(moved), str(bench / "refined.mtz")]
    else:
        argv = ["x", str(bench / "refined.cif"), str(REFL)]
    assert C._main(argv) == expected
    out = capsys.readouterr().out
    assert json.loads(out[:out.rindex("}") + 1])["verdict"]
