# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A vacated site whose difference density reaches the floor is occupied,
also where no empty-space null could be formed.

`driver.vacated_water_sites` judges each site a deletion vacated. The
floor (`VACATED_SITE_FLOOR_SIGMA`) decides whatever the null says, so a
site measured at or above it is OCCUPIED, and that holds as well when the
null could not be formed (no empty position at the clearance, as in a
packed cell): the measurement at the site exists either way. A site whose
density was not measured at all stays `not_assessed`. The cycle is rolled
back in both cases; what changes is what the depositor is told. The
density layer is replaced by stand-ins, so nothing here needs CCP4.
"""
from __future__ import annotations

import gemmi

from depverdict.orchestrate import driver as D


def _model(path):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "GLY", gemmi.SeqId(1, " ")
    a = gemmi.Atom()
    a.name, a.element, a.pos = "CA", gemmi.Element("C"), \
        gemmi.Position(5, 5, 5)
    r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.make_mmcif_document().write_file(str(path))
    return path


def _judge(tmp_path, monkeypatch, assessment):
    from depverdict.diagnose import density, omit_site
    from depverdict.ligand import density as ligand_density

    class _Maps:
        def __init__(self, path):
            pass

        def assert_matches_model(self, st):
            return None
    monkeypatch.setattr(density, "Maps", _Maps)
    monkeypatch.setattr(ligand_density, "EmptySpace", lambda st: None)
    monkeypatch.setattr(omit_site, "assess_removal",
                        lambda pos, maps, st, empty=None: dict(assessment))
    removed = [{"where": "W/1", "positions": [[10.0, 10.0, 10.0]],
                "grounds": ["serious_clash"]}]
    return D.vacated_water_sites(removed, str(_model(tmp_path / "m.cif")),
                                 str(tmp_path / "maps.mtz"))


def test_a_site_at_the_floor_is_occupied_where_no_null_could_be_formed(
        tmp_path, monkeypatch):
    got = _judge(tmp_path, monkeypatch, {
        "state": "not_assessed", "observed_mean": 6.12,
        "why": "the null could not be formed: no empty position"})
    assert got["occupied"] == ["W/1"] and got["not_assessed"] == [], got
    assert "floor" in got["assessed"][0]["why"]


def test_a_site_below_the_floor_without_a_null_stays_not_assessed(
        tmp_path, monkeypatch):
    got = _judge(tmp_path, monkeypatch, {
        "state": "not_assessed", "observed_mean": 1.0,
        "why": "the null could not be formed: no empty position"})
    assert got["not_assessed"] == ["W/1"] and got["occupied"] == [], got


def test_a_site_whose_density_was_not_measured_stays_not_assessed(
        tmp_path, monkeypatch):
    got = _judge(tmp_path, monkeypatch, {
        "state": "not_assessed",
        "why": "1 of 1 position(s) are still occupied by an atom"})
    assert got["not_assessed"] == ["W/1"], got


def test_the_rollback_names_what_the_deletion_removed():
    assert D.removed_solvent_named(
        {"removed_waters": [], "removed_additives": [{"where": "C/403"}]}
    ) == "1 additive(s)"
    assert D.removed_solvent_named(
        {"removed_waters": [{}, {}], "removed_additives": [{}]}
    ) == "2 water(s) and 1 additive(s)"
    assert D.removed_solvent_named({"removed_waters": [{}]}) == "1 water(s)"
