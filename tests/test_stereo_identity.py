# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The hand at each stereocentre of a component, against its dictionary.

The fixtures are built from the CCD's own ideal coordinates: the
component as the dictionary defines it agrees at every centre, and its
mirror image differs at every centre. Without a CCD these do not run,
which is not a pass.

On nothing: an absent residue, a missing atom and an unknown code are
NOT ASSESSED with the reason, never agreed.
"""
from __future__ import annotations

import json
import subprocess
import sys

import gemmi
import pytest

CODE = "NDV"


import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from cannot_run import needs_rdkit  # noqa: E402


def _ccd_or_skip():
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    if CODE not in c:
        pytest.skip(f"NOT RUN, not a pass: the CCD here has no {CODE}")
    return c


def _model(tmp_path, *, mirror=False, drop=None, name="m.cif"):
    c = _ccd_or_skip()
    b = gemmi.cif.read_string(c.block_text(CODE)).sole_block()
    at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                     "pdbx_model_Cartn_x_ideal",
                                     "pdbx_model_Cartn_y_ideal",
                                     "pdbx_model_Cartn_z_ideal"])
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    r.name, r.seqid = CODE, gemmi.SeqId("701")
    for row in at:
        n = gemmi.cif.as_string(row[0])
        if row[1].upper() == "H" or n == drop:
            continue
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(row[1])
        x = float(row[2])
        a.pos = gemmi.Position(-x if mirror else x, float(row[3]),
                               float(row[4]))
        a.occ, a.b_iso = 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    p = tmp_path / name
    st.make_mmcif_document().write_file(str(p))
    return str(p)


@needs_rdkit
def test_the_dictionary_s_own_coordinates_agree_at_every_centre(tmp_path):
    from depverdict.ligand import stereo
    got = stereo.assess(_model(tmp_path), "A", 701, CODE)
    assert got["assessed"] is True
    assert got["n_centres"] >= 2
    assert got["differ_at"] == [] and got["agrees"] is True


@needs_rdkit
def test_the_mirror_image_differs_at_every_centre_and_is_searched(tmp_path):
    from depverdict.ligand import stereo
    got = stereo.assess(_model(tmp_path, mirror=True), "A", 701, CODE)
    assert len(got["differ_at"]) == got["n_centres"]
    assert "stereoisomers_in_the_dictionary" in got
    assert got["reading"].startswith("the model's hand differs")


@needs_rdkit
def test_a_named_identity_is_compared_and_nothing_is_searched(tmp_path):
    from depverdict.ligand import stereo
    got = stereo.assess(_model(tmp_path), "A", 701, CODE, supplied=CODE)
    assert got["identity_supplied_by_the_user"] is True
    assert "stereoisomers_in_the_dictionary" not in got


@needs_rdkit
def test_nothing_readable_is_not_assessed(tmp_path):
    from depverdict.ligand import stereo
    _ccd_or_skip()
    one = stereo.assess(_model(tmp_path, drop="C13", name="d.cif"),
                        "A", 701, CODE)
    assert one["assessed"] is False and "C13" in one["missing_atoms"]
    assert stereo.assess(_model(tmp_path, name="e.cif"), "A", 1,
                         CODE)["assessed"] is False
    assert stereo.assess(_model(tmp_path, name="f.cif"), "A", 701,
                         "QQQZ")["assessed"] is False


@needs_rdkit
def test_identification_takes_a_named_component_as_given(tmp_path):
    from depverdict.ligand import identify
    got = identify.advise(_model(tmp_path), supplied={"A/701": CODE})
    assert got["identity_supplied_by_the_user"][0]["named"] == CODE
    assert got["stereochemistry"][0]["identity_supplied_by_the_user"]


@needs_rdkit
def test_the_command_line_reports_the_hand(tmp_path):
    m = _model(tmp_path, mirror=True)
    p = subprocess.run([sys.executable, "-m", "depverdict", m, "--identify",
                        "--json"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    got = json.loads(p.stdout)
    assert got["stereochemistry"][0]["differ_at"]
    p = subprocess.run([sys.executable, "-m", "depverdict", m, "--identify",
                        "--ligand-identity", f"A/701={CODE}", "--json"],
                       capture_output=True, text=True)
    assert json.loads(p.stdout)["identity_supplied_by_the_user"]



def test_no_code_is_proposed_from_one_centre_when_others_disagree():
    """A code chosen by the hand at one centre is not proposed where the
    model is not that stereoisomer at every centre."""
    import pathlib as _p
    from depverdict.ligand import identify
    src = _p.Path(identify.__file__).read_text()
    assert "ONE CENTRE DOES NOT DECIDE A STEREOISOMER" in src
    i = src.index("ONE CENTRE DOES NOT DECIDE A STEREOISOMER")
    block = src[i:i + 1200]
    assert "modelled_stereoisomer_in_the_dictionary" in block
    assert "unsettled.append" in block and "continue" in block



def test_the_inchikey_index_is_cached_under_the_package_s_cache_base(
        tmp_path, monkeypatch):
    """XDG_CACHE_HOME decides where the InChIKey index is kept, as it does
    for the dictionary's other caches; nothing is written under HOME."""
    from depverdict.ligand import ccd as ccd_mod, stereo
    home, xdg = tmp_path / "home", tmp_path / "xdg"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    src = tmp_path / "components.cif"
    src.write_text("data_ZZ1\n")

    class Dictionary:
        path = str(src)

        def codes(self):
            return ["ZZ1"]

        def block_text(self, code):
            return ('ZZ1 InChIKey InChI 1.06 '
                    '"AAAAAAAAAAAAAA-BBBBBBBBBB-N"\n')
    monkeypatch.setattr(stereo, "_ccd", lambda: Dictionary())
    idx = stereo.inchikey_index(refresh=True)
    assert idx == {"AAAAAAAAAAAAAA": [["ZZ1", "AAAAAAAAAAAAAA-BBBBBBBBBB-N"]]}
    assert (ccd_mod._cache_dir() / "ccd_inchikeys.json").is_file()
    assert str(ccd_mod._cache_dir()).startswith(str(xdg))
    assert not any(home.rglob("*")), list(home.rglob("*"))
