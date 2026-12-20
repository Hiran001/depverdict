# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for which generated dictionaries the decision loop uses, and for
finding a component the monomer library holds under a reserved file name.

A dictionary AceDRG writes is not used, and its component is recorded as
could-not-run with the reason, where AceDRG's own log classifier reads
DEFECT or NO_LOG, where the dictionary defines more than one atom and no
bond, or where a copy of the component in the model carries a heavy atom
the dictionary does not define. The same test is applied to a dictionary
reused from the run's cache. A cached dictionary changed since it was made
is regenerated; a library that cannot be consulted generates nothing; and
a failure while recording one component is that component's could-not-run.

The library holds a component whose code is a reserved device name on
Windows as `<first letter>/<CODE>_<CODE>.cif`, and every lookup finds it
there.

AceDRG, the CCD and the library lookup are the stand-ins of
`test_loop_generates_missing_dictionaries.py`, so these run anywhere; the
last control reads the installed CCP4 library and reports that it could
not run without one.
"""
import importlib.util
import json
import pathlib

import gemmi
import pytest

from depverdict.ligand import ccd, restraints
from depverdict.refine import covalent

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_D = _load("test_loop_generates_missing_dictionaries")
stand_ins = _D.stand_ins


def _wrap_generate(monkeypatch, change):
    real = restraints.generate

    def wrapped(*a, **k):
        g = real(*a, **k)
        change(g)
        return g
    monkeypatch.setattr(restraints, "generate", wrapped)


@pytest.mark.parametrize("verdict", ["DEFECT", "NO_LOG"])
def test_a_dictionary_acedrg_s_classifier_does_not_clear_is_not_used(
        tmp_path, stand_ins, monkeypatch, verdict):
    _wrap_generate(monkeypatch, lambda g: g.update(acedrg_defect=verdict))
    rec = restraints.generate_missing(_D._model_with(tmp_path),
                                      str(tmp_path / "gen"))
    assert not rec["generated"], rec["generated"]
    assert verdict in rec["could_not_run"]["ZQX"], rec["could_not_run"]
    assert rec["merged"] is None and rec["libin"] is None
    assert not (tmp_path / "gen" / "ZQX" /
                restraints.GENERATION_RECORD).exists()


def test_the_record_names_the_starting_conformer_used(
        tmp_path, stand_ins, monkeypatch):
    """What `generate` reports of a second run from the CCD entry's
    coordinates reaches the run's record, so a reader can tell it."""
    _wrap_generate(monkeypatch, lambda g: g.update(
        starting_conformer="the CCD entry's coordinates",
        first_attempt_log="first.log"))
    rec = restraints.generate_missing(_D._model_with(tmp_path),
                                      str(tmp_path / "gen"))
    e = rec["generated"]["ZQX"]
    assert e["starting_conformer"] == "the CCD entry's coordinates"
    assert e["first_attempt_log"] == "first.log"


def test_a_dictionary_with_atoms_and_no_bond_is_not_used(
        tmp_path, stand_ins, monkeypatch):
    def strip_bonds(g):
        p = pathlib.Path(g["dictionary"])
        s = p.read_text()
        i = s.find("loop_\n_chem_comp_bond.")
        if i >= 0:
            p.write_text(s[:i])
    _wrap_generate(monkeypatch, strip_bonds)
    rec = restraints.generate_missing(_D._model_with(tmp_path),
                                      str(tmp_path / "gen"))
    assert not rec["generated"], rec["generated"]
    assert "no bond" in rec["could_not_run"]["ZQX"], rec["could_not_run"]


def test_a_model_atom_the_dictionary_does_not_define_is_not_used(
        tmp_path, stand_ins):
    m = pathlib.Path(_D._model_with(tmp_path))
    st = gemmi.read_structure(str(m))
    for ch in st[0]:
        for res in ch:
            if res.name == "ZQX":
                res[0].name = "C9"
    st.make_mmcif_document().write_file(str(m))
    rec = restraints.generate_missing(str(m), str(tmp_path / "gen"))
    assert not rec["generated"], rec["generated"]
    why = rec["could_not_run"]["ZQX"]
    assert "C9" in why and "L/1" in why, why


def test_a_hydrogen_the_dictionary_does_not_define_does_not_refuse_it(
        tmp_path, stand_ins):
    """Guard: only heavy atoms are compared; a hydrogen name the
    dictionary lacks is left to the refinement, as before."""
    m = pathlib.Path(_D._model_with(tmp_path))
    st = gemmi.read_structure(str(m))
    for ch in st[0]:
        for res in ch:
            if res.name == "ZQX":
                h = gemmi.Atom()
                h.name, h.element = "H99", gemmi.Element("H")
                h.pos, h.occ, h.b_iso = gemmi.Position(9, 12, 14), 1.0, 30.0
                res.add_atom(h)
    st.make_mmcif_document().write_file(str(m))
    rec = restraints.generate_missing(str(m), str(tmp_path / "gen"))
    assert "ZQX" in rec["generated"], rec["could_not_run"]


def test_a_cached_dictionary_is_tested_again_before_reuse(
        tmp_path, stand_ins):
    m = _D._model_with(tmp_path)
    r1 = restraints.generate_missing(m, str(tmp_path / "gen"))
    assert "ZQX" in r1["generated"]
    marker = tmp_path / "gen" / "ZQX" / restraints.GENERATION_RECORD
    prev = json.loads(marker.read_text())
    prev["acedrg_defect"] = "DEFECT"
    marker.write_text(json.dumps(prev))
    r2 = restraints.generate_missing(m, str(tmp_path / "gen"))
    assert stand_ins["calls"] == ["ZQX"], stand_ins["calls"]
    assert not r2["generated"] and "DEFECT" in r2["could_not_run"]["ZQX"]


def test_a_cached_dictionary_changed_since_it_was_made_is_regenerated(
        tmp_path, stand_ins):
    m = _D._model_with(tmp_path)
    r1 = restraints.generate_missing(m, str(tmp_path / "gen"))
    p = pathlib.Path(r1["generated"]["ZQX"]["dictionary"])
    p.write_text(p.read_text() + "# changed\n")
    restraints.generate_missing(m, str(tmp_path / "gen"))
    assert stand_ins["calls"] == ["ZQX", "ZQX"], stand_ins["calls"]


def test_a_library_that_cannot_be_consulted_generates_nothing(
        tmp_path, stand_ins, monkeypatch):
    monkeypatch.setattr(restraints, "coverage", lambda codes: {
        "available": True, "monomer_library": None,
        "components": {c: {"in_monomer_library": None} for c in codes}})
    rec = restraints.generate_missing(_D._model_with(tmp_path),
                                      str(tmp_path / "gen"))
    assert stand_ins["calls"] == [] and not rec["generated"], rec
    assert "ZQX" in rec["components"]["undecided"]


def test_a_failure_while_recording_one_component_is_its_could_not_run(
        tmp_path, stand_ins, monkeypatch):
    def boom(_text):
        raise ValueError("planted while recording")
    monkeypatch.setattr(restraints, "_modified_date", boom)
    rec = restraints.generate_missing(_D._model_with(tmp_path),
                                      str(tmp_path / "gen"))
    assert not rec["generated"]
    assert "planted while recording" in rec["could_not_run"]["ZQX"], rec


# ------------------------------------------- the library's reserved names

def _library(tmp_path):
    lib = tmp_path / "monomers"
    (lib / "c").mkdir(parents=True)
    (lib / "c" / "COM_COM.cif").write_text("data_comp_COM\n")
    (lib / "c" / "CYS.cif").write_text("data_comp_CYS\n")
    return lib


def test_a_component_held_under_a_reserved_file_name_is_found(tmp_path):
    lib = _library(tmp_path)
    c = ccd.CCD.__new__(ccd.CCD)
    c.monomer_library = lib
    assert c.monomer_path("COM") == lib / "c" / "COM_COM.cif"
    assert c.in_monomer_library("COM") is True
    assert c.monomer_path("CYS") == lib / "c" / "CYS.cif"
    assert c.in_monomer_library("CON") is False


def test_the_link_route_finds_a_reserved_file_name_too(tmp_path,
                                                       monkeypatch):
    lib = _library(tmp_path)
    monkeypatch.setattr(covalent, "_library_path", lambda: str(lib))
    assert covalent.has_dictionary("COM") is True
    assert covalent.has_dictionary("CON") is False


def test_no_component_of_the_installed_library_is_called_absent(tmp_path):
    """Every component file of the installed CCP4 monomer library is found
    by its code, the reserved-name files included."""
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD copy "
                    f"({type(exc).__name__})")
    if c.monomer_library is None:
        pytest.skip("NOT RUN, not a pass: no CCP4 monomer library")
    missed, n = [], 0
    for d in sorted(pathlib.Path(c.monomer_library).iterdir()):
        if not d.is_dir() or len(d.name) != 1:
            continue
        for f in d.glob("*.cif"):
            code = f.stem.split("_")[0]
            if f.stem not in (code, f"{code}_{code}"):
                continue
            n += 1
            if c.monomer_path(code) is None:
                missed.append(f.name)
    assert n > 1000, n
    assert not missed, missed[:20]
