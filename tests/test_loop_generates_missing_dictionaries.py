# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the restraint dictionaries the decision loop generates.

For every non-polymer component of the run's model that the monomer
library lacks and the run's own dictionary does not define, the loop
generates a dictionary from the CCD with AceDRG, caches it in the run
directory, merges it with the run's dictionary, and gives that one file
to every state measurement and every operation that reads restraints.
Each dictionary is recorded with its source and the CCD copy it came
from; a component AceDRG cannot make one for is recorded as could-not-run
and gets none.

The component here is invented (`ZQX`), and AceDRG, the CCD and the
library lookup are replaced by stand-ins, so the controls run anywhere.
The last control runs AceDRG itself on a component the CCD defines and
the monomer library lacks, built from the CCD's own ideal coordinates,
and reports that it could not run where CCP4 or the CCD is absent.
"""
import importlib.util
import json
import pathlib
import subprocess

import gemmi
import pytest

from depverdict import ccp4, dictionaries
from depverdict.ligand import restraints
from depverdict.orchestrate import driver

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"

DICTIONARY = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
{code} {code} 'invented component' non-polymer 3 3 .

data_comp_{code}
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
{code} C1 C CH3
{code} C2 C CH2
{code} O3 O OH1
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
_chem_comp_bond.value_dist
_chem_comp_bond.value_dist_esd
{code} C1 C2 single 1.520 0.020
{code} C2 O3 single 1.430 0.020
"""


def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _model_with(tmp_path, code="ZQX"):
    """The synthetic model with one invented non-polymer component."""
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    ch = gemmi.Chain("L")
    res = gemmi.Residue()
    res.name, res.seqid, res.het_flag = code, gemmi.SeqId(1, " "), "H"
    for i, (name, el) in enumerate((("C1", "C"), ("C2", "C"), ("O3", "O"))):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(el)
        a.pos = gemmi.Position(10.0 + 1.4 * i, 12.0, 14.0)
        a.occ, a.b_iso = 1.0, 30.0
        res.add_atom(a)
    ch.add_residue(res)
    st[0].add_chain(ch)
    st.setup_entities()
    out = tmp_path / "model_with_ligand.cif"
    st.make_mmcif_document().write_file(str(out))
    return str(out)


class _CCD:
    def __init__(self, path):
        self.path = str(path)

    def __len__(self):
        return 1

    def build_date(self):
        return {"date": "2026-01-02", "source": "newest_component_revision",
                "text": "an invented copy"}

    def block_text(self, code):
        return (f"data_{code}\n_chem_comp.id {code}\n"
                f"_chem_comp.pdbx_modified_date 2026-01-02\n")


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """The library lookup says ZQX is absent; AceDRG writes an invented
    dictionary; the CCD is a one-line file. `calls` counts AceDRG runs."""
    ccd = tmp_path / "components.cif"
    ccd.write_text("data_ZQX\n")
    calls = []
    behaviour = {"raise": None, "match": True}

    def coverage(codes):
        return {"available": True, "monomer_library": "invented",
                "components": {c: {"in_monomer_library": c != "ZQX"}
                               for c in codes}}

    def generate(out_dir, code="", timeout=1800, **kw):
        calls.append(code)
        if behaviour["raise"] is not None:
            raise behaviour["raise"]
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{code}.cif"
        p.write_text(DICTIONARY.format(code=code))
        return {"dictionary": str(p), "log": str(out / "log"),
                "n_heavy_atoms_defined": 3,
                "atom_names_match_ccd": behaviour["match"],
                "atom_names_missing_vs_ccd": [] if behaviour["match"]
                else ["N4"],
                "atom_names_extra_vs_ccd": [], "acedrg_defect": "CLEAN"}

    monkeypatch.setattr(restraints, "coverage", coverage)
    monkeypatch.setattr(restraints, "shared", lambda: _CCD(ccd))
    monkeypatch.setattr(restraints, "find_acedrg", lambda: "acedrg-stand-in")
    monkeypatch.setattr(restraints, "_acedrg_version",
                        lambda cwd: {"program": "acedrg-stand-in",
                                     "version": "0"})
    monkeypatch.setattr(restraints, "generate", generate)
    return {"calls": calls, "behaviour": behaviour, "ccd": ccd}


def test_a_component_the_library_lacks_gets_a_dictionary_in_the_runs_libin(
        tmp_path, stand_ins):
    model = _model_with(tmp_path)
    given = tmp_path / "given.cif"
    given.write_text(DICTIONARY.format(code="YQY"))
    rec = restraints.generate_missing(model, str(tmp_path / "gen"),
                                      libin=str(given))
    assert list(rec["generated"]) == ["ZQX"], rec["could_not_run"]
    e = rec["generated"]["ZQX"]
    assert e["source"] == "the CCD, through AceDRG"
    assert e["ccd_path"] == str(stand_ins["ccd"])
    assert len(e["ccd_sha256"]) == 64
    assert e["ccd_newest_revision"] == "2026-01-02"
    assert e["component_modified_date"] == "2026-01-02"
    assert pathlib.Path(rec["libin"]).name == restraints.MERGED_NAME
    assert dictionaries.components_in(rec["libin"]) == ["YQY", "ZQX"]
    assert rec["libin_given"] == str(given)


def test_a_cached_dictionary_from_the_same_copy_is_reused(tmp_path,
                                                         stand_ins):
    model = _model_with(tmp_path)
    for _ in (1, 2):
        rec = restraints.generate_missing(model, str(tmp_path / "gen"))
    assert stand_ins["calls"] == ["ZQX"]
    assert rec["generated"]["ZQX"]["reused_from_cache"] is True


def test_where_acedrg_fails_the_component_is_could_not_run(tmp_path,
                                                           stand_ins):
    stand_ins["behaviour"]["raise"] = restraints.AceDRGFailed("invented")
    model = _model_with(tmp_path)
    rec = restraints.generate_missing(model, str(tmp_path / "gen"))
    assert rec["generated"] == {}
    assert "invented" in rec["could_not_run"]["ZQX"]
    assert rec["libin"] is None


def test_a_dictionary_naming_other_atoms_than_the_ccd_is_not_used(
        tmp_path, stand_ins):
    stand_ins["behaviour"]["match"] = False
    model = _model_with(tmp_path)
    rec = restraints.generate_missing(model, str(tmp_path / "gen"))
    assert rec["generated"] == {} and rec["libin"] is None
    assert "names atoms" in rec["could_not_run"]["ZQX"]


@pytest.mark.parametrize("failure", [
    subprocess.TimeoutExpired(cmd="acedrg", timeout=1),
    RuntimeError("an output that does not parse"),
    ccp4.Ccp4NotEnterable("a CCP4 that cannot be entered")],
    ids=["timeout", "unparsable", "not_enterable"])
def test_any_failure_for_one_component_is_its_could_not_run(
        tmp_path, stand_ins, failure):
    stand_ins["behaviour"]["raise"] = failure
    model = _model_with(tmp_path)
    rec = restraints.generate_missing(model, str(tmp_path / "gen"))
    assert rec["generated"] == {} and rec["libin"] is None
    assert type(failure).__name__ in rec["could_not_run"]["ZQX"]


def test_a_failure_before_any_component_is_every_components_could_not_run(
        tmp_path, stand_ins, monkeypatch):
    def unreadable():
        raise RuntimeError("an unreadable copy")
    monkeypatch.setattr(restraints, "shared", unreadable)
    rec = restraints.generate_missing(_model_with(tmp_path),
                                      str(tmp_path / "gen"))
    assert "an unreadable copy" in rec["could_not_run"]["ZQX"]
    assert rec["libin"] is None and stand_ins["calls"] == []


def test_nothing_missing_runs_no_acedrg_and_leaves_the_dictionary_as_given(
        tmp_path, stand_ins):
    given = tmp_path / "given.cif"
    given.write_text(DICTIONARY.format(code="ZQX"))
    model = _model_with(tmp_path)
    before = given.read_bytes()
    rec = restraints.generate_missing(model, str(tmp_path / "gen"),
                                      libin=str(given))
    assert stand_ins["calls"] == []
    assert rec["libin"] == str(given) and given.read_bytes() == before
    assert not (tmp_path / "gen").exists()


def _run(tmp_path, monkeypatch, reflections="data.mtz"):
    """One cycle of the loop on a stub operation that reads `libin`,
    recording the dictionary each state measurement and the operation
    were given."""
    H = _H()
    seen = {"state": [], "operation": []}

    def op(*, model, out_dir, libin="", **kw):
        seen["operation"].append(libin)
        return H.stub_call(model=model, out_dir=out_dir)

    resolved = H.stub_resolved(op, optional={"libin": ""})
    monkeypatch.setattr(driver, "resolve", lambda oid: resolved)

    def state_of(model, **kw):
        seen["state"].append(kw.get("libin"))
        b = H.brief(model)
        return b
    monkeypatch.setattr(driver, "state_of", state_of)
    seq = [H.decision()]
    summary = driver.run(str(SYNTH), lambda s, rows: seq.pop(0) if seq
                         else None, str(tmp_path / "run"),
                         reflections=reflections, secondary=False,
                         r_free_interval=0.0047)
    return seen, summary


def test_the_generated_dictionary_reaches_every_state_and_the_operation(
        tmp_path, monkeypatch):
    made = tmp_path / "made.cif"
    made.write_text(DICTIONARY.format(code="ZQX"))
    monkeypatch.setattr(restraints, "generate_missing",
                        lambda model, out_dir, libin=None: {
                            "libin": str(made), "generated": {"ZQX": {}},
                            "could_not_run": {}})
    seen, summary = _run(tmp_path, monkeypatch)
    assert seen["state"] and set(seen["state"]) == {str(made)}, seen
    assert seen["operation"] == [str(made)], seen
    assert summary["restraint_dictionary_used"] == str(made)
    assert summary["restraint_dictionaries_generated"]["generated"]


def test_the_loop_records_a_failure_of_the_step_and_goes_on(tmp_path,
                                                            monkeypatch):
    def raises(model, out_dir, libin=None):
        raise RuntimeError("an invented failure")
    monkeypatch.setattr(restraints, "generate_missing", raises)
    seen, summary = _run(tmp_path, monkeypatch)
    rec = summary["restraint_dictionaries_generated"]
    assert "an invented failure" in rec["could_not_run"]["*"]
    assert set(seen["state"]) == {None} and seen["operation"] == [""]


def test_with_nothing_missing_every_route_reads_the_dictionary_as_before(
        tmp_path, monkeypatch):
    monkeypatch.setattr(restraints, "coverage", lambda codes: {
        "available": True, "monomer_library": "invented",
        "components": {c: {"in_monomer_library": True} for c in codes}})
    seen, _summary = _run(tmp_path, monkeypatch)
    assert set(seen["state"]) == {None} and seen["operation"] == [""], seen


def test_acedrg_on_a_component_the_library_lacks(tmp_path):
    """AceDRG itself, on a component the CCD defines and the monomer
    library lacks, from the CCD's ideal coordinates. Could not run where
    CCP4, AceDRG, the monomer library or the CCD is absent."""
    try:
        ccd = restraints.shared()
        restraints.find_acedrg()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    if ccd.monomer_library is None:
        pytest.skip("COULD NOT RUN: no monomer library here")
    code = next((c for c in ("SYX", "0AQ", "YDD")
                 if c in ccd and ccd.in_monomer_library(c) is False), None)
    if code is None:
        pytest.skip("COULD NOT RUN: no candidate component is in this CCD "
                    "and absent from this monomer library")
    comp = ccd.get(code)
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, res = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    res.name, res.seqid, res.het_flag = code, gemmi.SeqId(1, " "), "H"
    for name, xyz in comp.ideal_coords(heavy_only=True).items():
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(comp.element_of(name))
        a.pos = gemmi.Position(*[25.0 + v for v in xyz])
        a.occ, a.b_iso = 1.0, 30.0
        res.add_atom(a)
    ch.add_residue(res)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    model = tmp_path / "one_component.cif"
    st.make_mmcif_document().write_file(str(model))
    rec = restraints.generate_missing(str(model), str(tmp_path / "gen"))
    assert list(rec["generated"]) == [code], rec["could_not_run"]
    assert rec["generated"][code]["acedrg_version"]
    assert dictionaries.components_in(rec["libin"]) == [code]
