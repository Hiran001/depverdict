# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An R-free that could not be measured names its real cause and remedy.

What each arm establishes:

  * **A component is named by the model's own code.** REFMAC reads a
    five-character code under a three-character substitute
    (`refine.longcode`) and names the substitute when it stops. The
    refusal, the recorded remedy and the depositor's question name the code
    in the depositor's file, with REFMAC's name kept beside it, and the
    record of generating a dictionary is found under that code. A record
    naming the substitute would ask for a code the depositor has never
    seen.
  * **A covalent link the package cannot describe asks for a link
    dictionary.** Its cause is `covalent_link_not_described`, which is the
    depositor's to remedy, and the remedy is a dictionary defining the link
    with its modifications, not "a reflection file REFMAC can read".
  * **A link to a carbon already at full valence is refused before AceDRG
    is run**, naming the bond-order change, rather than handing AceDRG an
    instruction it refuses with a valence error.
  * **The map route without a refinement reads a file of Friedel pairs**
    through their mean, as the refinement does.

Every fixture is built here. The arm that runs REFMAC declares itself NOT
RUN where CCP4 is absent, which is not a pass.
"""
from __future__ import annotations

import pathlib
import shutil
import sys

import gemmi
import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from depverdict import ccp4  # noqa: E402
from depverdict.orchestrate import driver, questions, state  # noqa: E402
from depverdict.refine import covalent, refmac  # noqa: E402

ROOT = _HERE.parent
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
F_MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"
LONG = "A1XYZ"


def _fixture():
    if not (SYNTH.is_file() and F_MTZ.is_file()):
        pytest.skip("NOT RUN, not a pass: tests/synthetic is absent; "
                    "tests/make_synthetic.py writes it")


def _with_a_long_code(tmp_path) -> pathlib.Path:
    """The synthetic model with one two-atom component under a
    five-character code that no dictionary defines."""
    _fixture()
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    p0 = st[0][0][0][0].pos
    ch = gemmi.Chain("Z")
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = LONG, gemmi.SeqId(1, " "), "H"
    for i, name in enumerate(("C1", "C2")):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element("C")
        a.pos = gemmi.Position(p0.x + 30.0 + 1.5 * i, p0.y + 30.0,
                               p0.z + 30.0)
        a.occ, a.b_iso = 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    st[0].add_chain(ch)
    st.setup_entities()
    out = tmp_path / "in" / "long_code.cif"
    out.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out))
    return out


def _refmac_or_skip():
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")


# --------------------------------------- a component by the model's own code

def test_refmac_s_refusal_names_the_model_s_code(tmp_path):
    _refmac_or_skip()
    model = _with_a_long_code(tmp_path)
    with pytest.raises(refmac.RefmacFailed) as exc:
        refmac.run(str(model), str(F_MTZ), str(tmp_path / "out"), ncyc=0,
                   require_ligands_preserved=False)
    codes = [n["code"] for n in exc.value.no_restraint_dictionary_for]
    assert codes == [LONG], codes
    assert exc.value.no_restraint_dictionary_for[0].get("refmac_code") \
        not in (None, LONG)


def test_the_recorded_remedy_and_question_name_the_model_s_code(tmp_path):
    _refmac_or_skip()
    model = _with_a_long_code(tmp_path)
    got = state.recalculated_fit(str(model), str(F_MTZ),
                                 work_dir=str(tmp_path / "work"))
    node = got["r_free"]
    assert node["cause"] == "no_restraint_dictionary", node
    assert node["no_restraint_dictionary_for"] == [LONG], node
    assert LONG in node["what_would_supply_it"], node
    un = driver.r_free_not_measured(
        [("run_input", str(model), {"global_fit": {"recalculated": got}})])
    q = questions.r_free_question(un)
    assert q is not None and LONG in q["question"], q and q["question"]
    # What became of generating a dictionary is read under the same code.
    driver.restraint_dictionary_generation(un, {"could_not_run": {
        LONG: "AceDRG's own log classifier reads DEFECT"}})
    assert un[0]["restraint_dictionary_generation"] == {
        LONG: "AceDRG's own log classifier reads DEFECT"}, un[0]


def test_a_substitute_code_is_named_as_the_model_names_it():
    text = "CYS SG to A0E A/1 C15: the dictionary of A0E gives C15 3 H"
    got = refmac.as_the_model_names_it(text, {"A0E": "A1IMD"})
    assert "A1IMD (named A0E for refmac5)" in got and \
        got.count("A1IMD") == 2, got
    assert refmac.as_the_model_names_it("A0EX stays", {"A0E": "A1IMD"}) \
        == "A0EX stays"


# ------------------------------------------- a link that cannot be described

def _through_the_measurement(tmp_path, monkeypatch, exc):
    monkeypatch.setattr(refmac, "run", lambda *a, **k: (_ for _ in ()).throw(
        exc))
    monkeypatch.setattr(refmac, "b_model_mismatch", lambda m: {})
    monkeypatch.setattr(refmac, "keywords_for_measurement",
                        lambda m, k: (None, None))
    from depverdict import maps_from_model
    monkeypatch.setattr(maps_from_model, "compute", lambda *a, **k: (
        _ for _ in ()).throw(RuntimeError("no map in this arm")))
    got = state.recalculated_fit(str(tmp_path / "m.cif"),
                                 str(tmp_path / "d.mtz"),
                                 work_dir=str(tmp_path / "work"))
    un = driver.r_free_not_measured(
        [("run_input", str(tmp_path / "m.cif"),
          {"global_fit": {"recalculated": got}})])
    return got["r_free"], un, questions.r_free_question(un)


def test_a_link_not_described_asks_for_a_link_dictionary(tmp_path,
                                                         monkeypatch):
    exc = refmac.CovalentLinkNotApplied(
        "m.cif: the model declares a covalent link this package cannot "
        "describe so that its modifications apply: CYS A/25 SG to UA9 "
        "B/1 C8: the dictionary of UA9 gives C8 2 hydrogens (H15, H16), "
        "so which and how many leave is not stated by it")
    exc.links = ({"polymer": {"code": "CYS"}, "ligand": {"code": "UA9"}},)
    exc.cause = "covalent_link_not_described"
    node, un, q = _through_the_measurement(tmp_path, monkeypatch, exc)
    assert node["cause"] == "covalent_link_not_described", node
    assert "covalent link to UA9" in node["what_would_supply_it"], node
    assert "reflection file" not in node["what_would_supply_it"], node
    assert un[0]["put_to_the_depositor"] is True, un
    assert q is not None and "UA9" in q["question"], q
    from depverdict.advise import present as P
    assert P.verify(q)["ok"] is True, P.verify(q)


def test_refmac_run_marks_a_link_it_cannot_describe(tmp_path, monkeypatch):
    """The cause is set where `refmac.run` turns the description's refusal
    into its own."""
    _refmac_or_skip()
    _fixture()
    link = {"polymer": {"code": "SER", "chain": "A", "seqid": 10,
                        "atom": "OG", "altloc": ""},
            "ligand": {"code": "UA9", "chain": "Z", "seqid": 1,
                       "atom": "C8", "altloc": ""}}
    monkeypatch.setattr(covalent, "declared_links", lambda m: [link])
    monkeypatch.setattr(covalent, "has_dictionary", lambda c, l=None: True)
    monkeypatch.setattr(refmac, "find_refmacat", lambda: "/bin/true")

    def refuses(*a, **k):
        raise covalent.LinkNotDescribed("which atoms leave is not stated",
                                        [link])
    monkeypatch.setattr(covalent, "describe", refuses)
    with pytest.raises(refmac.CovalentLinkNotApplied) as exc:
        refmac.run(str(SYNTH), str(F_MTZ), str(tmp_path / "out"), ncyc=0,
                   require_ligands_preserved=False)
    assert getattr(exc.value, "cause", None) == \
        "covalent_link_not_described"


# --------------------------------------- a carbon already at full valence

CARBONYL = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
XKT XKT ketone non-polymer 10 4 .
data_comp_XKT
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
XKT C1 C CH3
XKT C2 C C
XKT O2 O O
XKT C3 C CH3
XKT H11 H H
XKT H12 H H
XKT H13 H H
XKT H31 H H
XKT H32 H H
XKT H33 H H
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
_chem_comp_bond.value_dist
_chem_comp_bond.value_dist_esd
XKT C1 C2 single 1.50 0.02
XKT C2 O2 double 1.22 0.02
XKT C2 C3 single 1.50 0.02
XKT C1 H11 single 0.97 0.02
XKT C1 H12 single 0.97 0.02
XKT C1 H13 single 0.97 0.02
XKT C3 H31 single 0.97 0.02
XKT C3 H32 single 0.97 0.02
XKT C3 H33 single 0.97 0.02
"""


def _ketone(tmp_path):
    """The ketone's dictionary alone, read without the monomer library,
    so the arm needs no CCP4."""
    p = tmp_path / "XKT.cif"
    p.write_text(CARBONYL)
    ml = gemmi.MonLib()
    ml.read_monomer_cif(str(p))
    r = gemmi.Residue()
    r.name = "XKT"
    for n in ("C1", "C2", "O2", "C3"):
        a = gemmi.Atom()
        a.name = n
        r.add_atom(a)
    return ml, r


def test_a_link_to_a_carbonyl_carbon_names_the_bond_order_change(tmp_path):
    ml, r = _ketone(tmp_path)
    leaves, why = covalent._leaving(ml, "XKT", "C2", r)
    assert leaves is None, (leaves, why)
    assert "bond order" in why and "O2" in why, why


def test_a_methyl_carbon_and_an_oxygen_are_judged_as_before(tmp_path):
    ml, r = _ketone(tmp_path)
    leaves, why = covalent._leaving(ml, "XKT", "C1", r)
    assert leaves is None and "3 hydrogens" in why, why
    leaves, why = covalent._leaving(ml, "XKT", "O2", r)
    assert leaves == [] and "nothing leaves" in why, why


# ------------------------------------------ the map route reads Friedel pairs

def test_the_map_route_reads_a_file_of_friedel_pairs(tmp_path):
    _fixture()
    from depverdict import maps_from_model
    src = gemmi.read_mtz_file(str(F_MTZ))
    a = np.array(src, copy=True)
    lab = [c.label for c in src.columns]
    f, s = a[:, lab.index("F")], a[:, lab.index("SIGF")]
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = src.spacegroup
    m.set_cell_for_all(src.cell)
    m.add_dataset("pairs")
    for name, t in (("FreeR_flag", "I"), ("F(+)", "G"), ("SIGF(+)", "L"),
                    ("F(-)", "G"), ("SIGF(-)", "L")):
        m.add_column(name, t)
    m.set_data(np.column_stack([a[:, :3], a[:, lab.index("FreeR_flag")],
                                f, s, f, s]).astype(np.float32))
    pairs = tmp_path / "in" / "pairs.mtz"
    pairs.parent.mkdir(parents=True, exist_ok=True)
    m.write_to_file(str(pairs))
    got = maps_from_model.compute(str(SYNTH), str(pairs),
                                  str(tmp_path / "maps.mtz"))
    assert got["observation_columns"] == ["FMEAN", "SIGFMEAN"], got
    assert got["mean_amplitude_from_friedel_pairs"][
        "reflections_with_both_mates"] == len(a)
    assert {"FWT", "DELFWT"} <= {c.label for c in gemmi.read_mtz_file(
        got["output"]).columns}
