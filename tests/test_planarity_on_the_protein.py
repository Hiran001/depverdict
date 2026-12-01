# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Planarity on the protein is corrected as standard geometry.

A protein side chain's plane is projected onto its best-fit plane with the
main chain held, and the density is not a condition. The peptide plane
spans two residues and is left for a person. A ligand's plane keeps the
conformer route. These controls build a side chain out of plane, run the
writer, and check the decision path from the report row to the operation.

On nothing: a residue with no plane out of tolerance is declined with the
count of planes examined, which is asserted here.
"""
from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import gemmi
import numpy as np
import pytest

from depverdict.geometry import fix, library, measure
from depverdict.orchestrate import policy as P
from depverdict.orchestrate import state as S

SYNTH = pathlib.Path(__file__).resolve().parent / "synthetic" / "synthetic.cif"
GUANIDINIUM = ("CZ", "NE", "NH1", "NH2")


def _library_or_skip():
    try:
        return library.restraints({"ARG"})
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no CCP4 monomer library here "
                    f"({exc})")


def _arg_out_of_plane(tmp_path, shift):
    """One arginine, built from the library's own coordinates, with NH1
    moved off the guanidinium plane by `shift` Angstrom."""
    comp = _library_or_skip()["ARG"]
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(150, 150, 150, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid, res.entity_type = ("ARG", gemmi.SeqId("1"),
                                            gemmi.EntityType.Polymer)
    for x in comp.atoms:
        if x.is_hydrogen() or x.id == "OXT":
            continue
        a = gemmi.Atom()
        a.name, a.element = x.id, x.el
        a.pos = gemmi.Position(x.xyz.x, x.xyz.y, x.xyz.z)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    ch, res = st[0]["A"], st[0]["A"][0]
    pts = np.array([[res.find_atom(n, "*").pos.x, res.find_atom(n, "*").pos.y,
                     res.find_atom(n, "*").pos.z] for n in GUANIDINIUM])
    normal = np.linalg.svd(pts - pts.mean(axis=0))[2][-1] * shift
    a = res.find_atom("NH1", "*")
    a.pos = gemmi.Position(a.pos.x + normal[0], a.pos.y + normal[1],
                           a.pos.z + normal[2])
    (tmp_path / "in").mkdir()
    out = tmp_path / "in" / "model.cif"
    st.make_mmcif_document().write_file(str(out))
    return out, ch.name, res.seqid.num


def _residue(path, chain, num):
    st = gemmi.read_structure(str(path))
    return next(r for r in st[0][chain] if r.seqid.num == num)


def _guanidinium_rms(res):
    return measure.plane_rms([res.find_atom(n, "*").pos for n in GUANIDINIUM])


def test_a_side_chain_out_of_plane_is_made_planar(tmp_path):
    _library_or_skip()
    model, chain, num = _arg_out_of_plane(tmp_path, 0.3)
    before = _residue(model, chain, num)
    rms_before = _guanidinium_rms(before)
    # A 0.3 A shift of one of four atoms gives an RMS of about 0.04 A,
    # twice the library's sigma of 0.02.
    assert rms_before > 0.03, rms_before
    rec = fix.apply(str(model), [{"op": "plane", "chain": chain,
                                  "seqid": num, "icode": "", "altloc": ""}],
                    str(tmp_path / "out"), geometry_only=True)
    assert rec["density_assessed"] is False
    applied = rec.get("operations_applied") or []
    assert len(applied) == 1, rec
    assert applied[0]["density_condition"] == fix.DENSITY_NOT_A_CONDITION
    after = _residue(rec["output"], chain, num)
    assert _guanidinium_rms(after) < 0.01, _guanidinium_rms(after)
    for name in ("N", "CA", "C", "O"):
        assert after.find_atom(name, "*").pos.dist(
            before.find_atom(name, "*").pos) < 1e-6, name


def test_a_planar_side_chain_is_declined_with_the_count_examined(tmp_path):
    _library_or_skip()
    model, chain, num = _arg_out_of_plane(tmp_path, 0.0)
    with pytest.raises(fix.AllDeclined) as e:
        fix.apply(str(model), [{"op": "plane", "chain": chain,
                                "seqid": num, "icode": "", "altloc": ""}],
                  str(tmp_path / "out"), geometry_only=True)
    rec = e.value.record
    assert not rec.get("operations_applied"), rec
    declined = rec.get("operations_declined") or []
    assert declined and declined[0].get("planes_examined", 0) >= 1, declined


def test_a_plane_row_is_routed_by_component_and_plane_type():
    base = {"kind": "plane", "chain": "A", "seqid": 5, "icode": "",
            "altloc": "", "atoms": None}
    side = fix.propose([{**base, "resname": "ARG", "plane_type": "sidechain",
                         "plane_rmsd": 0.16}])
    peptide = fix.propose([{**base, "resname": "GLU", "plane_type": "peptide",
                            "omega": -147.17}])
    ligand = fix.propose([{**base, "resname": "PNM", "atoms": ["C1", "C2",
                                                              "C3", "C4"]}])
    assert [o["op"] for o in side] == ["plane"]
    assert peptide == []
    assert [o["op"] for o in ligand] == ["idealise"]


def _row(resname, plane_type, **kw):
    return {"kind": "plane", "where": "A/5", "resname": resname,
            "plane_type": plane_type, "library_correction_applicable": True,
            **kw}


def test_the_branch_corrects_a_side_chain_and_leaves_the_peptide_plane():
    side = P._r23(_row("ARG", "sidechain", plane_rmsd=0.16), {}, None)
    assert side["action"] == P.RECOMMEND, side
    assert side["catalogue_id"] == "geometry.plane"
    assert side["kwargs"] == {"geometry_only": True}
    assert "not a condition" in side["because"]

    peptide = P._r23(_row("GLU", "peptide", omega=-147.17), {}, None)
    assert peptide["action"] == P.DEPOSITOR_DECISION, peptide
    assert "-147.17" in peptide["because"]

    # A LIGAND'S PLANE keeps the conformer route, which needs a map.
    ligand = P._r23(_row("PNM", None), {}, None)
    assert ligand["action"] == P.NO_VERDICT, ligand


def test_the_state_row_carries_the_component_and_the_plane_type():
    row = S._flag_row("A/5", {"resname": "ARG", "atoms": [],
                              "plane_type": "sidechain", "plane_rmsd": 0.16,
                              "source": "standard_geometry"}, "plane")
    assert row["resname"] == "ARG"
    assert row["plane_type"] == "sidechain" and row["plane_rmsd"] == 0.16


def test_the_reader_keeps_the_report_s_plane_type(tmp_path):
    from depverdict.diagnose import valreport
    root = ET.Element("wwPDB-validation-information")
    ET.SubElement(root, "Entry", {"pdbid": "TEST"})
    for resnum, resname, attrs in (
            ("5", "ARG", {"type": "sidechain", "planeRMSD": "0.16"}),
            ("6", "GLU", {"type": "peptide", "omega": "-147.17"})):
        m = ET.SubElement(root, "ModelledSubgroup",
                          {"chain": "A", "resnum": resnum, "resname": resname})
        ET.SubElement(m, "plane-outlier", attrs)
    path = tmp_path / "r.xml"
    ET.ElementTree(root).write(path)
    rows = valreport.ValidationReport(str(path)).geometry_outliers()["plane"]
    got = {(r["resname"], r["plane_type"], r["plane_rmsd"], r["omega"])
           for r in rows}
    assert got == {("ARG", "sidechain", 0.16, None),
                   ("GLU", "peptide", None, -147.17)}, got


def test_the_run_record_names_every_plane_corrected_without_density():
    """Read from the source: the summary carries both lists."""
    src = (pathlib.Path(P.__file__).parent / "driver.py").read_text()
    assert '"planarity_corrected_without_a_density_condition"' in src
    assert '"planarity_left_for_a_person"' in src



def test_the_archive_s_five_atom_arginine_plane_is_the_one_corrected(
        tmp_path):
    """CD twisted out of the guanidinium plane.

    The library restrains the guanidinium as two planes, one holding CD,
    and with the hydrogens removed that one has three atoms. The archive
    measures CD, NE, CZ, NH1 and NH2 as one plane, so a twist at CD is the
    archive's planarity outlier and the four-atom plane cannot see it.
    """
    _library_or_skip()
    model, chain, num = _arg_out_of_plane(tmp_path, 0.0)
    st = gemmi.read_structure(str(model))
    res = st[0][chain][0]
    five = ("CD", "NE", "CZ", "NH1", "NH2")
    pts = np.array([[res.find_atom(n, "*").pos.x, res.find_atom(n, "*").pos.y,
                     res.find_atom(n, "*").pos.z] for n in GUANIDINIUM])
    normal = np.linalg.svd(pts - pts.mean(axis=0))[2][-1] * 0.4
    cd = res.find_atom("CD", "*")
    cd.pos = gemmi.Position(cd.pos.x + normal[0], cd.pos.y + normal[1],
                            cd.pos.z + normal[2])
    st.make_mmcif_document().write_file(str(model))
    res = _residue(model, chain, num)
    assert _guanidinium_rms(res) < 0.01
    rms5 = measure.plane_rms([res.find_atom(n, "*").pos for n in five])
    assert rms5 > 0.05, rms5
    rec = fix.apply(str(model), [{"op": "plane", "chain": chain,
                                  "seqid": num, "icode": "", "altloc": ""}],
                    str(tmp_path / "out"), geometry_only=True)
    assert len(rec.get("operations_applied") or []) == 1, rec
    after = _residue(rec["output"], chain, num)
    assert measure.plane_rms([after.find_atom(n, "*").pos
                              for n in five]) < 0.01



def _arg_head_twisted(tmp_path, degrees):
    """One arginine whose guanidinium head is turned about the NE-CZ bond,
    so the head stays flat and CD leaves its plane with every bond and
    angle at its library value: the shape a projection onto the five-atom
    plane cannot correct without stretching CD-CG."""
    model, chain, num = _arg_out_of_plane(tmp_path, 0.0)
    st = gemmi.read_structure(str(model))
    res = st[0][chain][0]
    p = {n: np.array([res.find_atom(n, "*").pos.x, res.find_atom(n, "*").pos.y,
                      res.find_atom(n, "*").pos.z]) for n in ("NE", "CZ")}
    axis = (p["CZ"] - p["NE"]) / np.linalg.norm(p["CZ"] - p["NE"])
    th = np.radians(degrees)
    for n in ("NH1", "NH2"):
        a = res.find_atom(n, "*")
        v = np.array([a.pos.x, a.pos.y, a.pos.z]) - p["CZ"]
        v = (v * np.cos(th) + np.cross(axis, v) * np.sin(th)
             + axis * (axis @ v) * (1 - np.cos(th)))
        a.pos = gemmi.Position(*(p["CZ"] + v))
    (tmp_path / "tw").mkdir()
    out = tmp_path / "tw" / "twisted.cif"
    st.make_mmcif_document().write_file(str(out))
    return out, chain, num


def _five_atom_rms(res):
    """Over the archive's arginine plane, CD with the head."""
    return measure.plane_rms([res.find_atom(n, "*").pos
                              for n in ("CD", "NE", "CZ", "NH1", "NH2")])


def test_a_twisted_head_is_made_planar_with_its_bonds_kept(tmp_path):
    _library_or_skip()
    # 30 degrees gives a five-atom RMS of about 0.14 A, the size of the
    # deviation at which projection alone stretches CD-CG.
    model, chain, num = _arg_head_twisted(tmp_path, 30.0)
    before = _residue(model, chain, num)
    assert _five_atom_rms(before) > 0.12, _five_atom_rms(before)
    rec = fix.apply(str(model), [{"op": "plane", "chain": chain,
                                  "seqid": num, "icode": "", "altloc": ""}],
                    str(tmp_path / "out"), geometry_only=True)
    applied = rec.get("operations_applied") or []
    assert len(applied) == 1, rec.get("operations_declined")
    assert applied[0]["polish"] is not None, applied[0]
    after = _residue(rec["output"], chain, num)
    assert _five_atom_rms(after) < 0.01, _five_atom_rms(after)
    cg, cd = after.find_atom("CG", "*").pos, after.find_atom("CD", "*").pos
    assert abs(cg.dist(cd) - before.find_atom("CG", "*").pos.dist(
        before.find_atom("CD", "*").pos)) < 0.03
    for name in ("N", "CA", "C", "O"):
        assert after.find_atom(name, "*").pos.dist(
            before.find_atom(name, "*").pos) < 1e-6, name


def test_a_plane_correction_leaves_the_cached_component_intact(tmp_path):
    _library_or_skip()
    n0 = len(library.monomer_lib({"ARG"}).monomers["ARG"].atoms)
    model, chain, num = _arg_out_of_plane(tmp_path, 0.3)
    fix.apply(str(model), [{"op": "plane", "chain": chain, "seqid": num,
                            "icode": "", "altloc": ""}],
              str(tmp_path / "out"), geometry_only=True)
    assert len(library.monomer_lib({"ARG"}).monomers["ARG"].atoms) == n0
