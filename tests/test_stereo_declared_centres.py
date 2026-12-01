# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The hand question is asked only where the chirality instrument finds a
declared centre inverted.

`stereo.assess` takes its per-centre verdicts from
`ligand.graph.chirality_rows`, the instrument `ligand.chirality` reports
from. So a model is not asked to be rebuilt where that instrument
establishes no configuration:

  * exchanging the names of two non-bridging phosphate oxygens, which
    leaves the physical model unchanged, is not a hand difference;
  * a centre the dictionary declares no configuration for is not
    compared, whichever hand it is modelled in;
  * a centre modelled flat, inside the archive's 0.7 A^3 planarity bar,
    is reported as planar and not as an inverted hand.

A whole-molecule mirror image still differs at every declared centre and
still raises the question, so these controls cannot pass by a
comparison that never raises it.

Every model is built from the CCD's own ideal coordinates. Without a CCD
these do not run, which is not a pass.
"""
from __future__ import annotations

import gemmi
import numpy as np
import pytest

pytest.importorskip("rdkit")


def _ccd_or_skip(code):
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    if code not in c:
        pytest.skip(f"NOT RUN, not a pass: the CCD here has no {code}")
    return c


def _ideal(code):
    c = _ccd_or_skip(code)
    b = gemmi.cif.read_string(c.block_text(code)).sole_block()
    t = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                    "pdbx_model_Cartn_x_ideal",
                                    "pdbx_model_Cartn_y_ideal",
                                    "pdbx_model_Cartn_z_ideal"])
    return [(gemmi.cif.as_string(r[0]), r[1].capitalize(),
             np.array([float(r[k]) for k in (2, 3, 4)]))
            for r in t if r[1].upper() != "H"]


def _model(tmp_path, code, atoms, name):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    r.name, r.seqid, r.het_flag = code, gemmi.SeqId("701"), "H"
    for n, el, x in atoms:
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(el)
        a.pos = gemmi.Position(*x)
        a.occ, a.b_iso = 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    p = tmp_path / name
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def _read(path, code):
    from depverdict.ligand import stereo
    from depverdict.orchestrate import questions as Q
    return (stereo.assess(path, "A", 701, code),
            Q.stereochemistry_questions(path))


def test_exchanged_phosphate_oxygen_names_are_not_a_hand(tmp_path):
    atp = _ideal("ATP")
    swap = {"O1A": "O2A", "O2A": "O1A"}
    assert {"O1A", "O2A", "PA"} <= {n for n, _, _ in atp}
    h, q = _read(_model(tmp_path, "ATP",
                        [(swap.get(n, n), el, x) for n, el, x in atp],
                        "atp_swapped.cif"), "ATP")
    assert h["assessed"] is True
    assert h["differ_at"] == [] and q == [], (h["differ_at"], q)
    # The dictionary declares PA, and its two non-bridging oxygens are
    # interchangeable in its own connectivity, so no hand is read there.
    assert h["centres"]["PA"]["verdict"] == "NOT_A_STEREOCENTRE"
    assert "PA" in h["not_judged"]
    assert h["agrees"] is True


def test_an_undeclared_centre_is_not_compared(tmp_path):
    """02U's dictionary declares no R or S. Its mirror image is the same
    compound as far as the dictionary says."""
    c = _ccd_or_skip("02U")
    assert not [a for a in c.get("02U").atoms if a.stereo in ("R", "S")]
    mirrored = [(n, el, x * np.array([-1.0, 1.0, 1.0]))
                for n, el, x in _ideal("02U")]
    h, q = _read(_model(tmp_path, "02U", mirrored, "u02_mirror.cif"), "02U")
    assert h["assessed"] is True
    assert h["differ_at"] == [] and q == [], (h["differ_at"], q)
    assert h["n_centres"] == 0
    assert h["labelled_but_not_declared"], h


def test_a_flat_centre_is_planar_not_inverted(tmp_path):
    """Penicillin G's C6 pushed 0.05 A through the plane of its three
    heavy neighbours: planar, not the other hand."""
    c = _ccd_or_skip("PNM")
    atoms = _ideal("PNM")
    xyz = {n: x for n, _, x in atoms}
    nbrs = sorted({b.b if b.a == "C6" else b.a for b in c.get("PNM").bonds
                   if "C6" in (b.a, b.b)} & set(xyz))
    assert len(nbrs) == 3, nbrs
    p0, p1, p2 = (xyz[n] for n in nbrs)
    normal = np.cross(p1 - p0, p2 - p0)
    normal /= np.linalg.norm(normal)
    off = float(np.dot(xyz["C6"] - p0, normal))
    flat = xyz["C6"] - (off + 0.05 * np.sign(off)) * normal
    h, q = _read(_model(tmp_path, "PNM",
                        [(n, el, flat if n == "C6" else x)
                         for n, el, x in atoms], "pnm_flat.cif"), "PNM")
    assert h["differ_at"] == [] and q == [], (h["differ_at"], q)
    assert h["planar_in_model"] == ["C6"]
    assert h["agrees"] is False and "planar" in h["planar_reading"]


def test_a_mirror_image_still_differs_and_is_asked(tmp_path):
    """Every declared centre inverts, the verdicts are the chirality
    check's own, and the question is still raised."""
    from depverdict import run
    from depverdict.checks import ligand as L
    c = _ccd_or_skip("NDV")
    declared = {a.name for a in c.get("NDV").atoms if a.stereo in ("R", "S")}
    mirrored = [(n, el, x * np.array([-1.0, 1.0, 1.0]))
                for n, el, x in _ideal("NDV")]
    path = _model(tmp_path, "NDV", mirrored, "ndv_mirror.cif")
    h, q = _read(path, "NDV")
    assert set(h["differ_at"]) == declared and h["n_centres"] == len(declared)
    assert len(q) == 1
    inverted = [f for f in L.chirality(run.build_context(path))
                if f.severity == "WARNING" and "opposite hand" in f.summary]
    assert inverted and f"{len(declared)} stereocentre" in inverted[0].summary


def test_a_named_identity_is_judged_on_its_own_declared_centres(tmp_path):
    from depverdict.ligand import stereo
    mirrored = [(n, el, x * np.array([-1.0, 1.0, 1.0]))
                for n, el, x in _ideal("NDV")]
    path = _model(tmp_path, "NDV", mirrored, "ndv_named.cif")
    h = stereo.assess(path, "A", 701, "NDV", supplied="NDV")
    assert h["identity_supplied_by_the_user"] is True
    assert h["differ_at"] and set(h["differ_at"]) <= set(h["centres"])
    assert "stereoisomers_in_the_dictionary" not in h
