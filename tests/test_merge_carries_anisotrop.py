# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The value-level merge carries anisotropic records instead of refusing.

A TLS or anisotropic model refined by the loop is merged back onto the
file it was refined from, so that the deposition annotation (the
experiment method among it) survives. The two files number their atoms
independently; the anisotropic records are joined to their atoms by
identity.

On nothing: two files with no anisotropic record merge as before; a
refined file with none removes the annotated file's, and says so.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict.refine import carry

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


def _write(st, path, *, aniso, id_offset=0, exptl=False, shift=0.0):
    st = st.clone()
    for m in st:
        for ch in m:
            for r in ch:
                for a in r:
                    a.pos = gemmi.Position(a.pos.x + shift, a.pos.y, a.pos.z)
                    a.aniso = (gemmi.SMat33f(*aniso) if aniso
                               else gemmi.SMat33f(0, 0, 0, 0, 0, 0))
    doc = st.make_mmcif_document()
    b = doc.sole_block()
    if id_offset:
        for col in ("_atom_site.id", "_atom_site_anisotrop.id"):
            c = b.find_values(col)
            for i in range(len(c)):
                c[i] = str(int(c[i]) + id_offset)
    if exptl:
        b.set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
        b.set_pair("_exptl.entry_id", st.name or "XXXX")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(path))
    return path


def _st():
    if not SYNTH.is_file():
        pytest.skip("the synthetic fixture has not been generated")
    return gemmi.read_structure(str(SYNTH))


def test_anisotropic_records_are_carried_under_the_annotated_ids(tmp_path):
    st = _st()
    ann = _write(st, tmp_path / "a" / "ann.cif",
                 aniso=(0.30, 0.20, 0.10, 0.0, 0.0, 0.0), exptl=True)
    ref = _write(st, tmp_path / "r" / "ref.cif",
                 aniso=(0.40, 0.25, 0.15, 0.01, 0.0, 0.0),
                 id_offset=5000, shift=0.1)
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    assert rec["anisotropic_records"]["rows"] > 0
    w = gemmi.cif.read(rec["output"]).sole_block()
    assert w.find_value("_exptl.method")
    ids = set(w.find_values("_atom_site.id"))
    an_ids = list(w.find_values("_atom_site_anisotrop.id"))
    assert an_ids and set(an_ids) <= ids
    u11 = {float(x) for x in w.find_values("_atom_site_anisotrop.U[1][1]")}
    assert u11 == {0.4}, u11


def test_a_refinement_with_no_anisotropic_record_removes_them(tmp_path):
    st = _st()
    ann = _write(st, tmp_path / "a" / "ann.cif",
                 aniso=(0.30, 0.20, 0.10, 0.0, 0.0, 0.0), exptl=True)
    ref = _write(st, tmp_path / "r" / "ref.cif", aniso=None, shift=0.1)
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    assert rec["anisotropic_records"]["removed"] is True
    w = gemmi.cif.read(rec["output"]).sole_block()
    assert len(w.find_mmcif_category("_atom_site_anisotrop.")) == 0
    assert w.find_value("_exptl.method")


def test_isotropic_files_merge_as_before(tmp_path):
    st = _st()
    ann = _write(st, tmp_path / "a" / "ann.cif", aniso=None, exptl=True)
    ref = _write(st, tmp_path / "r" / "ref.cif", aniso=None, shift=0.1)
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    assert rec["anisotropic_records"]["rows"] == 0
    assert rec["anisotropic_records"]["removed"] is False


def test_a_carried_record_agrees_with_its_atom(tmp_path):
    """The record's type symbol and identifiers are its atom's, whatever
    the refinement program wrote."""
    st = _st()
    ann = _write(st, tmp_path / "a" / "ann.cif",
                 aniso=(0.30, 0.20, 0.10, 0.0, 0.0, 0.0), exptl=True)
    ref = _write(st, tmp_path / "r" / "ref.cif",
                 aniso=(0.40, 0.25, 0.15, 0.01, 0.0, 0.0), id_offset=5000)
    doc = gemmi.cif.read(str(ref))
    col = doc.sole_block().find_values("_atom_site_anisotrop.type_symbol")
    for i in range(len(col)):
        col[i] = "Xx"
    doc.write_file(str(ref))
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    w = gemmi.cif.read(rec["output"]).sole_block()
    sym = dict(zip(w.find_values("_atom_site.id"),
                   w.find_values("_atom_site.type_symbol")))
    an = list(zip(w.find_values("_atom_site_anisotrop.id"),
                  w.find_values("_atom_site_anisotrop.type_symbol")))
    assert an and all(s == sym[i] for i, s in an), an[:3]


def _with_tls(path, t11):
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    b.set_pair("_pdbx_refine_tls.id", "1")
    b.set_pair("_pdbx_refine_tls.T[1][1]", str(t11))
    b.set_pair("_pdbx_refine_tls_group.id", "1")
    b.set_pair("_pdbx_refine_tls_group.refine_tls_id", "1")
    doc.write_file(str(path))
    return path


def test_the_refined_tls_tensors_replace_the_annotated_ones(tmp_path):
    st = _st()
    ann = _with_tls(_write(st, tmp_path / "a" / "ann.cif",
                           aniso=(0.30, 0.20, 0.10, 0.0, 0.0, 0.0),
                           exptl=True), 0.3413)
    ref = _with_tls(_write(st, tmp_path / "r" / "ref.cif",
                           aniso=(0.40, 0.25, 0.15, 0.01, 0.0, 0.0),
                           id_offset=5000), 0.3941)
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    w = gemmi.cif.read(rec["output"]).sole_block()
    assert w.find_value("_pdbx_refine_tls.T[1][1]") == "0.3941"


def test_annotated_tls_stands_where_the_refinement_wrote_none(tmp_path):
    st = _st()
    ann = _with_tls(_write(st, tmp_path / "a" / "ann.cif", aniso=None,
                           exptl=True), 0.3413)
    ref = _write(st, tmp_path / "r" / "ref.cif", aniso=None, shift=0.1)
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    w = gemmi.cif.read(rec["output"]).sole_block()
    assert w.find_value("_pdbx_refine_tls.T[1][1]") == "0.3413"
