# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A conversion failure is reported only when the model needed converting.

An mmCIF model needs no conversion, so its report must carry no
conversion banner. A PDB-format model whose conversion cannot run must
still say so, because the checks that then cannot run would otherwise read
as properties of the package.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gemmi                                                    # noqa: E402

from depverdict import convert, run                               # noqa: E402

BANNER = "conversion to mmCIF DID NOT"


def _structure() -> gemmi.Structure:
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    c = gemmi.Chain("A")
    for i, (name, x) in enumerate((("ALA", 10.0), ("GLY", 13.8)), start=1):
        r = gemmi.Residue()
        r.name, r.seqid = name, gemmi.SeqId(i, " ")
        for an, el, dx in (("N", "N", 0.0), ("CA", "C", 1.46), ("C", "C", 2.5),
                           ("O", "O", 3.1)):
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(x + dx, 10.0, 10.0)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        c.add_residue(r)
    m.add_chain(c)
    st.add_model(m)
    st.setup_entities()
    return st


def test_an_mmcif_model_carries_no_conversion_banner(tmp_path):
    p = tmp_path / "m.cif"
    _structure().make_mmcif_document().write_file(str(p))
    ctx = run.build_context(str(p))
    notes = list(getattr(ctx, "input_notes", []))
    assert not any(BANNER in n for n in notes), notes


def test_a_pdb_model_whose_conversion_cannot_run_says_so(tmp_path,
                                                         monkeypatch):
    p = tmp_path / "m.pdb"
    p.write_text(_structure().make_pdb_string())
    monkeypatch.setattr(convert, "available",
                        lambda: {"usable": False,
                                 "why": "no converter on this machine"})
    ctx = run.build_context(str(p))
    notes = list(getattr(ctx, "input_notes", []))
    assert any(BANNER in n and "no converter on this machine" in n
               for n in notes), notes


def test_a_converter_that_raises_on_an_mmcif_model_is_not_a_pdb_failure(
        tmp_path, monkeypatch):
    p = tmp_path / "m.cif"
    _structure().make_mmcif_document().write_file(str(p))

    def boom(*a, **k):
        raise RuntimeError("converter broke")
    monkeypatch.setattr(convert, "to_mmcif", boom)
    ctx = run.build_context(str(p))
    notes = list(getattr(ctx, "input_notes", []))
    assert not any(BANNER in n for n in notes), notes



def test_no_copy_of_the_coordinates_outlives_a_check_run(tmp_path,
                                                         monkeypatch):
    """A PDB-format model is converted into a scratch directory that is
    removed once the checks have read it, and the rotamer evaluator's
    single-block copy into one removed when the program returns. The
    converter and the evaluator are replaced, so the arm needs neither."""
    import tempfile
    import pytest
    from depverdict.geometry import rotamer
    scratch = tmp_path / "tmpdir"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    p = tmp_path / "m.pdb"
    p.write_text(_structure().make_pdb_string())

    def converted(model, out_dir=None, **k):
        out = pathlib.Path(out_dir or tempfile.mkdtemp(prefix="depverdict_cif_"))
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "m.cif"
        _structure().make_mmcif_document().write_file(str(dest))
        return {"converted": True, "path": str(dest), "note": "converted"}
    monkeypatch.setattr(convert, "to_mmcif", converted)
    run.run(str(p))
    left = [q for q in scratch.rglob("*")
            if q.suffix in (".cif", ".pdb", ".mmcif")]
    assert left == [], left
    two = tmp_path / "two_blocks.cif"
    doc = _structure().make_mmcif_document()
    doc.add_new_block("extra").set_pair("_extra.note",
                                        gemmi.cif.quote("a second block"))
    doc.write_file(str(two))
    seen = {}

    def stopped(argv, **k):
        seen["copy"] = pathlib.Path(argv[1])
        seen["existed"] = seen["copy"].is_file()
        raise RuntimeError("stopped once the copy was handed over")
    monkeypatch.setattr(rotamer.ccp4, "run", stopped)
    with pytest.raises(RuntimeError):
        rotamer.evaluate(str(two))
    assert seen["existed"] and seen["copy"] != two, seen
    assert not seen["copy"].exists(), seen
    assert not list(scratch.glob("mp_single_*")), list(scratch.iterdir())
