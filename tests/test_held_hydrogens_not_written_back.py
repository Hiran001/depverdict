# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A held hydrogen the refinement program dropped is not counted among the
restraints the program had to impose.

A hold is checked against the program's own count of harmonic restraints.
A hydrogen its dictionary does not define is dropped by the program, so it
is neither restrained nor refined, and the count falls short by exactly
those atoms; read as "refined freely", the whole refinement was refused.
`refmac.held_hydrogens_not_written_back` names them, `run` counts them out,
and the hydrogen restore puts each back riding its parent (a held parent
does not move). The REFMAC arm plants a held hydrogen whose name no
dictionary defines and reports NOT RUN where refmac5 is absent.
"""
from __future__ import annotations

import gemmi

from depverdict.refine import refmac


def _model(path, h_names):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for num in (1, 2):
        r = gemmi.Residue()
        r.name, r.seqid = "GLY", gemmi.SeqId(num, " ")
        for name, el, x in (("CA", "C", 0.0),) + tuple(
                (h, "H", 1.0 + 0.1 * k) for k, h in enumerate(h_names)):
            a = gemmi.Atom()
            a.name, a.element = name, gemmi.Element(el)
            a.pos, a.occ = gemmi.Position(x + 5 * num, 5, 5), 1.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.make_mmcif_document().write_file(str(path))
    return path


def test_only_held_hydrogens_absent_from_the_output_are_named(tmp_path):
    inp = _model(tmp_path / "in.cif", ("HA2", "HA3", "HXX"))
    out = _model(tmp_path / "out.cif", ("HA2", "HA3"))
    got = refmac.held_hydrogens_not_written_back(str(inp), str(out),
                                                 [("A", 1)], [])
    assert got == [("A", 1, "", "HXX", "")], got
    # Residue 2 is not held, so its dropped hydrogen is not a hold matter.
    zero = [("A", 2, "", "HXX", "")]
    got = refmac.held_hydrogens_not_written_back(str(inp), str(out),
                                                 [], zero)
    assert got == [("A", 2, "", "HXX", "")], got
    assert refmac.held_hydrogens_not_written_back(
        str(inp), str(inp), [("A", 1)], []) == []


def test_a_hold_with_a_dropped_hydrogen_refines_and_puts_it_back(tmp_path):
    """The synthetic model with riding hydrogens, one more hydrogen (HXX,
    a name no dictionary defines) on residue A/5, and that residue held.
    The program drops HXX; the hold is still imposed on every atom it
    kept, the refinement is used, and HXX comes back riding its parent."""
    import shutil
    import subprocess
    import sys
    import pathlib
    import pytest
    from depverdict import ccp4
    from depverdict.geometry import library
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    try:
        root = library.chosen()["path"]
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    here = pathlib.Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "make_synthetic.py"),
                    str(tmp_path / "syn")], check=True, capture_output=True)
    st = gemmi.read_structure(str(tmp_path / "syn" / "synthetic.cif"))
    st.setup_entities()
    monlib = gemmi.read_monomer_lib(str(root),
                                    st[0].get_all_residue_names())
    gemmi.prepare_topology(st, monlib,
                           h_change=gemmi.HydrogenChange.ReAddButWater,
                           reorder=True)
    for c in st[0]:
        for r in c:
            for a in r:
                a.occ = 1.0
    r = next(r for r in st[0]["A"] if r.seqid.num == 5)
    ca = r["CA"][0]
    h = gemmi.Atom()
    h.name, h.element, h.occ, h.b_iso = "HXX", gemmi.Element("H"), 1.0, 20.0
    h.pos = gemmi.Position(ca.pos.x + 1.0, ca.pos.y, ca.pos.z)
    r.add_atom(h)
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "held_h.cif"
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    doc.write_file(str(model))
    got = refmac.run(str(model), str(tmp_path / "syn" / "synthetic.mtz"),
                     str(tmp_path / "out"), ncyc=1, hold=[("A", 5)])
    assert got["held_hydrogens_not_written_back"]["atoms"] == ["A/5 HXX"]
    back = [x for x in got["hydrogens"]["restored"] if x["atom"].endswith(
        "HXX")]
    assert back and back[0]["parent"] == "CA", got["hydrogens"]
    out = gemmi.read_structure(got["xyzout"])
    assert any(a.name == "HXX" for a in next(
        r for r in out[0]["A"] if r.seqid.num == 5))


def test_a_dropped_held_hydrogen_is_not_counted_against_the_fraction(
        tmp_path):
    """A model whose only hydrogens are on the held residue: the program
    drops HXX, one of a handful of hydrogens, which is past the fraction
    of lost hydrogens a refinement may leave. The held hydrogen is
    accounted for by the hold and put back at its held parent, so the
    refinement is used rather than refused for the hydrogen set."""
    import shutil
    import subprocess
    import sys
    import pathlib
    import pytest
    from depverdict import ccp4
    from depverdict.geometry import library
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    try:
        root = library.chosen()["path"]
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    here = pathlib.Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "make_synthetic.py"),
                    str(tmp_path / "syn")], check=True, capture_output=True)
    st = gemmi.read_structure(str(tmp_path / "syn" / "synthetic.cif"))
    st.setup_entities()
    monlib = gemmi.read_monomer_lib(str(root),
                                    st[0].get_all_residue_names())
    gemmi.prepare_topology(st, monlib,
                           h_change=gemmi.HydrogenChange.ReAddButWater,
                           reorder=True)
    for c in st[0]:
        for r in c:
            if not (c.name == "A" and r.seqid.num == 5):
                for i in reversed(range(len(r))):
                    if r[i].is_hydrogen():
                        del r[i]
            for a in r:
                a.occ = 1.0
    r = next(r for r in st[0]["A"] if r.seqid.num == 5)
    n_h = sum(a.is_hydrogen() for a in r)
    ca = r["CA"][0]
    h = gemmi.Atom()
    h.name, h.element, h.occ, h.b_iso = "HXX", gemmi.Element("H"), 1.0, 20.0
    h.pos = gemmi.Position(ca.pos.x + 1.0, ca.pos.y, ca.pos.z)
    r.add_atom(h)
    # The precondition: one lost hydrogen is past the fraction here, so
    # without the hold's accounting this arm could not pass.
    assert 1 > refmac.HYDROGENS_NOT_WRITTEN_BACK_MAX_FRACTION * (n_h + 1)
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "held_h.cif"
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    doc.write_file(str(model))
    got = refmac.run(str(model), str(tmp_path / "syn" / "synthetic.mtz"),
                     str(tmp_path / "out"), ncyc=1, hold=[("A", 5)])
    assert got["held_hydrogens_not_written_back"]["atoms"] == ["A/5 HXX"]
    out = gemmi.read_structure(got["xyzout"])
    assert any(a.name == "HXX" for a in next(
        r for r in out[0]["A"] if r.seqid.num == 5))
