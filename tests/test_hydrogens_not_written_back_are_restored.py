# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A hydrogen the refinement program did not write back is put back.

REFMAC writes back the model's own hydrogens under `make hydrogen YES hout
YES`, except a few: an N-terminal `H1` is one. The written model then holds
fewer atoms than its input, and the merge of the refined coordinates onto
the annotated input refuses the different atom set, so the refinement is
not kept. `refmac.restore_hydrogens_not_written_back` puts each such
hydrogen back directly after its parent's row, moved by its parent's shift
so the bond keeps its length, or at its input position where it is at
occupancy zero, which is held fixed. A hydrogen with no parent is not
placed by guess.

The function arms need nothing installed. The refinement arm runs one cycle
of REFMAC on the synthetic model with riding hydrogens; it needs CCP4.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi
import pytest

from depverdict.refine import carry, refmac

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_h_fixture", HERE / "test_hydrogens_carried_through_refinement.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


def _tiny(tmp_path, h_occ=1.0):
    """One glycine with an N-terminal H1, written as mmCIF."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "GLY", gemmi.SeqId(1, " ")
    r.entity_type = gemmi.EntityType.Polymer
    for name, el, xyz, occ in (("N", "N", (10.0, 10.0, 10.0), 1.0),
                               ("H1", "H", (9.1, 10.2, 10.0), h_occ),
                               ("CA", "C", (11.45, 10.0, 10.0), 1.0),
                               ("C", "C", (12.0, 11.4, 10.0), 1.0),
                               ("O", "O", (13.2, 11.6, 10.0), 1.0)):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(el)
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz), occ, 20.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    (tmp_path / "in").mkdir(exist_ok=True)
    model = tmp_path / "in" / "gly.cif"
    st.make_mmcif_document().write_file(str(model))
    # The "refined" model: N moved by 0.2 A along x, H1 not written.
    st2 = gemmi.read_structure(str(model))
    res = st2[0]["A"][0]
    res["N"][0].pos = gemmi.Position(10.2, 10.0, 10.0)
    res.remove_atom("H1", "\0")
    (tmp_path / "ref").mkdir(exist_ok=True)
    refined = tmp_path / "ref" / "refined.mmcif"
    st2.make_mmcif_document().write_file(str(refined))
    return model, refined


def _h1(path):
    st = gemmi.read_structure(str(path))
    (res,) = [r for r in st[0]["A"]]
    h, n = res["H1"][0].pos, res["N"][0].pos
    return gemmi.Position(h.x, h.y, h.z), gemmi.Position(n.x, n.y, n.z)


def test_a_missing_hydrogen_rides_its_parent_and_the_carry_accepts(
        tmp_path):
    model, refined = _tiny(tmp_path)
    with pytest.raises(carry.CarryRefused):
        carry.carry(str(refined), str(model), str(tmp_path / "c0"))
    lost = sorted(refmac.hydrogen_atoms(model)
                  - refmac.hydrogen_atoms(refined))
    done = refmac.restore_hydrogens_not_written_back(model, refined, lost)
    assert [d["atom"] for d in done] == ["A/1 GLY H1"], done
    h, n = _h1(refined)
    h0, n0 = _h1(model)
    assert abs(h.dist(n) - h0.dist(n0)) < 2e-3
    assert abs(h.x - (h0.x + 0.2)) < 2e-3
    # One residue, with H1 directly after N.
    st = gemmi.read_structure(str(refined))
    assert len(st[0]["A"]) == 1
    assert [a.name for a in st[0]["A"][0]][:2] == ["N", "H1"]
    carry.carry(str(refined), str(model), str(tmp_path / "c1"))


def test_a_zero_occupancy_hydrogen_is_put_back_where_it_was(tmp_path):
    model, refined = _tiny(tmp_path, h_occ=0.0)
    lost = sorted(refmac.hydrogen_atoms(model)
                  - refmac.hydrogen_atoms(refined))
    refmac.restore_hydrogens_not_written_back(model, refined, lost)
    h, _ = _h1(refined)
    h0, _ = _h1(model)
    assert h.dist(h0) < 2e-3


def test_a_hydrogen_with_no_parent_is_not_placed(tmp_path):
    model, refined = _tiny(tmp_path)
    st = gemmi.read_structure(str(model))
    st[0]["A"][0]["H1"][0].pos = gemmi.Position(5.0, 5.0, 5.0)
    st.make_mmcif_document().write_file(str(model))
    lost = [("A", 1, "", "GLY", "H1", "")]
    with pytest.raises(refmac.RefmacFailed):
        refmac.restore_hydrogens_not_written_back(model, refined, lost)


def test_a_refinement_returns_every_hydrogen_of_its_input(tmp_path):
    model = H._with_hydrogens(tmp_path)
    h_in = refmac.hydrogen_atoms(model)
    r = refmac.run(str(model), str(H.MTZ), str(tmp_path / "out"), ncyc=1)
    assert refmac.hydrogen_atoms(r["xyzout"]) == h_in
    for d in (r.get("hydrogens") or {}).get("restored") or []:
        assert d["how"].startswith("moved with its parent") or \
            "occupancy zero" in d["how"], d
