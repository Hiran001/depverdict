# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A removed atom's anisotropic record goes with it, and its id is not reused.

`_atom_site_anisotrop` is keyed by `_atom_site.id`. A deletion that leaves
the record behind leaves a row naming no atom, and an atom appended later
with the freed id is read with the removed atom's tensor. The solvent phase
runs exactly that sequence: a prune, then a placement.

The fixture is the package's synthetic model, with one water at the end of
the last chain and a distinctly anisotropic record on every atom, so a
water placed with the freed id would carry a tensor it was never given.
No case data.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import gemmi                                                    # noqa: E402
import pytest                                                   # noqa: E402

import test_place_waters as T                                   # noqa: E402
import test_placed_water_identity as I                          # noqa: E402
from depverdict.ligand import edit as E                           # noqa: E402
from depverdict.refine import place_waters as pw                  # noqa: E402
from depverdict.refine import run as RR                           # noqa: E402

EIGHT_PI2 = 8 * 3.141592653589793 ** 2


def _aniso_model_with_a_water(tmp_path, *, every_atom=True):
    """The synthetic model, one water appended to the last chain, and an
    anisotropic record on every atom (or on the water alone)."""
    st = T.structure()
    last = st[0][len(st[0]) - 1]
    lr = last[len(last) - 1]
    w = gemmi.Residue()
    w.name, w.het_flag = "HOH", "H"
    w.seqid = gemmi.SeqId(lr.seqid.num + 100, " ")
    a = gemmi.Atom()
    a.name, a.element = "O", gemmi.Element("O")
    p = lr[0].pos
    a.pos = gemmi.Position(p.x + 6.0, p.y + 6.0, p.z + 6.0)
    a.occ, a.b_iso = 1.0, 30.0
    w.add_atom(a)
    last.add_residue(w)
    for ch in st[0]:
        for r in ch:
            for x in r:
                if every_atom or r.name == "HOH":
                    u = x.b_iso / EIGHT_PI2
                    x.aniso = gemmi.SMat33f(u * 1.3, u * 0.9, u * 0.8,
                                            0.01, 0.0, 0.0)
    st.setup_entities()
    st.assign_label_seq_id()
    (tmp_path / "in").mkdir(exist_ok=True)
    m = tmp_path / "in" / "aniso_with_water.cif"
    st.make_mmcif_document().write_file(str(m))
    return m, last.name, w.seqid.num


def _ids(path):
    b = gemmi.cif.read(str(path)).sole_block()
    atoms = {gemmi.cif.as_string(x).strip()
             for x in b.find_values("_atom_site.id")}
    an = [gemmi.cif.as_string(x).strip()
          for x in b.find_values("_atom_site_anisotrop.id")]
    return atoms, an


def _prune(tmp_path, m, chain, resnum):
    (tmp_path / "pr").mkdir(exist_ok=True)
    pruned = tmp_path / "pr" / "pruned.cif"
    rec = RR._prune_in_place(m, [{"verdict": "REMOVE", "chain": chain,
                                  "resnum": resnum}], False, pruned)
    return pruned, rec


def test_a_pruned_water_takes_its_anisotropic_record(tmp_path):
    m, chain, resnum = _aniso_model_with_a_water(tmp_path)
    atoms0, an0 = _ids(m)
    assert len(an0) == len(atoms0), "the fixture is anisotropic throughout"
    pruned, rec = _prune(tmp_path, m, chain, resnum)
    atoms, an = _ids(pruned)
    assert rec["atom_rows_removed"] == 1, rec
    assert len(atoms) == len(atoms0) - 1
    orphans = sorted(x for x in an if x not in atoms)
    assert not orphans, f"anisotropic rows naming no atom: {orphans}"
    assert len(an) == len(an0) - 1, (len(an), len(an0))
    assert rec["anisotropic_rows_removed"] == 1, rec


def test_a_water_placed_after_a_prune_carries_no_anisotropic_record(
        tmp_path):
    """The solvent phase's sequence: prune, then place in the same chain.
    The placed water is an isotropic start."""
    m, chain, resnum = _aniso_model_with_a_water(tmp_path)
    pruned, _ = _prune(tmp_path, m, chain, resnum)
    out = pw.place(str(pruned), str(pruned), str(tmp_path / "placed"),
                   assessment=I._plant(pruned, [chain]), gate=False,
                   prune_clashing=False)
    st = gemmi.read_structure(out["output"])
    waters = [r[0] for ch in st[0] for r in ch if r.name == "HOH"]
    assert waters, "nothing was placed, so nothing was tested"
    carrying = [(x.serial, round(x.aniso.u11, 4)) for x in waters
                if x.aniso.nonzero()]
    assert not carrying, f"placed water(s) carrying a tensor: {carrying}"
    atoms, an = _ids(out["output"])
    assert not [x for x in an if x not in atoms]


def test_removing_atoms_through_the_edit_operation_takes_their_records(
        tmp_path):
    """The same deletion reached through the ligand edit's `remove_atoms`
    operation, on the last residue of chain A."""
    m, _, _ = _aniso_model_with_a_water(tmp_path)
    doc = gemmi.cif.read(str(m))
    block = doc.sole_block()
    ed = E.AtomSiteEditor(block)
    st = gemmi.read_structure(str(m))
    res = st[0]["A"][len(st[0]["A"]) - 1]
    names = [a.name for a in res if a.name not in ("N", "CA", "C", "O")][:2]
    assert names, "the residue has no side-chain atom to remove"
    n = E.op_remove_atoms(ed, {"chain": "A", "seqid": res.seqid.num,
                               "code": res.name, "atoms": names}, [])
    assert n == len(names)
    atoms = {gemmi.cif.as_string(x).strip()
             for x in block.find_values("_atom_site.id")}
    an = [gemmi.cif.as_string(x).strip()
          for x in block.find_values("_atom_site_anisotrop.id")]
    orphans = sorted(x for x in an if x not in atoms)
    assert not orphans, f"anisotropic rows naming no atom: {orphans}"
    assert ed.anisotrop_rows_removed == len(names)


def test_the_next_id_is_past_every_anisotropic_record(tmp_path):
    """An id an anisotropic record names is never handed to a new atom,
    even where the record has no atom (an input that arrived that way)."""
    m, _, _ = _aniso_model_with_a_water(tmp_path)
    doc = gemmi.cif.read(str(m))
    block = doc.sole_block()
    top = max(int(gemmi.cif.as_string(x))
              for x in block.find_values("_atom_site.id"))
    an = block.find_mmcif_category("_atom_site_anisotrop.")
    row = [an[0][i] for i in range(len(an.tags))]
    row[[t.split(".", 1)[1] for t in an.tags].index("id")] = str(top + 1)
    an.append_row(row)
    ed = E.AtomSiteEditor(block)
    assert ed.next_atom_id() == top + 2, ed.next_atom_id()


def test_the_last_record_takes_its_category_with_it(tmp_path):
    """Where only the pruned water carried a record, the category has no
    rows left and is not written. That loss follows from the edit and is
    not refused; the record says it happened."""
    m, chain, resnum = _aniso_model_with_a_water(tmp_path, every_atom=False)
    _, an0 = _ids(m)
    assert len(an0) == 1, an0
    pruned, rec = _prune(tmp_path, m, chain, resnum)
    _, an = _ids(pruned)
    assert an == [], an
    assert rec["anisotropic_category_emptied"] is True, rec
    assert rec["categories_lost"] == [], rec


def test_a_prune_that_leaves_an_orphan_is_refused(tmp_path, monkeypatch):
    """The prune's own postcondition, forced: with a deletion that removes
    `_atom_site` rows alone and keeps their anisotropic records, the prune
    is refused before anything is written."""
    m, chain, resnum = _aniso_model_with_a_water(tmp_path)

    def rows_only(self, rows):
        for r in sorted(rows, reverse=True):
            self.table.remove_row(r)
            self._refresh()
        return len(rows)
    monkeypatch.setattr(E.AtomSiteEditor, "delete", rows_only)
    with pytest.raises(RR.WaterPruneError) as e:
        _prune(tmp_path, m, chain, resnum)
    assert "name an atom the prune removed" in str(e.value)
    assert not (tmp_path / "pr" / "pruned.cif").exists()


def test_a_placement_that_would_take_a_recorded_id_is_refused(
        tmp_path, monkeypatch):
    """The placement's own postcondition, forced: with the id taken from
    `_atom_site` alone, the water would receive an orphaned record's id
    and its tensor, and the write is refused."""
    m, chain, resnum = _aniso_model_with_a_water(tmp_path)
    doc = gemmi.cif.read(str(m))
    block = doc.sole_block()
    ed = E.AtomSiteEditor(block)
    rows = ed.select(chain, resnum)
    # The water's atom row alone is removed, as a deletion that keeps the
    # record leaves it: the record now names the largest id, which no
    # atom carries.
    ed.table.remove_row(rows[0])
    stale = tmp_path / "in" / "orphan.cif"
    doc.write_file(str(stale))

    def atom_site_only(self):
        return max(int(self.value(r, "id"))
                   for r in range(self.n_rows())) + 1
    monkeypatch.setattr(E.AtomSiteEditor, "next_atom_id", atom_site_only)
    with pytest.raises(pw.PlacementError) as e:
        pw.place(str(stale), str(stale), str(tmp_path / "placed"),
                 assessment=I._plant(stale, [chain]), gate=False,
                 prune_clashing=False)
    assert "would carry an anisotropic record" in str(e.value)
    assert not list((tmp_path / "placed").rglob("*.cif"))
