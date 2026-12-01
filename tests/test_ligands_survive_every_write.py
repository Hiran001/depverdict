# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every coordinate write outside the ligand's routes keeps the ligands.

A stub operation that deletes one ligand atom is rolled back before the
model is measured; one that leaves the ligand alone is judged as usual.
The model is the driver tests' synthetic one with a small ligand added.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi

from depverdict.orchestrate import driver

HERE = pathlib.Path(__file__).resolve().parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _with_ligand(tmp_path, H):
    st = gemmi.read_structure(str(H.SYNTH))
    ch = gemmi.Chain("L")
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = "GOL", gemmi.SeqId("1"), "H"
    for i, (n, el) in enumerate((("C1", "C"), ("C2", "C"), ("C3", "C"),
                                 ("O1", "O"), ("O2", "O"), ("O3", "O"))):
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(el)
        a.pos = gemmi.Position(30.0 + 1.4 * i, 30.0, 30.0)
        a.occ, a.b_iso = 1.0, 30.0
        r.add_atom(a)
    ch.add_residue(r)
    st[0].add_chain(ch)
    st.setup_entities()
    (tmp_path / "in").mkdir()
    p = tmp_path / "in" / "with_ligand.cif"
    st.make_mmcif_document().write_file(str(p))
    return p


def _run(tmp_path, monkeypatch, drop_ligand_atom):
    H = _harness()
    model = _with_ligand(tmp_path, H)

    def op(*, model, out_dir, **kw):
        st = gemmi.read_structure(str(model))
        for ch in st[0]:
            for r in ch:
                if r.name == "GOL" and drop_ligand_atom:
                    del r[0]
                elif r.name != "GOL":
                    r[0].pos = gemmi.Position(r[0].pos.x + 0.3, r[0].pos.y,
                                              r[0].pos.z)
                    break
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "moved.cif"
        st.make_mmcif_document().write_file(str(dest))
        return {"output": str(dest), "atoms_moved": 1}
    H.patch(monkeypatch, resolved=H.stub_resolved(op),
            states=[H.brief(model), H.brief(model)])
    seq = [H.decision(route="rotamer_by_density")]
    out = driver.run(str(model), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030)
    import json
    rows = [json.loads(l) for l in
            (tmp_path / "run" / "decision_log.jsonl").read_text().splitlines()]
    return rows[0]


def test_a_write_that_loses_a_ligand_atom_is_rolled_back(tmp_path,
                                                         monkeypatch):
    row = _run(tmp_path, monkeypatch, drop_ligand_atom=True)
    assert row["outcome"] == "ROLLED_BACK", row["why"]
    assert row["ligands_preserved"]["preserved"] is False
    assert "did not preserve the ligands" in row["why"]


def test_a_write_that_leaves_the_ligand_alone_is_judged(tmp_path,
                                                        monkeypatch):
    row = _run(tmp_path, monkeypatch, drop_ligand_atom=False)
    assert row["ligands_preserved"]["preserved"] is True
    assert "did not preserve the ligands" not in row["why"]
