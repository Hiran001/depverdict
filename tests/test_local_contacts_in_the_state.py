# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The state carries the contacts MolProbity finds in the model in hand.

One row per residue side, in the report's clash-row shape, the worst
overlap kept where a residue is in several contacts. MolProbity is
replaced by its parsed output, so this runs anywhere.

On nothing: an unreadable contact list is NOT MEASURED and lists nothing.
"""
from __future__ import annotations

from depverdict.orchestrate import state as S


def _pairs(*overlaps):
    pairs = []
    for i, mag in enumerate(overlaps):
        pairs.append({"atoms_at": [("A", 52, "CD1"), ("B", 77 + i, "CD2")],
                      "residues": ["A/ILE52", f"B/LEU{77 + i}"],
                      "overlap": mag, "intra_residue": False})
    return {"state": S.MEASURED, "pairs": pairs, "n_pairs": len(pairs),
            "rows_unparsed": 0}


def test_each_residue_side_is_a_row_with_its_worst_overlap(monkeypatch):
    monkeypatch.setattr(S._molprobity, "clash_pairs",
                        lambda *a, **k: _pairs(0.45, 0.82))
    node = S.local_clash_pairs("model.cif")
    assert node["status"] == S.MEASURED and node["value"] == 3, node
    assert node["n_pairs"] == 2
    row = {r["where"]: r for r in node["outliers"]}["A/52"]
    assert row["clashmag"] == 0.82 and row["n_contacts_at_this_residue"] == 2
    assert row["resname"] == "ILE" and row["partner_resname"] == "LEU"


def test_an_unreadable_contact_list_is_not_measured(monkeypatch):
    monkeypatch.setattr(S._molprobity, "clash_pairs",
                        lambda *a, **k: {"state": "NOT MEASURED",
                                         "why": "no Bad Clashes section"})
    node = S.local_clash_pairs("model.cif")
    assert node["status"] != S.MEASURED
    assert "outliers" not in node or not node["outliers"]
