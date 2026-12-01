# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Ligand identification reaches a user, and says what it did not compare.

`--identify` and the `identify_components` tool call the resolver; the
ligand report prints what each component resolves to; a resolver with no
dictionary says so; candidates the monomer library cannot describe are
named beside the decision. The warhead reader reads the bond-order tags
the monomer library writes.

On nothing: a model with no component to identify proposes nothing.
"""
from __future__ import annotations

import ast
import pathlib

import gemmi
import pytest

from depverdict.ligand import identify as I
from depverdict.ligand import report as R

ROOT = pathlib.Path(I.__file__).resolve().parent.parent


def test_both_transports_offer_identification():
    cli = (ROOT / "cli.py").read_text()
    assert '"--identify"' in cli and "_ident.advise(" in cli
    tree = ast.parse((ROOT / "server.py").read_text())
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "identify_components" in names


def test_with_no_dictionary_the_resolver_says_none_was_read(monkeypatch):
    monkeypatch.setattr(I, "_ccd_index", lambda *a, **k: {})
    got = I.resolve_component("m.cif", "A", 1, "LIG")
    assert got["dictionary_read"] is False and got["decided"] is False, got


def test_candidates_the_library_cannot_describe_are_named(monkeypatch):
    monkeypatch.setattr(I, "_ccd_index", lambda *a, **k: {"x": 1})
    monkeypatch.setattr(I, "_resolve_measured", lambda *a, **k: {
        "found": True, "decided": True, "code": "AAA",
        "formula": {"C": 6}})
    monkeypatch.setattr(I, "candidates_from_composition",
                        lambda *a, **k: ["AAA", "BBB"])
    monkeypatch.setattr(I, "library_formula",
                        lambda c: None if c == "BBB" else {"C": 6})
    got = I.resolve_component("m.cif", "A", 1, "LIG")
    assert got["candidates_not_considered"] == ["BBB"], got
    # The decision stands, with the gap named beside it.
    assert got["decided"] is True and got["code"] == "AAA", got


def test_the_ligand_report_prints_what_each_component_resolves_to():
    out = R.text({"model": "m.cif", "findings": [], "blockers": [],
                  "identity": {"resolved": [{
                      "ligand": "A/301 LIG", "declared": "LIG",
                      "decided": True, "code": "PNM",
                      "declared_code_disagrees":
                          "the file declares LIG and the measurements "
                          "resolve to PNM",
                      "separated_by": "composition"}]}})
    assert "WHAT EACH COMPONENT RESOLVES TO" in out
    assert "DECLARED CODE DISAGREES" in out


def test_the_warhead_reader_takes_the_monomer_library_s_bond_tags(tmp_path):
    pytest.importorskip("rdkit")
    from depverdict.ligand import warhead as W
    doc = gemmi.cif.Document()
    b = doc.add_new_block("comp_LIG")
    a = b.init_mmcif_loop("_chem_comp_atom.", ["atom_id", "type_symbol",
                                                "charge"])
    for name, el in (("C1", "C"), ("O1", "O"), ("C2", "C")):
        a.add_row([name, el, "0"])
    bl = b.init_mmcif_loop("_chem_comp_bond.", ["atom_id_1", "atom_id_2",
                                                 "type", "aromatic"])
    bl.add_row(["C1", "O1", "double", "n"])
    bl.add_row(["C1", "C2", "single", "n"])
    path = tmp_path / "lig.cif"
    doc.write_file(str(path))
    mol, names, comp, note = W.mol_from_dictionary(str(path))
    orders = sorted(str(x.GetBondType()) for x in mol.GetBonds())
    assert orders == ["DOUBLE", "SINGLE"], orders
