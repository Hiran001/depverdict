# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The validation report describes the model the loop started from.

A row on a residue whose coordinates have changed since is set aside,
counted and named, and never acted on as if it described the residue as
it now stands. Rows on residues that did not change are kept.

On nothing: no report, or a model identical to the one the report
scored, sets nothing aside.
"""
from __future__ import annotations

import pathlib

import gemmi

from depverdict.orchestrate import state

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


def _report(path):
    rows = []
    for num in (1, 2):
        rows.append(f'<ModelledSubgroup chain="A" resnum="{num}" '
                    f'resname="X" icode=" " altcode=" " model="1" '
                    f'rota="OUTLIER" rsrz="2.5"/>')
    path.write_text("<wwPDB-validation-information><Entry "
                    'attemptedValidationSteps="molprobity,eds"/>'
                    + "".join(rows) + "</wwPDB-validation-information>")
    return str(path)


def _moved(tmp_path, num, by):
    st = gemmi.read_structure(str(SYNTH))
    for r in st[0]["A"]:
        if r.seqid.num == num:
            for a in r:
                a.pos = gemmi.Position(a.pos.x + by, a.pos.y, a.pos.z)
    out = tmp_path / "moved.cif"
    st.make_mmcif_document().write_file(str(out))
    return str(out)


def test_a_moved_residue_is_found_and_an_unmoved_one_is_not(tmp_path):
    moved = _moved(tmp_path, 1, 0.2)
    assert state.residues_changed_since(str(SYNTH), moved) == {"A/1"}
    assert state.residues_changed_since(str(SYNTH), str(SYNTH)) == set()


def test_rows_on_a_changed_residue_are_set_aside_and_counted(tmp_path):
    rep = _report(tmp_path / "r.xml")
    moved = _moved(tmp_path, 1, 0.2)
    full = state.validation_flags(rep, model=moved)
    assert full["rotamer"]["value"] == 2
    got = state.validation_flags(rep, model=moved, set_aside={"A/1"})
    assert got["rotamer"]["value"] == 1
    assert got["rotamer"]["residues"] == ["A/2"]
    assert got["set_aside"]["n_rows"] == 1
    assert got["set_aside"]["residues"] == ["A/1"]


def test_with_nothing_changed_nothing_is_set_aside(tmp_path):
    rep = _report(tmp_path / "r.xml")
    got = state.validation_flags(rep, model=str(SYNTH), set_aside=set())
    assert "set_aside" not in got
    assert got["rotamer"]["value"] == 2


def test_the_driver_binds_the_report_to_the_starting_model():
    import ast
    from depverdict.orchestrate import driver
    src = pathlib.Path(driver.__file__).read_text()
    assert "_report_bound_to = str(model) if report else None" in src
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "state_of"]
    assert calls and all(
        any(k.arg == "report_bound_to" for k in c.keywords) for c in calls)
