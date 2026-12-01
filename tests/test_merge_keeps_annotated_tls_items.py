# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The value-level merge keeps annotated items the refinement did not write.

A TLS refinement writes `_pdbx_refine_tls` and `_pdbx_refine_tls_group`
rows carrying its own tensors and ranges. The annotated file's rows carry
items a refinement program does not write: the mandatory
`_pdbx_refine_tls.pdbx_refine_id`, the insertion codes of each range and
its selection details. The merge takes the refined values and keeps those
items on the row describing the same group, and refuses where the two
files do not describe the same groups.

`_refine` is merged the same way, with the statistics of the earlier
refinement declared not carried in `carry.NOT_CARRIED`: an annotated
`ls_R_factor_obs` beside the refined R and R-free would be a stale R.

The postcondition compares every item the annotated file carried against
the written file and the declared table, so a merge that drops an item it
has no declared reason for is refused; the last arm forces that.

Built from the package's synthetic model with gemmi. No case data.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict.refine import carry

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"

XRAY = "'X-RAY DIFFRACTION'"

TENSOR = ["T[1][1]", "T[2][2]", "T[3][3]", "T[1][2]", "T[1][3]", "T[2][3]",
          "L[1][1]", "L[2][2]", "L[3][3]", "L[1][2]", "L[1][3]", "L[2][3]",
          "S[1][1]", "S[1][2]", "S[1][3]", "S[2][1]", "S[2][2]", "S[2][3]",
          "S[3][1]", "S[3][2]", "S[3][3]"]


def _st():
    if not SYNTH.is_file():
        pytest.skip("the synthetic fixture has not been generated")
    return gemmi.read_structure(str(SYNTH))


def _base(path, *, shift=0.0, refine: dict | None = None):
    st = _st().clone()
    for m in st:
        for ch in m:
            for r in ch:
                for a in r:
                    a.pos = gemmi.Position(a.pos.x + shift, a.pos.y, a.pos.z)
    doc = st.make_mmcif_document()
    b = doc.sole_block()
    if refine is not None:
        b.find_mmcif_category("_refine.").erase()
        for k, v in refine.items():
            b.set_pair("_refine." + k, v)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(path))
    return path


TWO_GROUPS = (("A", "1", "A", "38"), ("B", "1", "B", "38"))


def _annotated_tls(path, ranges=TWO_GROUPS):
    """Two groups, written as an annotated deposition carries them."""
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    t = b.init_mmcif_loop("_pdbx_refine_tls.",
                          ["id", "pdbx_refine_id", "origin_x", "origin_y",
                           "origin_z"] + TENSOR)
    for g in ("1", "2"):
        t.add_row([g, "'X-RAY DIFFRACTION'", "1.0", "2.0", "3.0"]
                  + ["0.1000"] * 3 + ["0.0000"] * 18)
    g = b.init_mmcif_loop("_pdbx_refine_tls_group.", [
        "id", "pdbx_refine_id", "refine_tls_id", "beg_auth_asym_id",
        "beg_auth_seq_id", "beg_PDB_ins_code", "end_auth_asym_id",
        "end_auth_seq_id", "end_PDB_ins_code", "selection_details"])
    for i, (bc, bs, ec, es) in enumerate(ranges, start=1):
        g.add_row([str(i), "'X-RAY DIFFRACTION'", str(i), bc, bs, "?", ec,
                   es, "?", f"'chain {bc} as deposited'"])
    doc.write_file(str(path))
    return path


def _refined_tls(path, ranges=TWO_GROUPS, t11=("0.2500", "0.3500")):
    """The rows a refinement program writes: its tensors and ranges, no
    `pdbx_refine_id` on the tensors, no insertion codes, no selection
    details."""
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    t = b.init_mmcif_loop("_pdbx_refine_tls.",
                          ["id", "details", "method", "origin_x", "origin_y",
                           "origin_z"] + TENSOR)
    for g, v in zip(("1", "2"), t11):
        t.add_row([g, "?", "refined", "1.1", "2.1", "3.1"]
                  + [v, "0.1100", "0.1200"] + ["0.0100"] * 18)
    g = b.init_mmcif_loop("_pdbx_refine_tls_group.", [
        "id", "refine_tls_id", "beg_auth_asym_id", "beg_auth_seq_id",
        "end_auth_asym_id", "end_auth_seq_id", "selection"])
    for i, (bc, bs, ec, es) in enumerate(ranges, start=1):
        g.add_row([str(i), str(i), bc, bs, ec, es, "?"])
    doc.write_file(str(path))
    return path


def _rows(path, cat):
    b = gemmi.cif.read(str(path)).sole_block()
    t = b.find_mmcif_category("_" + cat + ".")
    tags = [x.split(".", 1)[1] for x in t.tags]
    return [dict(zip(tags, (gemmi.cif.as_string(r[i]) for i in
                            range(len(tags))))) for r in t]


def _pair(tmp_path, *, ann_refine=None, ref_refine=None,
          ref_ranges=TWO_GROUPS):
    ann = _annotated_tls(_base(tmp_path / "a" / "ann.cif", refine=ann_refine))
    ref = _refined_tls(_base(tmp_path / "r" / "ref.cif", shift=0.1,
                             refine=ref_refine), ranges=ref_ranges)
    return ann, ref


def test_the_merged_tls_rows_keep_the_annotated_items(tmp_path):
    """The mandatory `pdbx_refine_id`, the insertion codes and the
    selection details survive, each on its own group, and the tensors are
    the refinement's."""
    ann, ref = _pair(tmp_path)
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    tls = {r["id"]: r for r in _rows(rec["output"], "pdbx_refine_tls")}
    grp = {r["id"]: r for r in _rows(rec["output"], "pdbx_refine_tls_group")}
    assert set(tls) == {"1", "2"} and set(grp) == {"1", "2"}
    assert all(r.get("pdbx_refine_id") == "X-RAY DIFFRACTION"
               for r in tls.values()), tls
    assert tls["1"]["T[1][1]"] == "0.2500" and tls["2"]["T[1][1]"] == "0.3500"
    assert tls["1"]["origin_x"] == "1.1", "the origin is the refinement's"
    assert grp["1"]["selection_details"] == "chain A as deposited", grp
    assert grp["2"]["selection_details"] == "chain B as deposited", grp
    assert all("beg_PDB_ins_code" in r and "end_PDB_ins_code" in r
               and r["pdbx_refine_id"] == "X-RAY DIFFRACTION"
               for r in grp.values()), grp
    assert "pdbx_refine_id" in rec["annotated_items_carried"][
        "pdbx_refine_tls"], rec["annotated_items_carried"]


def test_refine_keeps_method_items_and_drops_the_earlier_r(tmp_path):
    """An annotated `_refine` item the refinement did not write is kept
    unless it is a statistic of the earlier refinement, and every item
    not carried is named with its reason."""
    ann, ref = _pair(
        tmp_path,
        ann_refine={"entry_id": "XXXX", "pdbx_refine_id": XRAY,
                    "ls_R_factor_obs": "0.1900",
                    "ls_R_factor_R_free": "0.2400",
                    "pdbx_starting_model": "'a search model'"},
        ref_refine={"entry_id": "XXXX", "pdbx_refine_id": XRAY,
                    "ls_R_factor_R_work": "0.1800",
                    "ls_R_factor_R_free": "0.2300"})
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    (row,) = _rows(rec["output"], "refine")
    assert row["ls_R_factor_R_free"] == "0.2300", "the refinement's R-free"
    assert row["pdbx_starting_model"] == "a search model", row
    assert "ls_R_factor_obs" not in row, row
    why = rec["annotated_items_not_carried"]["refine"]["ls_R_factor_obs"]
    assert "stale R" in why, why


def test_a_new_tls_category_names_the_refinement(tmp_path):
    """Where the annotated file states no TLS groups and the refinement
    wrote tensors without `pdbx_refine_id`, the rows take the id
    `_refine` states."""
    ann = _base(tmp_path / "a" / "ann.cif",
                refine={"entry_id": "XXXX",
                        "pdbx_refine_id": "'X-RAY DIFFRACTION'"})
    ref = _refined_tls(_base(tmp_path / "r" / "ref.cif", shift=0.1))
    rec = carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                             refined_is_an_intermediate=True)
    tls = _rows(rec["output"], "pdbx_refine_tls")
    assert tls and all(r.get("pdbx_refine_id") == "X-RAY DIFFRACTION"
                       for r in tls), tls
    assert rec["pdbx_refine_id_filled_from_refine"]["pdbx_refine_tls"] == [
        "pdbx_refine_id"], rec["pdbx_refine_id_filled_from_refine"]


def test_groups_that_differ_are_refused(tmp_path):
    """A refined group whose range is not the annotated group's would
    receive another group's selection details, so the merge refuses and
    writes nothing."""
    ann, ref = _pair(tmp_path, ref_ranges=(("A", "1", "A", "38"),
                                           ("B", "5", "B", "38")))
    with pytest.raises(carry.CarryRefused) as e:
        carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                           refined_is_an_intermediate=True)
    assert "ranges differ" in str(e.value), str(e.value)
    assert not list((tmp_path / "out").glob("*.mmcif"))


def test_an_item_dropped_without_a_declared_reason_is_refused(
        tmp_path, monkeypatch):
    """The postcondition reads the declared table, not the merge's own
    account of what it did. A merge that writes the refined rows alone,
    as a wholesale replacement does, loses `pdbx_refine_id` and the
    selection details, and the written file is refused and deleted."""
    ann, ref = _pair(tmp_path)

    def wholesale(cat, a_table, r_table, refine_id, entry):
        tags = [t.split(".", 1)[1] for t in r_table.tags]
        rows = [[r[i] if r.has(i) else "?" for i in range(len(tags))]
                for r in r_table]
        return {"tags": tags, "rows": rows, "carried": [], "filled": [],
                "not_carried": {}}

    # `raising=False`: a merge that replaces the categories wholesale
    # itself, with no item-level step to replace, is held to the same
    # refusal.
    monkeypatch.setattr(carry, "_merge_category", wholesale, raising=False)
    with pytest.raises(carry.CarryRefused) as e:
        carry.merge_values(str(ref), str(ann), str(tmp_path / "out"),
                           refined_is_an_intermediate=True)
    msg = str(e.value)
    assert "pdbx_refine_id" in msg and "selection_details" in msg, msg
    assert not list((tmp_path / "out").glob("*.mmcif"))
