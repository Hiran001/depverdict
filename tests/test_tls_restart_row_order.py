# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The TLS restart reads and writes each atom by its `_atom_site.id`.

Water placement appends rows at the end of the loop, and gemmi files a
water of chain A with chain A's other waters, so the parsed order and the
row order differ while every id is unique. The restart must then still
write each residual onto its own atom; the postcondition that rebuilds
the deposited record from the written file is what shows it did.

The same holds after the refinement: `finish` expands the refined
residual into the total on a file whose rows are out of parse order, and
every atom ends with the B and anisotropic record the in-order file
gives it.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi
import pytest

from depverdict.refine import tls_restart as TR

HERE = pathlib.Path(__file__).resolve().parent


def _suite():
    spec = importlib.util.spec_from_file_location(
        "tr", HERE / "test_tls_restart.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _move_first_a_row_to_the_end(path, dest):
    """The first chain-A atom's row moved to the end of the loop: its id is
    unchanged, so gemmi parses it where it was and the row order differs."""
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    t = b.find_mmcif_category("_atom_site.")
    tags = list(t.tags)
    rows = [[t[i][j] for j in range(len(tags))] for i in range(len(t))]
    asym = tags.index("_atom_site.auth_asym_id")
    k = next(i for i, r in enumerate(rows) if r[asym] == "A")
    rows.append(rows.pop(k))
    t.erase()
    new = b.init_mmcif_loop("_atom_site.", [x.split(".", 1)[1] for x in tags])
    for r in rows:
        new.add_row(r)
    doc.write_file(str(dest))
    st = gemmi.read_structure(str(dest))
    ids = list(gemmi.cif.read(str(dest)).sole_block().find_values(
        "_atom_site.id"))
    assert [str(a.serial) for ch in st[0] for r in ch for a in r] != \
        [gemmi.cif.as_string(x) for x in ids], "the fixture did not reorder"
    return dest


def test_the_restart_writes_by_id_when_the_orders_differ(tmp_path):
    src = _suite()._total_adp_model(tmp_path)
    moved = _move_first_a_row_to_the_end(src, tmp_path / "moved.cif")
    got = TR.prepare(str(moved), str(tmp_path / "restart"))
    assert got["rebuilt_record_largest_difference"] <= 2e-4, got
    same = TR.prepare(str(src), str(tmp_path / "restart_in_order"))
    assert got["atoms_given_a_residual_b"] == same["atoms_given_a_residual_b"]


def test_a_duplicated_id_is_refused(tmp_path, monkeypatch):
    """`decompose` reads the anisotropic records by id and already refuses
    a duplicate; the write's own check is reached here by giving `prepare`
    the decomposition of the intact model."""
    src = _suite()._total_adp_model(tmp_path)
    intact = TR.decompose(str(src))
    assert intact["restartable"] is True
    monkeypatch.setattr(TR, "decompose", lambda m, **k: intact)
    doc = gemmi.cif.read(str(src))
    b = doc.sole_block()
    col = b.find_values("_atom_site.id")
    col[1] = gemmi.cif.as_string(col[0])
    dup = tmp_path / "dup.cif"
    doc.write_file(str(dup))
    with pytest.raises(TR.TLSRestartRefused) as e:
        TR.prepare(str(dup), str(tmp_path / "restart"))
    assert "not unique" in str(e.value), str(e.value)


def _residual_stated_model(tmp_path):
    """The layout REFMAC writes after refinement cycles: a residual B per
    atom, the refined tensors, no anisotropic rows, and a statement
    saying residual. One group over chain A."""
    R = _suite()._repair_suite()
    (tmp_path / "in").mkdir()
    return _suite()._with_group_ranges(R._expandable(R._fixture(
        tmp_path / "in", program_record="U values: residual only")))


def _per_atom(path):
    """{(chain, residue number, icode, atom name, altloc): (B, U)} as a
    parser reads the file, so two files with different ids compare."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    return {(ch.name, r.seqid.num, r.seqid.icode, a.name, a.altloc):
            (round(a.b_iso, 3),
             (round(a.aniso.u11, 4), round(a.aniso.u22, 4),
              round(a.aniso.u33, 4), round(a.aniso.u12, 4),
              round(a.aniso.u13, 4), round(a.aniso.u23, 4)))
            for ch in st[0] for r in ch for a in r}


def test_finish_expands_by_id_when_the_orders_differ(tmp_path):
    """`finish` runs on every TLS restart with refinement cycles. Its
    input keeps the order of the model the refinement was given, so after
    a water placement a chain-A row sits at the end of the loop. The
    expansion completes, the result decomposes as TLS plus a residual,
    and every atom carries the B and anisotropic record that the same
    model gives with its rows in parse order."""
    res = _residual_stated_model(tmp_path)
    assert TR.decompose(str(res))["holds"] == TR.RESIDUAL_STATED
    moved = _move_first_a_row_to_the_end(res, tmp_path / "moved.cif")
    assert TR.decompose(str(moved))["holds"] == TR.RESIDUAL_STATED
    ref = TR.finish(str(res), str(tmp_path / "fin_in_order"))
    got = TR.finish(str(moved), str(tmp_path / "fin_moved"))
    assert got["decomposition"]["holds"] == TR.TOTAL, got["decomposition"]
    assert got["how"] == ref["how"] == (
        "the contribution was added to the residual"), (got["how"], ref["how"])
    a, b = _per_atom(got["output"]), _per_atom(ref["output"])
    assert set(a) == set(b)
    wrong = sorted(k for k in b if a[k] != b[k])
    assert not wrong, [(k, a[k], b[k]) for k in wrong[:3]]
    # The group atoms were expanded: each carries an anisotropic record,
    # and the atoms outside the group carry none.
    n_aniso = sum(1 for v in a.values() if any(v[1]))
    n_a = sum(1 for k in a if k[0] == "A")
    assert n_aniso == n_a > 0, (n_aniso, n_a)
