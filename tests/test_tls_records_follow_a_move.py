# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A moved atom's TLS-derived anisotropic record follows it.

The model is the TLS tests' total-ADP fixture. One atom inside the TLS
group is moved by 0.4 A in the document; without the record following,
the TLS restart refuses the file, and with it the file is rebuilt.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi
import pytest

from depverdict.geometry import fix
from depverdict.refine import tls_restart as TR

HERE = pathlib.Path(__file__).resolve().parent


def _tls_model(tmp_path):
    """The TLS tests' fixture with a libration tensor of 10 deg^2 on the
    diagonal, expanded to total ADPs, so the contribution depends on the
    position as it does in a refined structure."""
    spec = importlib.util.spec_from_file_location(
        "tr", HERE / "test_tls_restart.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from depverdict.fix import tls as fix_tls
    R = m._repair_suite()
    (tmp_path / "in").mkdir()
    src = m._with_group_ranges(R._expandable(R._fixture(
        tmp_path / "in", program_record="U values: residual only")))
    doc = gemmi.cif.read(str(src))
    b = doc.sole_block()
    for k in ("L[1][1]", "L[2][2]", "L[3][3]"):
        col = b.find_values(f"_pdbx_refine_tls.{k}")
        for i in range(len(col)):
            col[i] = "10.0000"
    doc.write_file(str(src))
    rec = fix_tls.expand_tls_into_adp(str(src), str(tmp_path / "total"))
    return rec["output"]


def _moved(path, out, follow):
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    t = b.find("_atom_site.", ["id", "auth_asym_id", "auth_seq_id",
                               "label_atom_id", "Cartn_x", "Cartn_y",
                               "Cartn_z"])
    row = next(r for r in t if r[1] == "A" and r[2] == "5" and r[3] == "CA")
    old = tuple(float(row[i]) for i in (4, 5, 6))
    new = (old[0] + 0.4, old[1], old[2])
    row[4] = f"{new[0]:.3f}"
    if follow:
        assert fix._tls_records_follow(
            b, [(row[0], "A", 5, old, new)]) == 1
    doc.write_file(str(out))
    return out


def test_without_the_record_following_the_restart_refuses(tmp_path):
    src = _tls_model(tmp_path)
    assert TR.decompose(src)["restartable"] is True
    bad = _moved(src, tmp_path / "stale.cif", follow=False)
    with pytest.raises(Exception):
        TR.prepare(str(bad), str(tmp_path / "p1"))


def test_with_the_record_following_the_restart_rebuilds_it(tmp_path):
    src = _tls_model(tmp_path)
    good = _moved(src, tmp_path / "followed.cif", follow=True)
    got = TR.prepare(str(good), str(tmp_path / "p2"))
    assert got["rebuilt_record_largest_difference"] <= 2e-4


def test_the_geometry_writer_applies_it():
    import inspect
    src = inspect.getsource(fix._write_positions_into_document)
    assert "_tls_records_follow(block, moves)" in src
