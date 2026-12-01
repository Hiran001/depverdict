# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A model that states no experimental method is owed that annotation.

The validation program refuses such a model ("Model must have
_exptl.method defined"), so no report can be produced for it. Built from
the synthetic package with the method removed, and with it present.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import gemmi

from depverdict import run

HERE = pathlib.Path(__file__).resolve().parent


def _package(tmp_path):
    subprocess.run([sys.executable, str(HERE / "make_synthetic.py"),
                    str(tmp_path / "pkg")], check=True, capture_output=True)
    return tmp_path / "pkg" / "synthetic.cif"


def _required(model):
    r = run.run(str(model), None, [])
    return [f for f in r["findings"] if f["check"] ==
            "metadata.required_fields" and "experimental method" in
            (f["summary"] + str(f.get("evidence")))]


def test_a_model_stating_its_method_owes_nothing_for_it(tmp_path):
    assert _required(_package(tmp_path)) == []


def test_a_model_stating_no_method_owes_it(tmp_path):
    m = _package(tmp_path)
    doc = gemmi.cif.read(str(m))
    b = doc.sole_block()
    b.find_mmcif_category("_exptl.").erase()
    out = tmp_path / "no_method.cif"
    doc.write_file(str(out))
    got = _required(out)
    assert got and got[0]["severity"] == "REQUIRED", got
