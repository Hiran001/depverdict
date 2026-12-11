# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A model that carries hydrogens comes back from refinement with them.

Refined with `make hydrogen ALL hout NO` (riding hydrogens generated for
the refinement and none written), a model that carries hydrogens comes back
with none: the merge onto the annotated model then refuses the different
atom set, or a one-block output is judged without its hydrogens. A model
with hydrogens is therefore refined with `make hydrogen YES hout YES` and the
written model must carry the input's hydrogens by name, none added
(`refmac.keep_hydrogens_keywords`, `refmac.HYDROGENS_NOT_WRITTEN_BACK_MAX_FRACTION`).

The keyword arm needs nothing installed. The refinement arm adds riding
hydrogens to the synthetic model from CCP4's monomer library and runs one
cycle of REFMAC; it needs CCP4 and reports NOT RUN without it.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict.refine import refmac

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"
MTZ = HERE / "synthetic" / "synthetic.mtz"


def test_the_make_line_keeps_the_model_s_hydrogens():
    kw, changed = refmac.keep_hydrogens_keywords(
        ["make hydrogen ALL hout NO", "ncyc 5"])
    assert kw == ["make hydrogen YES hout YES", "ncyc 5"], kw
    assert changed == [{"from": "make hydrogen ALL hout NO",
                        "to": "make hydrogen YES hout YES"}]
    kw, _ = refmac.keep_hydrogens_keywords(["make check NONE", "ncyc 5"])
    assert kw[0] == "make check NONE hydrogen YES hout YES", kw
    kw, _ = refmac.keep_hydrogens_keywords(["ncyc 5"])
    assert kw == ["make hydrogen YES hout YES", "ncyc 5"], kw


def _with_hydrogens(tmp_path):
    import os
    try:
        from depverdict import ccp4
        root = ccp4.root()
        mon = pathlib.Path(root) / "lib" / "data" / "monomers" if root \
            else None
        refmac.find_refmac()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    if mon is None or not mon.is_dir() or not (SYNTH.is_file()
                                               and MTZ.is_file()):
        pytest.skip("NOT RUN, not a pass: CCP4's monomer library or the "
                    "synthetic fixture is absent")
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    monlib = gemmi.read_monomer_lib(str(mon), st[0].get_all_residue_names())
    gemmi.prepare_topology(st, monlib,
                           h_change=gemmi.HydrogenChange.ReAddButWater,
                           ignore_unknown_links=True)
    (tmp_path / "in").mkdir()
    p = tmp_path / "in" / "with_h.cif"
    st.make_mmcif_document().write_file(str(p))
    return p


def test_a_refinement_writes_back_the_model_s_hydrogens(tmp_path):
    model = _with_hydrogens(tmp_path)
    h_in = refmac.hydrogen_atoms(model)
    assert len(h_in) > 100, len(h_in)
    r = refmac.run(str(model), str(MTZ), str(tmp_path / "out"), ncyc=1)
    h_out = refmac.hydrogen_atoms(r["xyzout"])
    assert h_out <= h_in, sorted(h_out - h_in)[:3]
    assert len(h_in - h_out) <= (
        refmac.HYDROGENS_NOT_WRITTEN_BACK_MAX_FRACTION * len(h_in)), \
        sorted(h_in - h_out)[:5]
    assert (r.get("hydrogens") or {}).get("in_input") == len(h_in)
