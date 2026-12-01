# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the B-factor-model refusal in the refinement arm."""
from __future__ import annotations

import pathlib
import tempfile

import gemmi
import pytest

from depverdict.refine import refmac as R


def _plain_model(dest: pathlib.Path) -> str:
    """A model with no TLS and no anisotropic parameters.

    The model is constructed from gemmi primitives rather than read
    from a file, so the fixture carries no local path into the
    repository and runs anywhere.
    """
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for i in range(1, 4):
        res = gemmi.Residue()
        res.name = "ALA"
        res.seqid = gemmi.SeqId(i, " ")
        for name, el in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            a = gemmi.Atom()
            a.name = name
            a.element = gemmi.Element(el)
            a.pos = gemmi.Position(i * 3.0, 0.0, 0.0)
            a.b_iso = 20.0
            a.occ = 1.0
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    out = dest / "plain.pdb"
    st.write_pdb(str(out))
    return str(out)


def test_a_plain_model_is_not_refused() -> None:
    """The negative control for the refusal.

    One isotropic B per atom is what the default keywords refine, so a
    model carrying nothing else is not refused. Without this assertion
    a refusal that stopped every refinement would satisfy every other
    test here.
    """
    with tempfile.TemporaryDirectory() as td:
        m = _plain_model(pathlib.Path(td))
        d = R.b_model_mismatch(m)
        assert d["mismatch"] is False, d
        assert d["n_tls_groups"] == 0, d
        assert d["n_anisotropic_atoms"] == 0, d
        assert "no TLS" in d["why"]


def test_an_anisotropic_model_is_refused_and_says_why() -> None:
    """A model these keywords cannot describe is not refined.

    Refining under a different displacement model discards the
    deposited one without an error. Measured on one package refined
    under TLS, a 10-cycle run under the default
    keywords raises R-work by 0.0203 and R-free by 0.0277.
    """
    with tempfile.TemporaryDirectory() as td:
        m = _plain_model(pathlib.Path(td))
        st = gemmi.read_structure(m)
        for ch in st[0]:
            for r in ch:
                for a in r:
                    a.aniso = gemmi.SMat33f(0.25, 0.25, 0.25,
                                            0.01, 0.01, 0.01)
        aniso = str(pathlib.Path(td) / "aniso.pdb")
        st.setup_entities()
        st.write_pdb(aniso)
        d = R.b_model_mismatch(aniso)
        assert d["mismatch"] is True, d
        assert d["n_anisotropic_atoms"] == 12, d
        assert "anisotropic parameters" in d["why"]
        # The refusal names the opt-out, so a caller does not have to
        # guess at a keyword.
        assert "b_model_mismatch_is_accepted" in d["what_would_allow_it"]


def test_the_opt_out_is_recorded_not_merely_honoured() -> None:
    """Accepting the mismatch leaves a trace in the record.

    `run`'s record carries `b_model.reproduced` and
    `b_model.accepted_a_mismatch`, so output produced under the opt-out
    is marked as such and is not read as a refinement of the deposited
    displacement model. Asserted on the source of `run`.
    """
    import ast
    src = pathlib.Path(R.__file__).read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "run")
    body_src = ast.get_source_segment(src, fn) or ""
    assert '"reproduced"' in body_src
    assert '"accepted_a_mismatch"' in body_src
    assert "b_model_mismatch_is_accepted" in body_src
