# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A warhead beside its nucleophile with no link declared is reported.

The fixture places a component that carries an aldehyde (NDV, from the
CCD's own ideal coordinates) so that the aldehyde carbon sits a chosen
distance from a serine OG. Without a CCD these do not run, which is not
a pass.

On nothing: no finding where the group is too far, where a link is
declared, or where the CCD does not hold the component.
"""
from __future__ import annotations

import numpy as np
import gemmi
import pytest

CODE = "NDV"


def _ccd_or_skip():
    pytest.importorskip("rdkit")
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    for code in (CODE, "SER"):
        if code not in c:
            pytest.skip(f"NOT RUN, not a pass: the CCD here has no {code}")
    return c


def _ideal(c, code):
    b = gemmi.cif.read_string(c.block_text(code)).sole_block()
    t = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                    "pdbx_model_Cartn_x_ideal",
                                    "pdbx_model_Cartn_y_ideal",
                                    "pdbx_model_Cartn_z_ideal"])
    return [(gemmi.cif.as_string(r[0]), r[1], np.array([float(r[k])
             for k in (2, 3, 4)])) for r in t if r[1].upper() != "H"]


def _aldehyde_carbon(c):
    import tempfile, pathlib
    from depverdict.ligand import warhead
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / f"{CODE}.cif"
        p.write_text(c.block_text(CODE))
        hits = warhead.scan(str(p), CODE)["warheads"]
    names = next(h["atoms"] for h in hits if h["warhead"] == "aldehyde")
    return names[0]


def _model(tmp_path, distance, *, link=False):
    c = _ccd_or_skip()
    ser = _ideal(c, "SER")
    lig = _ideal(c, CODE)
    og = next(x for n, _, x in ser if n == "OG")
    ca = _aldehyde_carbon(c)
    cpos = next(x for n, _, x in lig if n == ca)
    centre = np.mean([x for _, _, x in lig], axis=0)
    away = (centre - cpos) / np.linalg.norm(centre - cpos)
    shift = og + np.array([distance, 0.0, 0.0]) - cpos
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(90, 90, 90, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    for chn, code, atoms, delta, num in (("A", "SER", ser, np.zeros(3), "1"),
                                         ("B", CODE, lig, shift, "1")):
        ch, r = gemmi.Chain(chn), gemmi.Residue()
        r.name, r.seqid = code, gemmi.SeqId(num)
        r.het_flag = "H" if code == CODE else "A"
        for n, el, x in atoms:
            if code == "SER" and n == "OXT":
                continue
            a = gemmi.Atom()
            a.name, a.element = n, gemmi.Element(el)
            a.pos = gemmi.Position(*(x + delta))
            a.occ, a.b_iso = 1.0, 30.0
            r.add_atom(a)
        ch.add_residue(r)
        m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    if link:
        con = gemmi.Connection()
        con.name, con.type = "covale1", gemmi.ConnectionType.Covale
        con.partner1 = gemmi.make_address(m["A"], m["A"][0],
                                          m["A"][0].find_atom("OG", "*"))
        con.partner2 = gemmi.make_address(m["B"], m["B"][0],
                                          m["B"][0].find_atom(ca, "*"))
        st.connections.append(con)
    p = tmp_path / f"m_{distance}_{int(link)}.cif"
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def _notes(path):
    from depverdict import run
    from depverdict.checks import ligand as L
    ctx = run.build_context(path)
    return [f for f in L.undeclared_link(ctx)
            if "nucleophile that group reacts with" in f.summary]


def test_a_warhead_beside_its_nucleophile_is_reported(tmp_path):
    got = _notes(_model(tmp_path, 3.0))
    assert len(got) == 1, [f.summary for f in got]
    assert "aldehyde" in got[0].summary and "SER" in got[0].summary
    assert got[0].severity == "INFO"


def test_too_far_or_declared_is_not_reported(tmp_path):
    assert _notes(_model(tmp_path, 5.0)) == []
    assert _notes(_model(tmp_path, 3.0, link=True)) == []
