# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The hold under insertion codes, a coordinates-only refinement of a TLS
model, and scratch cleanup on a check that fails.

Every model is built here, from the suite's synthetic chain or invented
residues; nothing is read from outside the repository. The refinement
arms need refmac5 and report NOT RUN without it.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil

import gemmi
import numpy as np
import pytest

from depverdict import ccp4
from depverdict.refine import anchor

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic"


def _need_refmac():
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _chain_with_insertion_code(path):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for num, icode, x0 in ((51, " ", 0.0), (52, " ", 5.0), (52, "A", 10.0),
                           (53, " ", 15.0)):
        r = gemmi.Residue()
        r.name, r.seqid = "ALA", gemmi.SeqId(num, icode)
        r.entity_type = gemmi.EntityType.Polymer
        for k, (an, el) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"),
                                      ("O", "O"), ("CB", "C"))):
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(x0 + k * 0.9, 5.0 + (k % 2) * 0.7, 5.0)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return str(path)


def _ca(st, num, icode):
    return next(r for r in st[0]["A"] if r.seqid.num == num
                and r.seqid.icode == icode).find_atom("CA", "*").pos


# ------------------------------------------------- the hold, insertion codes

def test_held_residues_sharing_a_number_are_restored_to_their_own_input(
        tmp_path):
    """Two held residues numbered 52 and 52A each return to their own input
    coordinates, or the hold refuses: a key without the insertion code
    writes one residue's coordinates onto the other."""
    src = _chain_with_insertion_code(tmp_path / "in.cif")
    st = gemmi.read_structure(src)
    for r in st[0]["A"]:
        for a in r:
            a.pos = gemmi.Position(a.pos.x + 0.3, a.pos.y, a.pos.z)
    ref = tmp_path / "refined.cif"
    st.make_mmcif_document().write_file(str(ref))
    try:
        anchor.restore_positions(src, str(ref), [("A", 52)])
    except (RuntimeError, ValueError):
        return                              # refusing is an honest outcome
    s_in, s_out = gemmi.read_structure(src), gemmi.read_structure(str(ref))
    for num, ic in ((52, " "), (52, "A")):
        assert _ca(s_out, num, ic).dist(_ca(s_in, num, ic)) < 1e-3, (num, ic)


def test_held_residues_sharing_a_number_write_distinct_hold_lines(tmp_path):
    """Residues 52 and 52A write one line per atom each: the second names
    its insertion code, so no line of one is a line of the other and the
    program is asked to restrain both."""
    src = _chain_with_insertion_code(tmp_path / "in.cif")
    lines = anchor.keywords(src, [("A", 52)], 0.005)
    assert len(lines) == 10 and len(set(lines)) == 10, lines
    assert sum(" residue 52 insertion A atom " in k for k in lines) == 5


def test_a_held_heavy_atom_missing_from_the_output_still_raises(tmp_path):
    """Hydrogens may be missing from the refined file; a heavy atom may
    not."""
    src = _chain_with_insertion_code(tmp_path / "in.cif")
    st = gemmi.read_structure(src)
    st[0]["A"]["51"][0].remove_atom("CB", "\x00")
    ref = tmp_path / "refined.cif"
    st.make_mmcif_document().write_file(str(ref))
    with pytest.raises(RuntimeError):
        anchor.restore_positions(src, str(ref), [("A", 51)])


def test_a_restraint_shortfall_refuses_the_refined_model(tmp_path,
                                                         monkeypatch):
    """Fewer restraints imposed than hold lines written raises
    RefmacFailed: the refined model is not used."""
    _need_refmac()
    from depverdict.refine import local, refmac
    fx = _module("make_hand_fixture").residue(tmp_path / "fx", "VAL", 5,
                                              turn_deg=120.0)
    nb = local.neighbourhood([fx["model"]], [("A", 5)])
    real = anchor.restraint_count
    monkeypatch.setattr(anchor, "restraint_count",
                        lambda log: (real(log) or 1) - 1)
    with pytest.raises(refmac.RefmacFailed):
        refmac.run(fx["model"], fx["sf"], str(tmp_path / "ref"), ncyc=1,
                   hold=nb["hold"])


# --------------------------------- a TLS model refined for coordinates only

def _tls_model(tmp_path):
    """The suite's synthetic chain in one TLS group, its records the
    group's contribution plus an isotropic residual (`test_tls_restart`)."""
    if not (SYNTH / "synthetic.cif").is_file():
        pytest.skip("NOT RUN, not a pass: the synthetic fixture has not "
                    "been generated")
    return _module("test_tls_restart")._total_adp_model(tmp_path)


def _u(a):
    u = a.aniso
    return np.array([u.u11, u.u22, u.u33, u.u12, u.u13, u.u23])


def _tensors(path):
    b = gemmi.cif.read(str(path))
    blk = next(x for x in b if x.find_values("_atom_site.id"))
    return [float(v) for t in ("T[1][1]", "T[2][2]", "T[3][3]", "T[1][2]",
                               "L[1][1]", "L[2][2]", "S[1][1]")
            for v in blk.find_values(f"_pdbx_refine_tls.{t}")]


def test_a_tls_model_keeps_its_parameters_when_only_coordinates_refine(
        tmp_path):
    """The fixture's group has T only (L and S zero), so its contribution
    does not depend on position and every atom's record must come back as
    it went in. The same refinement with B and TLS refined changes them,
    which is what shows the comparison can fail."""
    _need_refmac()
    from depverdict.refine import refmac
    model = _tls_model(tmp_path)
    mtz = str(SYNTH / "synthetic.mtz")
    st = gemmi.read_structure(model)
    keys = [(ch.name, r.seqid.num, a.name) for ch in st[0] for r in ch
            for a in r if not a.element.is_hydrogen]
    hold = sorted({(k[0], k[1]) for k in keys} - {("A", n)
                                                  for n in range(10, 15)})
    u0 = {(ch.name, r.seqid.num, a.name): _u(a) for ch in st[0] for r in ch
          for a in r}

    def worst(out):
        s = gemmi.read_structure(out)
        u1 = {(ch.name, r.seqid.num, a.name): _u(a) for ch in s[0]
              for r in ch for a in r}
        return max(float(np.abs(u1[k] - u0[k]).max()) for k in keys
                   if k in u1)

    full = refmac.run(model, mtz, str(tmp_path / "full"), ncyc=2,
                      hold=hold)
    only = refmac.run(model, mtz, str(tmp_path / "only"), ncyc=2,
                      hold=hold, positions_only=True)
    assert worst(full["xyzout"]) > 1e-3, worst(full["xyzout"])
    assert worst(only["xyzout"]) < 5e-4, worst(only["xyzout"])
    assert _tensors(only["xyzout"]) == pytest.approx(_tensors(model),
                                                     abs=2e-4)
    said = only["positions_only"]["program_says"]
    assert said["b_mode"] == ["Refinement of one overall Bfactor"], said
    assert said["tls_cycles_run"] == 0, said
    assert only["tls_refined"] is False


# ------------------------------------------- scratch after a failed check

def test_no_copy_of_the_coordinates_outlives_a_check_that_fails(
        tmp_path, monkeypatch):
    """A PDB-format model whose reflections path does not exist: the call
    raises after the conversion, and the converted copy is removed. The
    converter is replaced, so the arm needs no pdb_extract."""
    import tempfile
    from depverdict import convert, run
    scratch = tmp_path / "tmpdir"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    src = _chain_with_insertion_code(tmp_path / "m.cif")
    st = gemmi.read_structure(src)
    p = tmp_path / "m.pdb"
    p.write_text(st.make_pdb_string())

    def converted(model, out_dir=None, **k):
        out = pathlib.Path(out_dir or tempfile.mkdtemp(prefix="dc_cif_"))
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "m.cif"
        st.make_mmcif_document().write_file(str(dest))
        return {"converted": True, "path": str(dest), "note": "converted"}
    monkeypatch.setattr(convert, "to_mmcif", converted)
    with pytest.raises(FileNotFoundError):
        run.run(str(p), sf=str(tmp_path / "absent.mtz"))
    left = [q for q in scratch.rglob("*") if q.is_file()]
    assert left == [], left
