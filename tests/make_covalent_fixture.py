#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Build a covalent acyl-enzyme fixture and its reflections, for the tests.

Everything is generated. The polymer is the invented chain of
`tests/make_synthetic.py` with the serine OG atoms added at tetrahedral
positions. The ligand is a component taken from the CCP4 monomer
library's own ideal coordinates (default AIX, an opened penicillin with
an aldehyde carbon, C15), placed so that its aldehyde carbon is bonded to
the OG of serine A10 at 1.33 A, along the direction of the hydrogen the
link replaces, and turned about that bond to the position furthest from
the rest of the chain. The model declares the bond in `_struct_conn` as
`covale`, which is how a deposited model declares it. The structure
factors are calculated from the model itself, with a five per cent free
set.

  python tests/make_covalent_fixture.py OUTDIR [CODE ATOM]

Returns the paths and the names used. Needs the CCP4 monomer library for
the component's coordinates; `build` raises `LookupError` without it.
"""
from __future__ import annotations

import math
import pathlib
import random
import sys

import gemmi
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_synthetic  # noqa: E402  beside this file

SER_SEQID = 10
LINK_A = 1.33


def _unit(v):
    return v / np.linalg.norm(v)


def _rotation(a, b):
    """The rotation taking unit vector `a` onto unit vector `b`."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9
                           else [0, 1.0, 0]))
        return 2 * np.outer(p, p) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def _about(axis, angle):
    axis = _unit(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _branch(a, b, ref, length, angle, chi):
    """A position `length` from `b`, at `angle` degrees a-b-new and the
    dihedral ref-a-b-new at `chi` degrees."""
    b1 = _unit(b - a)
    perp = _unit(np.cross(np.cross(b1, ref - a), b1))
    side = np.cross(b1, perp)
    t, c = math.radians(180.0 - angle), math.radians(chi)
    d = math.cos(t) * b1 + math.sin(t) * (math.cos(c) * perp
                                          + math.sin(c) * side)
    return b + length * _unit(d)


def _clearance(p, others):
    return float(np.min(np.linalg.norm(others - p, axis=1)))


def _add_og(res, others):
    """OG at 1.417 A from CB, CA-CB-OG 111 degrees, at the staggered
    N-CA-CB-OG furthest from every other residue's atoms."""
    ca, cb, n = (np.array(res.find_atom(x, "*").pos.tolist())
                 for x in ("CA", "CB", "N"))
    og = max((_branch(ca, cb, n, 1.417, 111.0, chi)
              for chi in (60.0, 180.0, 300.0)),
             key=lambda p: _clearance(p, others))
    a = gemmi.Atom()
    a.name, a.element, a.pos = "OG", gemmi.Element("O"), gemmi.Position(*og)
    a.occ, a.b_iso = 1.0, 25.0
    res.add_atom(a)
    return og


def build(code: str = "AIX", atom: str = "C15"):
    """(structure, names) with the ligand linked to SER A10 OG."""
    from depverdict.geometry import library
    ml = library.monomer_lib([code])
    if code not in library.loaded_components(ml):
        raise LookupError(f"the monomer library here defines no {code}")
    cc = ml.monomers[code]
    xyz = {a.id: np.array([a.xyz.x, a.xyz.y, a.xyz.z]) for a in cc.atoms}
    el = {a.id: a.el for a in cc.atoms}
    hs = [b.id2.atom if b.id1.atom == atom else b.id1.atom
          for b in cc.rt.bonds if atom in (b.id1.atom, b.id2.atom)
          and el[b.id2.atom if b.id1.atom == atom
                 else b.id1.atom].is_hydrogen]
    if len(hs) != 1:
        raise LookupError(f"{code} {atom} carries {len(hs)} hydrogens; the "
                          f"fixture needs exactly one to replace")
    st = make_synthetic.build(n_chains=1)
    ch = st[0]["A"]
    ser = None
    for r in ch:
        if r.name == "SER":
            rest = np.array([a.pos.tolist() for q in ch for a in q
                             if q.seqid.num != r.seqid.num])
            og = _add_og(r, rest)
            if r.seqid.num == SER_SEQID:
                ser, og_link = r, og
    assert ser is not None, "the synthetic chain has no SER at A10"
    cb = np.array(ser.find_atom("CB", "*").pos.tolist())
    ca = np.array(ser.find_atom("CA", "*").pos.tolist())
    # The ligand atom at 1.33 A from OG, CB-OG-C 117 degrees, at the
    # staggered CA-CB-OG-C and the turn about the new bond that leave the
    # ligand furthest from the chain. The hydrogen the link replaces
    # points at OG.
    heavy = [n for n in xyz if not el[n].is_hydrogen]
    others = np.array([a.pos.tolist() for r in ch for a in r
                       if not (r.seqid.num == SER_SEQID
                               and a.name in ("OG", "CB"))])
    best = None
    for chi in (60.0, 180.0, 300.0):
        c_target = _branch(cb, og_link, ca, LINK_A, 117.0, chi)
        rot = _rotation(_unit(xyz[hs[0]] - xyz[atom]),
                        _unit(og_link - c_target))
        placed0 = {n: rot @ (xyz[n] - xyz[atom]) for n in heavy}
        axis = _unit(og_link - c_target)
        for k in range(72):
            R = _about(axis, 2 * math.pi * k / 72)
            pos = {n: R @ v + c_target for n, v in placed0.items()}
            lig = np.array([pos[n] for n in heavy if n != atom])
            dmin = float(np.min(np.linalg.norm(
                lig[:, None, :] - others[None, :, :], axis=2)))
            if best is None or dmin > best[0]:
                best = (dmin, pos)
    lres = gemmi.Residue()
    lres.name, lres.seqid, lres.het_flag = code, gemmi.SeqId(1, " "), "H"
    for n in heavy:
        a = gemmi.Atom()
        a.name, a.element = n, el[n]
        a.pos = gemmi.Position(*best[1][n])
        a.occ, a.b_iso = 1.0, 30.0
        lres.add_atom(a)
    lch = gemmi.Chain("B")
    lch.add_residue(lres)
    st[0].add_chain(lch)
    st.setup_entities()
    con = gemmi.Connection()
    con.name, con.type = "covale1", gemmi.ConnectionType.Covale
    m = st[0]
    con.partner1 = gemmi.make_address(m["A"], m["A"][SER_SEQID - 1],
                                      m["A"][SER_SEQID - 1].find_atom(
                                          "OG", "*"))
    con.partner2 = gemmi.make_address(m["B"], m["B"][0],
                                      m["B"][0].find_atom(atom, "*"))
    st.connections.append(con)
    return st, {"code": code, "atom": atom, "leaving_hydrogen": hs[0],
                "ser": ("A", SER_SEQID), "ligand": ("B", 1),
                "closest_other_contact_A": round(best[0], 2)}


def write(out_dir, code: str = "AIX", atom: str = "C15",
          d_min: float = 2.2) -> dict:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st, names = build(code, atom)
    model = out / "covalent.cif"
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    doc.write_file(str(model))
    st2 = gemmi.read_structure(str(model))
    st2.setup_cell_images()
    calc = gemmi.StructureFactorCalculatorX(st2.cell)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(st2.spacegroup_hm)
    mtz.set_cell_for_all(st2.cell)
    mtz.add_dataset("calculated")
    for lbl, typ in (("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")):
        mtz.add_column(lbl, typ)
    rng = random.Random(20261128)
    rows = []
    for hkl in gemmi.make_miller_array(st2.cell, mtz.spacegroup, d_min,
                                       40.0):
        h, k, l = (int(x) for x in hkl)
        f = abs(calc.calculate_sf_from_model(st2[0], (h, k, l)))
        rows.append([h, k, l, 0 if rng.random() < 0.05 else 1,
                     f, max(0.03 * f, 0.1)])
    mtz.set_data(np.array(rows, dtype="float32"))
    sf = out / "covalent.mtz"
    mtz.write_to_file(str(sf))
    return {"model": str(model), "sf": str(sf), **names}


if __name__ == "__main__":
    args = sys.argv[1:]
    print(write(args[0] if args else "covalent_fixture",
                *(args[1:3] if len(args) >= 3 else ())))
