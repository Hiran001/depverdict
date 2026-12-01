#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Build models with a centre modelled at the opposite hand, and the
reflections of the correctly handed model, for the tests.

Everything is generated. Two kinds of fixture:

  residue  the invented chain of `tests/make_synthetic.py` (one chain),
           with one residue's side chain completed from the CCP4 monomer
           library's own ideal coordinates, superposed on its N, CA and
           C, which is L, and turned about CA-CB to the staggered chi1
           furthest from the rest of the chain. The structure factors are
           calculated from that model. The model handed back has the side
           chain reflected through the plane of N, CA and C, which reads
           the D hand at CA.
  ligand   the covalent acyl-enzyme of `tests/make_covalent_fixture.py`
           (a component from the library's ideal coordinates, linked
           through one atom to a serine OG). The structure factors are
           calculated from it. The model handed back has one substituent
           of each named centre reflected through the plane of that centre
           and its two other heavy neighbours, which inverts the centre
           and moves nothing else; where `turn` names bonds, the group on
           the far side of each is also turned about it, so the model
           carries a pendant group at an orientation the reflections do
           not support.
  free     a component from the library's ideal coordinates, with no link,
           beside the invented chain, inverted and turned the same way.

  python tests/make_hand_fixture.py OUTDIR residue [CODE SEQID]
  python tests/make_hand_fixture.py OUTDIR ligand [CODE ATOM CENTRE ...]

Needs the CCP4 monomer library; raises `LookupError` without it.
"""
from __future__ import annotations

import math
import pathlib
import random
import sys

import gemmi
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_covalent_fixture  # noqa: E402  beside this file
import make_synthetic  # noqa: E402  beside this file

MAIN_CHAIN = ("N", "CA", "C", "O", "OXT")


def _np(p):
    return np.array([p.x, p.y, p.z])


def _kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def _reflect(p, a, b, c):
    """p reflected through the plane of a, b and c."""
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n)
    return p - 2.0 * np.dot(p - a, n) * n


def _about(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _sf(st, out: pathlib.Path, stem: str, d_min: float = 2.0) -> str:
    st2 = st.clone()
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
    for hkl in gemmi.make_miller_array(st2.cell, mtz.spacegroup, d_min, 40.0):
        h, k, l = (int(x) for x in hkl)
        f = abs(calc.calculate_sf_from_model(st2[0], (h, k, l)))
        rows.append([h, k, l, 0 if rng.random() < 0.05 else 1, f,
                     max(0.03 * f, 0.1)])
    mtz.set_data(np.array(rows, dtype="float32"))
    p = out / f"{stem}.mtz"
    mtz.write_to_file(str(p))
    return str(p)


def _write(st, path: pathlib.Path) -> str:
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    doc.write_file(str(path))
    return str(path)


def residue(out_dir, code: str = "VAL", seqid: int = 5,
            turn_deg: float = 0.0) -> dict:
    """A one-chain model whose residue `seqid` is `code` with the D hand at
    CA, and the reflections of the same model with the L hand.

    `turn_deg` turns the reflected side chain about CA-CB, so that the
    reflection alone does not return the side chain the reflections were
    calculated from and a rotamer has to be chosen."""
    from depverdict.geometry import library
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    code = code.upper()
    got = library.restraints([code]).get(code)
    if got is None:
        raise LookupError(f"the monomer library here defines no {code}")
    ideal = {a.id: _np(a.xyz) for a in got.atoms
             if not a.el.is_hydrogen}
    st = make_synthetic.build(n_chains=1)
    ch = st[0]["A"]
    res = ch[str(seqid)][0]
    res.name = code
    for name in [a.name for a in res if a.name not in MAIN_CHAIN]:
        res.remove_atom(name, "\x00")
    # Positions are copied now. A gemmi Atom is a reference into its
    # residue's atom vector, and adding atoms below reallocates that
    # vector, so an Atom held across the additions reads freed memory.
    at = {a.name: _np(a.pos) for a in res}
    P = np.array([ideal[n] for n in ("N", "CA", "C")])
    Q = np.array([at[n] for n in ("N", "CA", "C")])
    R, t = _kabsch(P, Q)
    side = {n: R @ x + t for n, x in ideal.items() if n not in MAIN_CHAIN}
    rest = np.array([_np(a.pos) for r in ch for a in r
                     if r.seqid.num != seqid])
    ca, cb = at["CA"], side["CB"]
    best = None
    for k in range(3):
        rot = _about(cb - ca, 2 * math.pi * k / 3)
        cand = {n: (cb + rot @ (x - cb)) if n != "CB" else x
                for n, x in side.items()}
        far = min(float(np.min(np.linalg.norm(rest - x, axis=1)))
                  for x in cand.values())
        if best is None or far > best[0]:
            best = (far, cand)
    for n, x in best[1].items():
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(
            next(b.el.name for b in got.atoms if b.id == n))
        a.pos, a.occ, a.b_iso = gemmi.Position(*x), 1.0, 25.0
        res.add_atom(a)
    st.setup_entities()
    truth = _write(st, out / "hand_truth.cif")
    sf = _sf(st, out, "hand_truth")
    n, ca, c = (at[x] for x in ("N", "CA", "C"))
    for a in res:
        if a.name not in MAIN_CHAIN:
            a.pos = gemmi.Position(*_reflect(_np(a.pos), n, ca, c))
    if turn_deg:
        cb = _np(res.find_atom("CB", "*").pos)
        rot = _about(cb - ca, math.radians(turn_deg))
        for a in res:
            if a.name not in MAIN_CHAIN + ("CB",):
                a.pos = gemmi.Position(*(cb + rot @ (_np(a.pos) - cb)))
    model = _write(st, out / "hand_inverted.cif")
    return {"model": model, "truth": truth, "sf": sf, "chain": "A",
            "seqid": seqid, "code": code,
            "side_chain": sorted(best[1]),
            "closest_other_contact_A": round(best[0], 2)}


def _branch(st_res, centre: str, start: str, names_bonded: dict) -> set:
    seen, stack = set(), [start]
    while stack:
        x = stack.pop()
        if x in seen or x == centre:
            continue
        seen.add(x)
        stack.extend(y for y in names_bonded[x] if y not in seen)
    return seen


def _turn(lig, bonded: dict, turn: dict) -> dict:
    """Turn, for each `{"P-Q": degrees}`, the atoms on Q's side of the
    bond P-Q (Q itself excluded) about the axis from P to Q."""
    pos = {a.name: a for a in lig}
    done = {}
    for bond, deg in (turn or {}).items():
        p, q = bond.split("-")
        side = _branch(lig, p, q, bonded) - {q}
        axis_at = _np(pos[q].pos)
        rot = _about(axis_at - _np(pos[p].pos), math.radians(float(deg)))
        for x in side:
            pos[x].pos = gemmi.Position(
                *(axis_at + rot @ (_np(pos[x].pos) - axis_at)))
        done[bond] = {"degrees": float(deg), "atoms": sorted(side)}
    return done


def ligand(out_dir, code: str = "AIX", atom: str = "C15",
           invert: tuple = ("C4",), reflect: dict | None = None,
           turn: dict | None = None) -> dict:
    """The covalent fixture with each centre in `invert` inverted.

    The substituent reflected at each centre is its smallest heavy branch
    that carries no linked atom, unless `reflect` names it
    (`{centre: neighbour}`); the plane is that of the centre and its two
    other heavy neighbours. `turn` (`{"P-Q": degrees}`) then turns the
    group on Q's side of each named bond about it, in the model only.
    """
    from depverdict.geometry import library
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st, names = make_covalent_fixture.build(code, atom)
    truth = _write(st, out / "ligand_truth.cif")
    sf = _sf(st, out, "ligand_truth", d_min=2.2)
    cc = library.restraints([code])[code]
    heavy = {a.id for a in cc.atoms if not a.el.is_hydrogen}
    bonded = {n: set() for n in heavy}
    for b in cc.rt.bonds:
        x, y = b.id1.atom, b.id2.atom
        if x in heavy and y in heavy:
            bonded[x].add(y)
            bonded[y].add(x)
    lig = st[0][names["ligand"][0]][str(names["ligand"][1])][0]
    pos = {a.name: a for a in lig}
    moved_by = {}
    for c in invert:
        nb = sorted(bonded[c])
        if len(nb) != 3:
            raise LookupError(f"{code} {c} has {len(nb)} heavy neighbours; "
                              f"the fixture inverts a centre with three")
        pick = (reflect or {}).get(c)
        if pick is None:
            br = [(len(_branch(lig, c, n, bonded)), n) for n in nb
                  if atom not in _branch(lig, c, n, bonded)]
            pick = min(br)[1]
        others = [x for x in nb if x != pick]
        a, b, d = (_np(pos[x].pos) for x in (c, *others))
        moving = _branch(lig, c, pick, bonded)
        for x in moving:
            pos[x].pos = gemmi.Position(*_reflect(_np(pos[x].pos), a, b, d))
        moved_by[c] = sorted(moving)
    turned = _turn(lig, bonded, turn)
    model = _write(st, out / "ligand_inverted.cif")
    return {"model": model, "truth": truth, "sf": sf, **names,
            "inverted": list(invert), "reflected": moved_by,
            "turned": turned}


def free(out_dir, code: str = "SKM", invert: tuple = ("C6",),
         turn: dict | None = None) -> dict:
    """A component with no link, beside the invented chain: the
    library's ideal coordinates, turned and placed at the position on a
    shell around the chain that leaves it furthest from every atom,
    symmetry mates included. The reflections come from that model; the
    model handed back has each centre in `invert` inverted (its smallest
    heavy branch reflected) and each bond in `turn` turned."""
    from depverdict.geometry import library
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ml = library.monomer_lib([code])
    if code not in library.loaded_components(ml):
        raise LookupError(f"the monomer library here defines no {code}")
    cc = ml.monomers[code]
    heavy = [a for a in cc.atoms if not a.el.is_hydrogen]
    xyz = {a.id: _np(a.xyz) for a in heavy}
    cen = np.mean(list(xyz.values()), axis=0)
    st = make_synthetic.build(n_chains=1)
    st.setup_cell_images()
    ns = gemmi.NeighborSearch(st[0], st.cell, 6).populate()
    chain_xyz = np.array([a.pos.tolist() for r in st[0]["A"] for a in r])
    mid = chain_xyz.mean(0)
    rng = random.Random(20261129)
    best = None
    for _ in range(400):
        v = np.array([rng.gauss(0, 1) for _k in range(3)])
        v /= np.linalg.norm(v)
        anchor = chain_xyz[rng.randrange(len(chain_xyz))]
        c = anchor + 6.0 * v
        ax = np.array([rng.gauss(0, 1) for _k in range(3)])
        R = _about(ax, rng.uniform(0, 2 * math.pi))
        placed = {n: c + R @ (p - cen) for n, p in xyz.items()}
        clear = min(min((m.to_cra(st[0]).atom.pos.dist(gemmi.Position(*p))
                         for m in ns.find_atoms(gemmi.Position(*p), "\0",
                                                radius=6.0)), default=6.0)
                    for p in placed.values())
        near = float(np.min(np.linalg.norm(chain_xyz - c, axis=1)))
        if near < 4.0 or near > 7.0:
            continue
        if best is None or clear > best[0]:
            best = (clear, placed)
    if best is None or best[0] < 3.2:
        raise LookupError("no clear position beside the chain")
    lres = gemmi.Residue()
    lres.name, lres.seqid, lres.het_flag = code, gemmi.SeqId(1, " "), "H"
    for a0 in heavy:
        a = gemmi.Atom()
        a.name, a.element = a0.id, a0.el
        a.pos = gemmi.Position(*best[1][a0.id])
        a.occ, a.b_iso = 1.0, 30.0
        lres.add_atom(a)
    lch = gemmi.Chain("B")
    lch.add_residue(lres)
    st[0].add_chain(lch)
    st.setup_entities()
    truth = _write(st, out / "free_truth.cif")
    sf = _sf(st, out, "free_truth", d_min=2.2)
    names_heavy = {a.id for a in heavy}
    bonded = {n: set() for n in names_heavy}
    for b in cc.rt.bonds:
        x, y = b.id1.atom, b.id2.atom
        if x in names_heavy and y in names_heavy:
            bonded[x].add(y)
            bonded[y].add(x)
    lig = st[0]["B"][0]
    pos = {a.name: a for a in lig}
    for c in invert:
        nb = sorted(bonded[c])
        br = [(len(_branch(lig, c, n, bonded)), n) for n in nb]
        pick = min(br)[1]
        others = [x for x in nb if x != pick]
        a, b, d = (_np(pos[x].pos) for x in (c, *others[:2]))
        for x in _branch(lig, c, pick, bonded):
            pos[x].pos = gemmi.Position(*_reflect(_np(pos[x].pos), a, b, d))
    turned = _turn(lig, bonded, turn)
    model = _write(st, out / "free_inverted.cif")
    return {"model": model, "truth": truth, "sf": sf, "code": code,
            "ligand": ("B", 1), "inverted": list(invert), "turned": turned,
            "closest_other_contact_A": round(best[0], 2)}


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) >= 2 and args[1] == "residue":
        print(residue(args[0], *(args[2:3] or ["VAL"]),
                      *([int(args[3])] if len(args) > 3 else [])))
    elif len(args) >= 2 and args[1] == "ligand":
        print(ligand(args[0], *(args[2:4] or []),
                     **({"invert": tuple(args[4:])} if len(args) > 4 else {})))
    else:
        print(__doc__)
