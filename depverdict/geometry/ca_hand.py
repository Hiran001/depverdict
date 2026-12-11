# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A standard residue's C-alpha modelled with the D hand: measured on every
residue, and corrected where it is.

The hand at CA is the sign of the chiral volume over the three atoms the
monomer library's `_chem_comp_chir` row names for that code (N, C and CB),
against the sign that row declares: positive for every standard L amino
acid, negative for a D code such as DSN or DAL. `measure` reads it for
every residue of `STANDARD_L` and returns the ones whose sign is the
opposite of the declared one.

The instrument is calibrated before it is read. For each code measured,
the same volume over the library's own ideal coordinates must carry the
declared sign and over their mirror image the opposite one, so the
measurement can fail; a code whose calibration fails is not measured.
The record also carries the model's own population: how many residues of
each code read the declared sign.

`fix_ca_hand` corrects one residue whose CA reads the D hand:

  1. HA and every side-chain atom are reflected through the plane of N,
     CA and C, which puts CB on the L side without changing a bond length
     or angle at CA. That is one candidate. A reflection also inverts any
     centre of the side chain itself, so where the library declares one
     (THR CB, ILE CB) the reflected side chain is not offered; where the
     library declares a centre that carries no hand but a naming
     convention (VAL CB, LEU CG), the two names are exchanged where the
     reflection reversed the convention.
  2. The side chain is also built from the library's ideal coordinates
     superposed on N, CA and C, which is L at every centre, and turned
     rigidly to each mode of the rotamer table (`set_chis`).
  3. The map chooses among the candidates, by the mean sigma over the
     heavy side-chain atoms of an omit difference map computed from the
     model with those atoms taken out (`maps_from_model`), so a candidate
     is not scored on density the D side chain put into the phases; where
     that cannot be computed, the current 2mFo-DFc, and the record says
     which. A candidate with a contact past `fix.CLASH` is ranked after
     every candidate without one. Every candidate carries the declared
     hand at CA and at every other centre the library declares, which is
     asserted before it is scored.
  4. The moved atoms are written as row edits of `_atom_site` through the
     shared coordinate writer, and the model is refined LOCALLY
     (`refine.local.neighbourhood`, through `refine.refmac.run`): the
     residue, its sequence neighbours and the residues in contact with
     it are refined, the rest held. Coordinates only: every atom's
     isotropic residual B and occupancy and the TLS tensors are held
     (`refmac.run(positions_only=True)`); in a TLS model a moved atom's
     written B follows the group to its new position.

The map chooses among candidates that all carry the L hand. It does not
decide the hand: the residue's code does. The density at the side chain,
as modelled, as corrected, and with the corrected side chain translated
`CONTROL_SHIFT_A` away, is the map the candidate was chosen on, under
`density`. The density REPORTED is the refined omit reading at each
side-chain atom's original and corrected position
(`refine.local.refined_omit_reading`, under `density_refined_omit`), with
the paired baseline beside it. Neither reading decides anything.

What is kept is decided by the cycle's judge (criteria version 10): the
refined model must read the declared hand at CA, and against the paired
baseline, measured by the judge as the paired twin, R-free must not be
worse beyond the pair's interval, clashscore not higher by more than 1.0
and the clash contacts at the atoms the correction moved (`moved_atoms`
in the record) at most 2 more, with the twin against the cycle's input
meeting the same two bars on R-free and clashscore.

Never for a residue declared D: a D code is corrected toward nothing, and
its hand is the one its code declares. Glycine has no centre at CA.

Never for a residue whose side chain carries a declared bond to another
residue (`_struct_conn` of type covale, disulf or metalc: an acylated
serine, a cysteine in a disulfide or an adduct, a histidine at a metal).
The correction moves every side-chain atom, so it would move the bonded
atom away from its partner while the record still declares the bond, and
nothing in the cycle's judge reads a bond. `measure` names those atoms on
each row (`linked_atoms`), with whether the residue carries alternate
conformations (`altlocs`), so a caller can see before proposing that the
correction would refuse.

ON NOTHING: a residue whose CA already reads the declared hand, a D code
and glycine raise `fix.NothingProposed`, which a cycle records as declined
on the evidence. Without the monomer library or REFMAC,
`HandCorrectionCouldNotRun` is raised before anything is written. Where
the model declares a covalent link and refmacat or AceDRG is absent, that
is found when the refinement starts: the corrected model is then already
in the operation's own directory, nothing is offered as a result (`output`
is None), and the same exception is raised.

Not established here: that the main chain is right. A wrong-handed CA can
be the signature of a misplaced main chain, which no side-chain rebuild
corrects; the density reading and the refined model's Ramachandran class
are what bear on that, and both are reported, not acted on.
"""
from __future__ import annotations

import json
import pathlib

#: The standard L amino acids with a centre at CA. A code outside this set
#: is not measured or corrected here, whatever its library entry says,
#: so a D code (DSN, DAL, DVA ...) cannot enter by an `is_amino_acid` test.
STANDARD_L = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "HIS", "ILE", "LEU",
    "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"})

#: Main-chain atoms, which the correction holds.
MAIN_CHAIN = frozenset({"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3",
                        "HN", "D", "D1", "D2", "D3"})

#: Rotamer-table modes tried on the library-built side chain.
TOP_MODES = 12

#: How far the corrected side chain is translated for the density control.
CONTROL_SHIFT_A = 3.0

#: The `_struct_conn` types that declare a bond a refinement restrains: a
#: side-chain atom named in one of them is not moved here.
BOND_TYPES = ("Covale", "Disulf", "MetalC")


class HandCorrectionCouldNotRun(RuntimeError):
    """A tool the correction needs is absent. Nothing is offered as a
    result, and the record's `output` is None."""
    #: A tool or input this correction needs is absent here, which holds
    #: at every site of the model, so the correction is closed for the
    #: rest of the run and the run continues (`depverdict.refusal`).
    scope = "ROUTE"

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = record or {}


class HandNotCorrectable(ValueError):
    """The correction cannot be carried out as asked. Nothing is offered
    as a result."""
    #: A property of this site stops the correction, and it says nothing
    #: about any other site (`depverdict.refusal`).
    scope = "SITE"

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = record or {}


def _vol(c, a1, a2, a3) -> float:
    return (a1 - c).dot((a2 - c).cross(a3 - c))


def declared(code: str) -> dict:
    """The library's declaration at CA for `code`, calibrated.

    Returns `sign` (+1 or -1), `over` (the three atoms), `ideal_volume`
    and `mirror_volume` over the library's ideal coordinates, and
    `calibrated`: the ideal reads the declared sign and its mirror the
    other. `sign` None with `why` where the library declares no single
    hand at CA.
    """
    import gemmi
    from . import library as _lib
    code = str(code).strip().upper()
    got = _lib.restraints([code]).get(code)
    if got is None:
        return {"code": code, "sign": None,
                "why": f"the monomer library here defines no {code}"}
    chir = next((c for c in got.rt.chirs if c.id_ctr.atom == "CA"), None)
    if chir is None:
        return {"code": code, "sign": None,
                "why": f"the library declares no centre at the CA of {code}"}
    if chir.sign == gemmi.ChiralityType.Positive:
        sign = 1
    elif chir.sign == gemmi.ChiralityType.Negative:
        sign = -1
    else:
        return {"code": code, "sign": None,
                "why": f"the library declares no single hand at the CA of "
                       f"{code}"}
    over = (chir.id1.atom, chir.id2.atom, chir.id3.atom)
    xyz = {a.id: a.xyz for a in got.atoms}
    out = {"code": code, "sign": sign, "over": list(over),
           "declares": "positive" if sign > 0 else "negative"}
    if not all(n in xyz for n in ("CA",) + over):
        out.update(calibrated=False, why=(
            f"the library's {code} carries no ideal coordinates for "
            f"{', '.join(n for n in ('CA',) + over if n not in xyz)}"))
        return out
    v = _vol(xyz["CA"], *(xyz[n] for n in over))
    mirror = {n: gemmi.Position(-p.x, p.y, p.z) for n, p in xyz.items()}
    vm = _vol(mirror["CA"], *(mirror[n] for n in over))
    ok = (v > 0) == (sign > 0) and (vm > 0) != (sign > 0)
    out.update(ideal_volume=round(v, 3), mirror_volume=round(vm, 3),
               calibrated=bool(ok))
    if not ok:
        out["why"] = (f"over the library's own ideal {code} the volume is "
                      f"{v:+.3f} and over its mirror {vm:+.3f}, which does "
                      f"not reproduce the declared sign, so this instrument "
                      f"cannot read {code}")
    return out


def _residue_volume(res, over) -> tuple:
    names = ("CA",) + tuple(over)
    at = {}
    for n in names:
        a = [x for x in res if x.name == n]
        if len(a) != 1:
            return None, (f"{n} is {'absent' if not a else 'modelled more than once'}"
                          f" at {res.name} {res.seqid.num}")
        at[n] = a[0].pos
    return _vol(at["CA"], *(at[n] for n in over)), None


def side_chain_bonds(st) -> dict:
    """(chain, seqid, icode) -> the side-chain atom names of that residue
    that a `_struct_conn` record of a type in `BOND_TYPES` joins to
    another residue, each with its partner and the record's type."""
    import gemmi
    types = {getattr(gemmi.ConnectionType, t) for t in BOND_TYPES}
    out: dict = {}
    for con in st.connections:
        if con.type not in types:
            continue
        for here, there in ((con.partner1, con.partner2),
                            (con.partner2, con.partner1)):
            key = (here.chain_name, here.res_id.seqid.num,
                   (here.res_id.seqid.icode or " ").strip())
            other = (there.chain_name, there.res_id.seqid.num,
                     (there.res_id.seqid.icode or " ").strip())
            if key == other or here.atom_name in MAIN_CHAIN:
                continue
            out.setdefault(key, []).append({
                "atom": here.atom_name,
                "partner": (f"{there.chain_name}/{there.res_id.name}"
                            f"{there.res_id.seqid.num}/{there.atom_name}"),
                "type": str(con.type).rsplit(".", 1)[-1].lower()})
    return out


def _has_altlocs(res) -> bool:
    return any(a.altloc not in ("\x00", " ", "") for a in res)


def measure(model: str) -> dict:
    """The hand at CA of every residue of `STANDARD_L`.

    Returns `rows` for the residues whose volume has the sign opposite to
    the declared one (`where`, `resname`, `volume_A3`, `declares`,
    `altlocs`, and `linked_atoms`: the side-chain atoms a declared bond
    joins to another residue, which the correction would move),
    `calibration` per code, `population` per code (measured, agreeing),
    `not_measured` with each reason, `n_measured` and `n_inverted`.
    Raises `library.LibraryUnavailable` where no library can be read.
    """
    import gemmi
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    bonds = side_chain_bonds(st)
    cal, pop, rows, skipped = {}, {}, [], []
    for ch in st[0]:
        for r in ch:
            code = r.name.strip().upper()
            if code not in STANDARD_L or r.entity_type != gemmi.EntityType.Polymer:
                continue
            if code not in cal:
                cal[code] = declared(code)
            d = cal[code]
            where = f"{ch.name}/{r.seqid.num}{(r.seqid.icode or '').strip()}"
            if d.get("sign") is None or not d.get("calibrated"):
                skipped.append({"where": where, "why": d.get("why")})
                continue
            v, why = _residue_volume(r, d["over"])
            if v is None:
                skipped.append({"where": where, "why": why})
                continue
            p = pop.setdefault(code, {"measured": 0, "declared_sign": 0})
            p["measured"] += 1
            if (v > 0) == (d["sign"] > 0) and v != 0:
                p["declared_sign"] += 1
            else:
                icode = (r.seqid.icode or "").strip()
                rows.append({"where": where, "chain": ch.name,
                             "seqid": r.seqid.num,
                             "icode": icode,
                             "resname": code, "volume_A3": round(v, 3),
                             "declares": d["declares"],
                             "over": d["over"],
                             "altlocs": _has_altlocs(r),
                             "linked_atoms": sorted({
                                 b["atom"] for b in bonds.get(
                                     (ch.name, r.seqid.num, icode), [])})})
    n = sum(p["measured"] for p in pop.values())
    return {"rows": rows, "n_measured": n, "n_inverted": len(rows),
            "calibration": cal, "population": pop,
            "not_measured": skipped[:50],
            "n_not_measured": len(skipped),
            "measured_by": (
                "depverdict.geometry.ca_hand.measure: the signed chiral volume "
                "at CA over the atoms the monomer library's chiral row "
                "names, against the sign that row declares, for every "
                "standard L residue; calibrated per code on the library's "
                "ideal coordinates and their mirror image")}


def _reflect(p, n, ca, c):
    import gemmi
    nrm = (n - ca).cross(c - ca)
    nrm = nrm * (1.0 / nrm.length())
    d = (p - ca).dot(nrm)
    return gemmi.Position(p.x - 2 * d * nrm.x, p.y - 2 * d * nrm.y,
                          p.z - 2 * d * nrm.z)


def _kabsch(P, Q):
    import numpy as np
    pc, qc = P.mean(0), Q.mean(0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, dd]) @ U.T
    return R, qc - R @ pc


def _centres_agree(res, rt) -> list:
    """Declared side-chain centres (other than CA) whose sign disagrees."""
    import gemmi
    at = {a.name: a.pos for a in res}
    bad = []
    for ch in rt.rt.chirs:
        if ch.id_ctr.atom == "CA" or ch.sign not in (
                gemmi.ChiralityType.Positive, gemmi.ChiralityType.Negative):
            continue
        names = (ch.id_ctr.atom, ch.id1.atom, ch.id2.atom, ch.id3.atom)
        if not all(n in at for n in names):
            continue
        v = _vol(*(at[n] for n in names))
        if (v > 0) != (ch.sign == gemmi.ChiralityType.Positive):
            bad.append(ch.id_ctr.atom)
    return bad


def _naming_swaps(res, rt) -> list:
    """For a library centre declared `both`, the pair of names to exchange
    where the model's naming sense is the reverse of the ideal's."""
    import gemmi
    at = {a.name: a.pos for a in res}
    ideal = {a.id: a.xyz for a in rt.atoms}
    out = []
    for ch in rt.rt.chirs:
        if ch.sign != gemmi.ChiralityType.Both:
            continue
        names = (ch.id_ctr.atom, ch.id1.atom, ch.id2.atom, ch.id3.atom)
        if not all(n in at and n in ideal for n in names):
            continue
        vm = _vol(*(at[n] for n in names))
        vi = _vol(*(ideal[n] for n in names))
        if (vm > 0) != (vi > 0):
            out.append((ch.id2.atom, ch.id3.atom))
    return out


def set_chis(res, rt, code: str, chis: list) -> bool:
    """Turn the side chain to `chis`, rigidly about each torsion's bond,
    outward. False where a torsion is not defined here (an atom absent,
    or a bond in a ring). The contacts a conformation makes are not a
    reason to refuse it here: candidates are ranked on them afterwards."""
    import math
    import gemmi
    import numpy as np
    from . import fix as _fix
    from . import rotamer_lib
    defs = rotamer_lib.CHI_ATOMS.get(code) or []
    graph = _fix.bond_graph(rt)
    at = {a.name: a for a in res}
    present = set(at)
    for names, target in zip(defs, chis):
        if target is None:
            continue
        if any(n not in at for n in names):
            return False
        frag = _fix.fragment_beyond(graph, names[1], names[2], present)
        if not frag:
            return False
        p = [at[n].pos for n in names]
        now = math.degrees(gemmi.calculate_dihedral(*p))
        ang = math.radians(float(target) - now)
        b, c = (np.array(at[n].pos.tolist()) for n in names[1:3])
        axis = (c - b) / np.linalg.norm(c - b)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k
        for n in frag:
            x = np.array(at[n].pos.tolist())
            at[n].pos = gemmi.Position(*(c + R @ (x - c)))
    return True


def _hydrogens_of(rt, heavy: str) -> list:
    out = []
    for b in rt.rt.bonds:
        a1, a2 = b.id1.atom, b.id2.atom
        for x, y in ((a1, a2), (a2, a1)):
            if x == heavy and y.startswith("H"):
                out.append(y)
    return sorted(out)


def fix_ca_hand(model: str, maps: str, mtz: str, out_dir: str,
                chain: str, seqid: int, *, libin: str = "",
                keywords: list | None = None, observation: str = "",
                ncyc: int | None = None, refine: bool = True,
                hold_ligands: bool = True, local: bool = True,
                molprobity_copy: dict | None = None) -> dict:
    """Correct the CA of chain/seqid where it reads the D hand, and refine.

    `maps` carries the current map coefficients (2mFo-DFc chooses among
    the candidates), `mtz` the observations the refinement uses. The
    record names the refined model as `output`, the corrected model
    before refinement as `corrected_before_refinement`, the site under
    `corrects_toward`, and the density reading under `density`.

    The refinement is LOCAL (`refine.local.neighbourhood`): the residue,
    its sequence neighbours and every residue in contact with it are
    refined, every other residue is held and returned to its input
    coordinates, and every ligand and ion, and any residue linked to one,
    is held as well (`hold_ligands`), as in the protein phase. So the
    R-free and clashscore the cycle is judged on measure the correction
    and its neighbourhood, not a refinement of the whole model. It
    refines coordinates only (`refmac.run(positions_only=True)`): every
    atom's isotropic residual B and occupancy and the TLS tensors are
    held, as the program's log and the written model are checked to
    show; in a TLS model a moved atom's written B follows the group to
    its new position, and the overall scale and bulk solvent refine. B
    factors and TLS are refined by the whole-model refinement
    (`refine.refmac`), which the loop proposes once more after the last
    kept hand correction. `local=False` refines the whole model's
    coordinates, for a caller that asks for it.

    The same refinement is run on the input without the correction (the
    paired baseline, `refine.local.paired_baseline`), and reported under
    `paired_baseline` with its R factors and the shift of the atoms far
    from the residue in each. The density reported for the correction is
    the refined omit reading (`refine.local.refined_omit_reading`, under
    `density_refined_omit`) at each side-chain atom's original and
    corrected position. The decision loop measures the paired baseline's
    written model as the correction's paired twin, which the judge
    compares the correction with (criteria version 10); the density
    decides nothing.
    """
    import gemmi
    import numpy as np
    from ..diagnose import density as _D
    from ..safety import ReadOnlyGuard, safe_destination
    from . import fix as _fix
    from . import library as _lib
    from . import rotamer_lib
    seqid = int(seqid)
    guard = ReadOnlyGuard()
    m_in = guard.register(model)
    guard.register(maps)
    guard.register(mtz)
    if libin:
        guard.register(libin)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"model": str(model), "chain": chain, "seqid": seqid,
                 "maps": str(maps), "output": None,
                 "what_this_is": (
                     "a standard residue whose CA was modelled with the D "
                     "hand, corrected to L and refined. The residue's code "
                     "decides the hand; the map chooses among side chains "
                     "that all carry it")}
    try:
        _lib.chosen()
    except Exception as exc:                                  # noqa: BLE001
        raise HandCorrectionCouldNotRun(
            f"COULD NOT RUN: the monomer library, which declares the hand, "
            f"is not readable here ({type(exc).__name__}: {exc}). Nothing "
            f"was written, and this is not a result.", rec) from exc
    if refine:
        from ..refine import refmac as _refmac_probe
        try:
            _refmac_probe.find_refmac()
        except _refmac_probe.RefmacNotFound as exc:
            raise HandCorrectionCouldNotRun(
                f"COULD NOT RUN: the refinement program is absent here, so "
                f"no corrected model could be refined: {exc}. Nothing was "
                f"written, and this is not a result.", rec) from exc

    st = gemmi.read_structure(str(m_in))
    st.setup_entities()
    st.setup_cell_images()
    res = next((r for ch in st[0] if ch.name == chain for r in ch
                if r.seqid.num == seqid), None)
    if res is None:
        raise HandNotCorrectable(f"the model has no residue {chain}/{seqid}. "
                                 f"Nothing was written.", rec)
    code = res.name.strip().upper()
    rec["code"] = code
    rec["corrects_toward"] = [{"chain": chain, "seqid": seqid,
                               "kind": "residue", "code": code}]
    d = declared(code)
    rec["declared"] = d
    if d.get("sign") is not None and d["sign"] < 0:
        raise _fix.NothingProposed(
            f"{chain}/{seqid} is {code}, which its library entry declares D "
            f"at CA. A residue declared D is never corrected toward L.",
            {**rec, "state": "nothing_proposed"})
    if code == "GLY":
        raise _fix.NothingProposed(
            f"{chain}/{seqid} is GLY, which has no centre at CA.",
            {**rec, "state": "nothing_proposed"})
    if code not in STANDARD_L:
        raise HandNotCorrectable(
            f"{chain}/{seqid} is {code}, which is not a standard L residue, "
            f"so no hand at CA is corrected toward. Nothing was written.",
            rec)
    if d.get("sign") is None or not d.get("calibrated"):
        raise HandCorrectionCouldNotRun(
            f"COULD NOT RUN: the hand at CA of {code} cannot be read here: "
            f"{d.get('why')}. Nothing was written.", rec)
    if any(a.altloc not in ("\x00", " ", "") for a in res):
        raise HandNotCorrectable(
            f"{chain}/{seqid} carries alternate conformations, and a "
            f"correction of one conformer is not asked for here. Nothing was "
            f"written.", rec)
    _bonded = side_chain_bonds(st).get(
        (chain, seqid, (res.seqid.icode or " ").strip()), [])
    if _bonded:
        rec["side_chain_bonds"] = _bonded
        raise HandNotCorrectable(
            f"{chain}/{seqid} {code} carries a declared bond from its side "
            f"chain ("
            + ", ".join(f"{b['atom']} to {b['partner']}, {b['type']}"
                        for b in _bonded)
            + "), and correcting the hand at CA moves every side-chain "
              "atom, which would move the bonded atom off its partner while "
              "the record still declares the bond. Nothing was written.",
            rec)
    v0, why = _residue_volume(res, d["over"])
    if v0 is None:
        raise HandNotCorrectable(f"{why}. Nothing was written.", rec)
    rec["volume_before_A3"] = round(v0, 3)
    if (v0 > 0) == (d["sign"] > 0) and v0 != 0:
        raise _fix.NothingProposed(
            f"{chain}/{seqid} {code} reads the declared hand at CA "
            f"(volume {v0:+.3f} A^3), so there is nothing to correct.",
            {**rec, "state": "nothing_proposed"})

    rt = _lib.restraints([code])[code]
    maps_obj = _D.Maps(str(maps))
    maps_obj.assert_matches_model(st, model_path=str(m_in))
    at = {a.name: a for a in res}
    N, CA, C = at["N"].pos, at["CA"].pos, at["C"].pos
    side = [a for a in res if a.name not in MAIN_CHAIN]
    original = {a.name: gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
                for a in side}

    def snapshot():
        return {a.name: gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
                for a in side}

    def restore(s):
        for a in side:
            a.pos = gemmi.Position(s[a.name].x, s[a.name].y, s[a.name].z)

    heavy_side = [a for a in side if not a.element.is_hydrogen]
    omit, map_used, map_why = omit_difference_map(
        st, {(chain, seqid, a.name) for a in side}, mtz, out,
        observation=observation, fallback=str(maps), model_path=str(m_in))
    rec["scored_on"] = {"map": map_used, "what": map_why}

    def weakest():
        """(mean, weakest value, weakest atom) over the heavy side-chain
        atoms, on the scoring map: the difference map where it is the
        omit map, 2mFo-DFc otherwise."""
        vals = []
        for a in heavy_side:
            b, dd = omit.at(a.pos)
            v = dd if map_used == "omit" else b
            if v is None:
                return None, None, None
            vals.append((float(v), a.name))
        if not vals:
            return None, None, None
        lo = min(vals)
        return (round(sum(v for v, _ in vals) / len(vals), 3),
                round(lo[0], 3), lo[1])

    sep = _fix.bond_separations(rt.rt)

    def clash_pairs():
        ov = _fix._overlaps(st, side, res, ns=None, chain_name=chain,
                            within_residue=True, bond_separation=sep)
        return sorted(k for k, v in ov.items() if v > _fix.CLASH)

    as_modelled = weakest()
    cands = []

    def take(label, extra=None):
        v, _w = _residue_volume(res, d["over"])
        if v is None or (v > 0) != (d["sign"] > 0):
            return
        bad = _centres_agree(res, rt)
        if bad:
            return
        # A centre the library declares `both` carries a naming convention
        # rather than a hand. A candidate named the other way round from
        # the library (VAL CG1 and CG2 exchanged) is not offered.
        if _naming_swaps(res, rt):
            return
        mean, sig, atom = weakest()
        cands.append({"candidate": label, "mean_sigma": mean,
                      "weakest_sigma": sig,
                      "weakest_atom": atom, "clash_pairs": len(clash_pairs()),
                      "volume_A3": round(v, 3), **(extra or {}),
                      "_pos": snapshot()})

    # 1. the reflection through N-CA-C
    for a in side:
        a.pos = _reflect(a.pos, N, CA, C)
    swaps = _naming_swaps(res, rt)
    for x, y in swaps:
        ax, ay = at.get(x), at.get(y)
        if ax is None or ay is None:
            continue
        ax.pos, ay.pos = (gemmi.Position(ay.pos.x, ay.pos.y, ay.pos.z),
                          gemmi.Position(ax.pos.x, ax.pos.y, ax.pos.z))
        hx, hy = _hydrogens_of(rt, x), _hydrogens_of(rt, y)
        for p, q in zip(hx, hy):
            if p in at and q in at:
                at[p].pos, at[q].pos = (
                    gemmi.Position(at[q].pos.x, at[q].pos.y, at[q].pos.z),
                    gemmi.Position(at[p].pos.x, at[p].pos.y, at[p].pos.z))
    reflected_centres = _centres_agree(res, rt)
    rec["reflection"] = {"names_exchanged": [list(s) for s in swaps],
                         "side_chain_centres_inverted": reflected_centres}
    take("reflected", {"chis": None})

    # 2. built from the library's ideal coordinates, at each rotamer mode
    ideal = {a.id: a.xyz for a in rt.atoms}
    if all(n in ideal for n in ("N", "CA", "C")) and \
            all(a.name in ideal for a in side):
        P = np.array([[ideal[n].x, ideal[n].y, ideal[n].z]
                      for n in ("N", "CA", "C")])
        Q = np.array([[p.x, p.y, p.z] for p in (N, CA, C)])
        R, t = _kabsch(P, Q)
        for a in side:
            x = R @ np.array([ideal[a.name].x, ideal[a.name].y,
                              ideal[a.name].z]) + t
            a.pos = gemmi.Position(*[float(v) for v in x])
        built = snapshot()
        nchi = rotamer_lib.n_chi(code)
        modes = []
        if nchi:
            try:
                modes = rotamer_lib.table(code).modes(top=TOP_MODES)
            except Exception as exc:                          # noqa: BLE001
                rec["rotamer_table"] = f"{type(exc).__name__}: {exc}"
        take("library_ideal", {"chis": None})
        for mode in modes:
            restore(built)
            target = list(mode["chis"])[:nchi]
            if not set_chis(res, rt.rt, code, target):
                continue
            take("library_rotamer", {"chis": [round(x, 1) for x in target],
                                     "percent_of_max":
                                         mode.get("percent_of_max")})
    else:
        rec["library_build"] = (
            "not attempted: the library's ideal coordinates do not name "
            "every side-chain atom the model carries")
    restore(original)
    if not cands:
        raise HandNotCorrectable(
            f"no candidate side chain for {chain}/{seqid} {code} carried the "
            f"declared hand at every centre. Nothing was written.", rec)
    cands.sort(key=lambda c: (c["clash_pairs"] > 0,
                              -(c["mean_sigma"]
                                if c["mean_sigma"] is not None
                                else -1e9), c["clash_pairs"],
                              c["candidate"] != "reflected"))
    chosen = cands[0]
    restore(chosen["_pos"])
    shifted = {k: gemmi.Position(p.x + CONTROL_SHIFT_A, p.y, p.z)
               for k, p in chosen["_pos"].items()}
    restore(shifted)
    control = weakest()
    restore(chosen["_pos"])
    rec["candidates"] = [{k: v for k, v in c.items() if k != "_pos"}
                         for c in cands]
    rec["chosen"] = {k: v for k, v in chosen.items() if k != "_pos"}

    def _per_atom(pos):
        vals = {}
        for a in heavy_side:
            b, dd = omit.at(pos[a.name])
            v = dd if map_used == "omit" else b
            vals[a.name] = None if v is None else round(float(v), 3)
        return vals
    _was, _now = _per_atom(original), _per_atom(chosen["_pos"])
    rec["density"] = {
        "map": f"{map_used}: {map_why}; sigma, mean over the heavy "
               f"side-chain atoms",
        "as_modelled": as_modelled[0],
        "corrected": chosen["mean_sigma"],
        "corrected_translated_control": control[0],
        "per_atom": {n: {"as_modelled": _was[n], "corrected": _now[n]}
                     for n in _was},
        "control_shift_A": CONTROL_SHIFT_A,
        "decides": False,
        "why": ("the residue's code decides the hand. The map chose among "
                "side chains that all carry it, and this reading is "
                "reported and never a reason to keep or roll back")}

    doc = gemmi.cif.read(str(m_in))
    block = next((bk for bk in doc if bk.find_values("_atom_site.id")), None)
    if block is None:
        raise HandNotCorrectable(
            f"{model} carries no _atom_site loop; the correction edits "
            f"mmCIF rows. Nothing was written.", rec)
    cats_before = set(block.get_mmcif_category_names())
    num = str(getattr(st[0], "num", 1) or 1)
    moved_keys = {((num, chain, seqid, (res.seqid.icode or "").strip(), code,
                    a.name, ""), a) for a in side
                  if a.pos.dist(original[a.name]) > 1e-4}
    _fix._write_positions_into_document(block, st, moved_keys)
    lost = sorted(cats_before - set(block.get_mmcif_category_names()))
    if lost:
        raise RuntimeError(f"the edit would have dropped {', '.join(lost)}. "
                           f"Nothing was written.")
    (out / "corrected").mkdir(exist_ok=True)
    corrected = safe_destination(out / "corrected",
                                 pathlib.Path(str(m_in)).stem
                                 + "_ca_hand.cif", guard)
    doc.write_file(str(corrected))
    rec["corrected_before_refinement"] = str(corrected)
    rec["atoms_moved"] = len(moved_keys)
    # The atoms the correction moved, by name, for the judge's count of
    # the contacts at them (`refine.cycle.local_contacts`): every atom
    # outside the main chain is reflected or rebuilt, and the hydrogens
    # the monomer library defines outside the main chain (HA among them)
    # are placed by MolProbity at the moved positions.
    rec["moved_atoms"] = {
        "chain": chain, "seqid": seqid,
        "icode": (res.seqid.icode or "").strip(), "code": code,
        "atoms": sorted({k[0][5] for k in moved_keys} | {
            a.id for a in rt.atoms
            if a.is_hydrogen() and a.id not in MAIN_CHAIN}),
        "what_this_is": (
            "the atoms of the residue outside the main chain, which the "
            "correction reflects or rebuilds, with the hydrogens the "
            "monomer library defines on them")}
    back = gemmi.read_structure(str(corrected))
    rb = next(r for ch in back[0] if ch.name == chain for r in ch
              if r.seqid.num == seqid)
    vb, _w = _residue_volume(rb, d["over"])
    rec["volume_corrected_A3"] = None if vb is None else round(vb, 3)
    if vb is None or (vb > 0) != (d["sign"] > 0) or _centres_agree(rb, rt) \
            or _naming_swaps(rb, rt):
        raise HandNotCorrectable(
            f"the corrected model read back does not carry the declared hand "
            f"at every centre of {chain}/{seqid} {code}, or the library's "
            f"naming at a centre it declares by convention. It is not "
            f"refined or offered.", rec)
    if not refine:
        rec["output"] = str(corrected)
        rec["refinement"] = None
        _write_record(out, rec)
        return rec
    from ..refine import local as _local
    from ..refine import refmac as _refmac
    sites = [(chain, seqid)]
    nb = _local.neighbourhood([str(m_in), str(corrected)], sites) \
        if local else None
    hold = nb["hold"] if nb else None
    try:
        ran = _refmac.run(str(corrected), str(mtz), str(out / "refine"),
                          keywords=keywords, ncyc=ncyc, libin=libin or "",
                          observation=observation or "",
                          hold_ligands=bool(hold_ligands), hold=hold,
                          positions_only=True)
    except _refmac.RefmacNotFound as exc:
        raise HandCorrectionCouldNotRun(
            f"COULD NOT RUN: the corrected model was written but the "
            f"refinement program is absent, so nothing is offered: {exc}",
            rec) from exc
    except _refmac.CovalentLinkNotApplied as exc:
        if getattr(exc, "result", None) is None:
            raise HandCorrectionCouldNotRun(
                f"COULD NOT RUN: the model declares a covalent link that "
                f"could not be refined here, so nothing is offered: {exc}",
                rec) from exc
        raise
    rec["refinement"] = {k: ran.get(k) for k in (
        "xyzout", "log", "ran_as", "covalent_links", "keywords_are",
        "b_model", "held", "positions_only")
        if k in ran}
    rec["refinement"]["hold_ligands"] = bool(hold_ligands)
    rec["refinement"]["local"] = None if nb is None else {
        k: nb[k] for k in ("rule", "radius_A", "n_free", "n_hold", "free")}
    if nb is not None and hold_ligands:
        # Every ligand, ion and residue linked to one is held in a protein
        # refinement, inside the neighbourhood too, so the record lists as
        # free only what the refinement left free.
        from ..refine import anchor as _anchor
        by_lig = {tuple(x) for x in _anchor.ligands_and_linked(
            str(corrected))}
        both = sorted(tuple(x) for x in nb["free"] if tuple(x) in by_lig)
        free_now = [list(x) for x in nb["free"] if tuple(x) not in by_lig]
        rec["refinement"]["local"].update({
            "free": free_now, "n_free": len(free_now),
            "n_hold": nb["n_hold"] + len(both),
            "held_by_hold_ligands": [list(x) for x in both]})
    rec["output"] = ran["xyzout"]
    common = dict(hold=hold, keywords=keywords, ncyc=ncyc,
                  libin=libin or "", observation=observation or "",
                  hold_ligands=bool(hold_ligands), positions_only=True)
    rec["paired_baseline"] = _local.paired_baseline(
        str(m_in), str(mtz), str(out / "paired_baseline"), correction=ran,
        sites=sites, site_models=[str(m_in), str(corrected)],
        molprobity_copy=molprobity_copy, **common)
    rec["density_refined_omit"] = _local.refined_omit_reading(
        str(ran["xyzout"]), str(m_in), str(mtz), str(out / "refined_omit"),
        chain=chain, seqid=seqid,
        atoms=sorted(a.name for a in side if not a.element.is_hydrogen),
        **common)
    _write_record(out, rec)
    return rec


def omit_difference_map(st, remove: set, mtz: str, out, *,
                        observation: str = "", fallback: str | None = None,
                        model_path: str = "") -> tuple:
    """(Maps, which, why): the map the candidates are scored on.

    `omit`: Fo-Fc computed from the model with the atoms in `remove`
    taken out (`maps_from_model.compute`), so a candidate is not scored
    on density its predecessor's own atoms put into the phases. `remove`
    holds `(chain, seqid, atom name)`. Where that cannot be computed (an
    intensity-only file, or a failure), `current`: the coefficients in
    `fallback`, read as 2mFo-DFc, with the reason. Neither decides what
    is kept.
    """
    import gemmi
    from .. import maps_from_model as _mfm
    from ..diagnose import density as _D
    out = pathlib.Path(out)
    try:
        if observation and observation != "amplitude":
            raise RuntimeError(f"the run reads {observation}s, which the "
                               f"omit route does not phase")
        s2 = st.clone()
        for ch in s2[0]:
            for r in ch:
                for i in reversed(range(len(r))):
                    if (ch.name, r.seqid.num, r[i].name) in remove:
                        del r[i]
        s2.setup_entities()
        pm = out / "omit_model.cif"
        s2.make_mmcif_document().write_file(str(pm))
        # An archive structure-factor mmCIF is converted as the refinement
        # converts it, so it is phased here rather than read as no file.
        from ..refine import refmac as _refmac
        obs, _converted = _refmac._ensure_mtz(pathlib.Path(str(mtz)), out)
        got = _mfm.compute(str(pm), str(obs), str(out / "omit_maps.mtz"))
        m = _D.Maps(got["output"])
        m.assert_matches_model(st, model_path=model_path or str(pm))
        return m, "omit", (
            "Fo-Fc phased by the model with the moved atoms removed, "
            "computed without a refinement (maps_from_model)")
    except Exception as exc:                                  # noqa: BLE001
        if not fallback:
            raise
        m = _D.Maps(str(fallback))
        m.assert_matches_model(st, model_path=model_path)
        return m, "current", (
            f"the current 2mFo-DFc, because the omit map could not be "
            f"computed: {type(exc).__name__}: {exc}")


def _write_record(out, rec) -> None:
    p = pathlib.Path(out) / "ca_hand.json"
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    rec["record"] = str(p)
