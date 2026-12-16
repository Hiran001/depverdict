# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Restart a TLS refinement from the model as it is deposited.

THE SITUATION. A model refined with TLS groups and one isotropic residual B per
atom is normally written out with the TLS contribution ADDED: the B column
holds the total and every atom in a group carries an anisotropic record equal
to `U_TLS + U_residual`. That file is what an archive wants and it is not what
REFMAC can refine from. Refining it with `refi bref ISOT` drops the anisotropic
description, `refi bref MIXED` refines six parameters per atom where the
original refined one, and switching TLS refinement on over the total B column
counts the contribution twice.

WHAT THIS DOES. It recovers the residual by arithmetic and hands REFMAC the two
things the original refinement had: one isotropic residual B per atom, and the
stated groups, origins and tensors in a TLSIN file.

THE CHECK THE RECOVERY RESTS ON, which is definitional and cannot pass by
chance. For every atom in a group

    D = U_aniso(file) - U_TLS(position; T, L, S, origin)

must be a multiple of the identity to the precision the file prints. That is
five constraints per atom. Where it holds, the file is TLS plus an isotropic
residual with the contribution added, whatever its header says, and
`8 pi^2 tr(D) / 3` is the residual B. Where it does not hold, the anisotropic
records were refined individually, or the tensors are not the ones that made
them, and nothing here applies: `decompose` says so and `prepare` refuses.

WHY THE FILE'S OWN STATEMENT IS NOT USED WHERE THE ARITHMETIC IS AVAILABLE.
REFMAC 5.8.0431 writes `_ccp4_refine_tls.details 'U values: residual only'` on
a zero-cycle output whose B column and anisotropic rows hold the total, so the
statement and the contents can disagree. The statement decides only where no
atom in a group carries an anisotropic record, which is the layout REFMAC
writes after refinement cycles, and there it is the only witness.

LIMITS.
  * Group membership is read from the residue ranges. A file in which an atom
    inside a range carries no anisotropic record while others do is refused,
    because which atoms the tensors apply to is then not stated.
  * TLSIN ranges are written in REFMAC's `(A1,I4)` form, so a chain identifier
    longer than one character is refused.
  * A recovered residual at or below REFMAC's lower B limit is refused: the
    program would clamp it and the restart would no longer be the model.
  * It establishes that the restart DESCRIBES the deposited model. It says
    nothing about the restraint weights, the solvent mask or the NCS restraints
    of the refinement that produced it, which the coordinate file may not state.
"""
from __future__ import annotations

import math
import pathlib

import gemmi

EIGHT_PI2 = 8.0 * math.pi ** 2
D2R = math.pi / 180.0
#: Angstrom^2. The anisotropic records, the tensors and the origin are printed
#: to 1e-4, 1e-4 and 1e-3, and the rounding they leave in D is about 1e-4.
TOLERANCE_U = 1.5e-3
#: The largest disagreement tolerated between the B column and the isotropic
#: equivalent of the anisotropic record, in Angstrom^2 of B.
TOLERANCE_B = 0.05
#: REFMAC's default lower limit on B (keyword BLIM, default `2.0 500.0`).
BLIM_MIN = 2.0
#: The fraction of group atoms that must satisfy the identity.
REQUIRED_FRACTION = 0.999
#: Angstrom^2. The largest difference, on any atom, between the deposited
#: anisotropic record and the one the restart rebuilds from the stated
#: tensors and the residual B it writes. `prepare` asserts it on the files
#: it writes, and `decompose` calls a model restartable only where every
#: atom meets it, by the same arithmetic (`rebuild_difference`), so a model
#: called restartable is one the restart reproduces.
REBUILD_TOLERANCE = 2e-4

TLS_TAGS = ("_pdbx_refine_tls.", "_pdbx_refine_tls_group.")
STATEMENT_TAG = "_ccp4_refine_tls.details"
STATEMENT_TOTAL = "U values: with TLS added"

TOTAL = "total_tls_plus_isotropic_residual"
RESIDUAL_STATED = "residual_as_stated"
NOT_TLS_ISO = "not_tls_plus_isotropic_residual"
UNDECIDED = "undecided"
NO_TLS = "no_tls_groups"


class TLSRestartRefused(RuntimeError):
    """No restart input was written. `record` says why.

    Every refusal is a property of this model or of the refinement
    program's output for it (a layout neither form describes, a chain
    identifier TLSIN cannot hold, atom ids that do not identify rows), so
    the same refinement anywhere in this model would refuse again: the
    scope is ROUTE (`depverdict.refusal`)."""

    scope = "ROUTE"

    def __init__(self, record: dict):
        self.record = record
        super().__init__(record.get("why", "the restart was refused"))


def _coordinate_block(doc):
    carrying = [b for b in doc if len(b.find_mmcif_category("_atom_site."))]
    if len(carrying) != 1:
        raise ValueError(f"{len(carrying)} block(s) carry atom_site rows")
    return carrying[0]


def read_groups(model: str) -> list:
    """Every TLS group: tensors in Angstrom^2, rad^2 and Angstrom rad, and ranges."""
    return groups_of_block(_coordinate_block(gemmi.cif.read(str(model))))


def groups_of_block(block) -> list:
    """`read_groups` on a parsed coordinate block."""
    import numpy as np
    tab = block.find("_pdbx_refine_tls.", [
        "id", "origin_x", "origin_y", "origin_z",
        "T[1][1]", "T[2][2]", "T[3][3]", "T[1][2]", "T[1][3]", "T[2][3]",
        "L[1][1]", "L[2][2]", "L[3][3]", "L[1][2]", "L[1][3]", "L[2][3]",
        "S[1][1]", "S[2][2]", "S[3][3]", "S[1][2]", "S[1][3]", "S[2][3]",
        "S[2][1]", "S[3][1]", "S[3][2]"])
    groups: dict = {}
    for row in tab:
        v = [float(gemmi.cif.as_string(row[i])) for i in range(1, 25)]
        gid = gemmi.cif.as_string(row[0]).strip()
        groups[gid] = {
            "id": gid, "stated": v, "O": np.array(v[0:3]),
            "T": np.array([[v[3], v[6], v[7]], [v[6], v[4], v[8]],
                           [v[7], v[8], v[5]]]),
            "L": np.array([[v[9], v[12], v[13]], [v[12], v[10], v[14]],
                           [v[13], v[14], v[11]]]) * D2R ** 2,
            "S": np.array([[v[15], v[18], v[19]], [v[21], v[16], v[20]],
                           [v[22], v[23], v[17]]]) * D2R,
            "ranges": []}
    rng = block.find("_pdbx_refine_tls_group.", [
        "refine_tls_id", "beg_auth_asym_id", "beg_auth_seq_id",
        "end_auth_asym_id", "end_auth_seq_id"])
    seen = set()
    for row in rng:
        gid = gemmi.cif.as_string(row[0]).strip()
        if gid not in groups:
            raise ValueError(f"a range names TLS group {gid!r}, which has "
                             f"no tensor row")
        r = (gemmi.cif.as_string(row[1]), int(gemmi.cif.as_string(row[2])),
             gemmi.cif.as_string(row[3]), int(gemmi.cif.as_string(row[4])))
        # REFMAC writes one range row per source when a file and a TLSIN
        # both state the groups, so a repeated row is one range.
        if (gid, r) not in seen:
            seen.add((gid, r))
            groups[gid]["ranges"].append(r)
    return list(groups.values())


def u_tls(group: dict, pos):
    """The TLS contribution at a position, by the standard expression."""
    import numpy as np
    x, y, z = np.asarray(pos, dtype=float) - group["O"]
    a = np.array([[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]])
    a_s = a @ group["S"]
    return group["T"] + a @ group["L"] @ a.T + a_s + a_s.T


def follow_move(groups: list, chain: str, seqnum: int, u_record,
                old_pos, new_pos, tolerance: float = TOLERANCE_U):
    """The anisotropic record an atom carries after a move, or None.

    Where the record is the TLS contribution at the old position plus an
    isotropic residual (within `tolerance`), the contribution is taken at
    the new position and the residual kept. Otherwise the record does not
    depend on the position and None is returned, so it stays as it is.
    """
    import numpy as np
    g = _group_of(groups, chain, seqnum)
    if g is None:
        return None
    resid = np.asarray(u_record, dtype=float) - u_tls(g, old_pos)
    iso = np.trace(resid) / 3.0
    if np.abs(resid - np.eye(3) * iso).max() > tolerance:
        return None
    return u_tls(g, new_pos) + resid


def _group_of(groups: list, chain: str, seqnum: int):
    hit = [g for g in groups for (c1, s1, c2, s2) in g["ranges"]
           if c1 == chain == c2 and s1 <= seqnum <= s2]
    if len(hit) > 1:
        raise ValueError(f"{chain} {seqnum} lies in {len(hit)} TLS groups")
    return hit[0] if hit else None


def _u(atom):
    import numpy as np
    a = atom.aniso
    return np.array([[a.u11, a.u12, a.u13], [a.u12, a.u22, a.u23],
                     [a.u13, a.u23, a.u33]])


def written_residual_b(u_record, u_tls_here) -> float:
    """The residual B the restart writes for one atom: the isotropic
    equivalent of the record minus the TLS contribution, as written to
    three decimals and read back in single precision, which is how the
    written file returns it."""
    import numpy as np
    d = u_record - u_tls_here
    return float(np.float32(f"{EIGHT_PI2 * float(np.trace(d)) / 3.0:.3f}"))


def rebuild_difference(u_record, u_tls_here, b_written: float) -> float:
    """The largest element of the difference between an atom's deposited
    anisotropic record and the one rebuilt from the TLS contribution at its
    position and the residual B written for it."""
    import numpy as np
    rebuilt = u_tls_here + np.eye(3) * b_written / EIGHT_PI2
    return float(np.abs(rebuilt - u_record).max())


def _statement(model: str) -> str | None:
    block = _coordinate_block(gemmi.cif.read(str(model)))
    raw = block.find_value(STATEMENT_TAG)
    if raw is None:
        return None
    value = " ".join(gemmi.cif.as_string(raw).lower().split())
    return value or None


def decompose(model: str, tolerance: float = TOLERANCE_U) -> dict:
    """What the displacement columns of a TLS model hold, with the evidence.

    NEVER RAISES. A model this cannot read returns `decided: False` with the
    reason, which is not a statement that the model is restartable.

    `holds` is one of: `no_tls_groups`, `total_tls_plus_isotropic_residual`
    (established by arithmetic), `residual_as_stated` (no anisotropic record on
    any group atom and the file states residual), `not_tls_plus_isotropic_residual`
    (anisotropic records that the stated tensors do not explain), `undecided`.
    """
    import numpy as np
    out = {"decided": False, "holds": UNDECIDED, "restartable": False,
           "basis": None, "why": ""}
    try:
        groups = read_groups(model)
        if not groups:
            out.update(decided=True, holds=NO_TLS,
                       why="the file states no TLS group")
            return out
        for g in groups:
            if not g["ranges"]:
                out["why"] = (f"TLS group {g['id']} states no residue range, "
                              f"so which atoms it describes is not stated")
                return out
        st = gemmi.read_structure(str(model))
        st.setup_entities()
        off, spread, bres, col = [], [], [], []
        rebuild_worst, rebuild_at, n_rebuild_over = 0.0, None, 0
        n_in = n_noaniso = n_outside_aniso = 0
        for ch in st[0]:
            for res in ch:
                g = _group_of(groups, ch.name, res.seqid.num)
                for a in res:
                    has = a.aniso.nonzero()
                    if g is None:
                        n_outside_aniso += bool(has)
                        continue
                    n_in += 1
                    if not has:
                        n_noaniso += 1
                        continue
                    u = _u(a)
                    ut = u_tls(g, [a.pos.x, a.pos.y, a.pos.z])
                    d = u - ut
                    rd = rebuild_difference(u, ut, written_residual_b(u, ut))
                    n_rebuild_over += rd > REBUILD_TOLERANCE
                    if rd > rebuild_worst:
                        rebuild_worst = rd
                        rebuild_at = (f"{ch.name}/{res.name}"
                                      f"{res.seqid.num}/{a.name}")
                    dg = np.diag(d)
                    off.append(float(np.abs([d[0, 1], d[0, 2],
                                             d[1, 2]]).max()))
                    spread.append(float(dg.max() - dg.min()))
                    bres.append(EIGHT_PI2 * float(dg.mean()))
                    col.append(EIGHT_PI2 * float(np.trace(u)) / 3.0
                               - a.b_iso)
        said = _statement(model)
        out.update(n_groups=len(groups), n_atoms_in_group_ranges=n_in,
                   n_group_atoms_without_anisotropic_record=n_noaniso,
                   n_atoms_outside_groups_with_anisotropic_record=
                   n_outside_aniso, statement=said, tolerance_u=tolerance)
        if n_in == 0:
            out["why"] = "no atom lies inside a stated TLS range"
            return out
        if not off:
            # No group atom carries an anisotropic record. Arithmetic has
            # nothing to work on and the statement is the only witness.
            out["decided"] = said is not None and "residual only" in said
            if out["decided"]:
                out.update(holds=RESIDUAL_STATED, restartable=True,
                           basis="the file's own statement",
                           why=("no atom in a group carries an anisotropic "
                                "record and the file states its values are "
                                "residual, so the B column is the residual "
                                "and the stated tensors are supplied as "
                                "they are"))
            else:
                out["why"] = (
                    "no atom in a group carries an anisotropic record and "
                    f"the file's statement is {said!r}, so whether the B "
                    "column holds the residual or the total is not "
                    "established and no restart is offered")
            return out
        if n_noaniso:
            out["why"] = (
                f"{n_noaniso} of {n_in} atom(s) inside a TLS range carry no "
                f"anisotropic record while the others do, so which atoms "
                f"the tensors describe is not stated by the ranges alone")
            return out
        off_a, spr_a = np.array(off), np.array(spread)
        iso = (off_a < tolerance) & (spr_a < tolerance)
        b = np.array(bres)
        col_a = np.abs(np.array(col))
        out.update(
            decided=True,
            fraction_isotropic_residual=float(iso.mean()),
            offdiagonal_remainder_max=float(off_a.max()),
            diagonal_spread_max=float(spr_a.max()),
            b_column_minus_isotropic_equivalent_abs_max=float(col_a.max()),
            residual_b={"min": float(b.min()), "median": float(np.median(b)),
                        "max": float(b.max())},
            rebuild_difference_max=rebuild_worst,
            rebuild_difference_worst_atom=rebuild_at,
            atoms_over_rebuild_tolerance=int(n_rebuild_over),
            rebuild_tolerance=REBUILD_TOLERANCE)
        if iso.mean() >= REQUIRED_FRACTION and col_a.max() < TOLERANCE_B:
            out["holds"] = TOTAL
            out["basis"] = "arithmetic on the anisotropic records"
            out["statement_contradicted"] = bool(
                said and "residual only" in said)
            if n_rebuild_over:
                out["why"] = (
                    f"the file holds TLS plus an isotropic residual, and "
                    f"the restart would rebuild the deposited record of "
                    f"{n_rebuild_over} of {len(off)} atom(s) only to more "
                    f"than {REBUILD_TOLERANCE:.0e} Angstrom^2 (largest "
                    f"{rebuild_worst:.2e}, at {rebuild_at}), which is the "
                    f"bar the restart's own check applies, so it is not "
                    f"offered and the model is measured as its atom "
                    f"records stand")
            elif b.min() > BLIM_MIN:
                out["restartable"] = True
                out["why"] = (
                    f"subtracting the stated tensors from the anisotropic "
                    f"record leaves an isotropic tensor for "
                    f"{int(iso.sum())} of {len(off)} atom(s), so the file "
                    f"holds TLS plus an isotropic residual with the "
                    f"contribution added and the residual is recoverable")
            else:
                out["why"] = (
                    f"the file holds TLS plus an isotropic residual, and "
                    f"the smallest recovered residual B is {b.min():.2f}, "
                    f"at or below the refinement program's lower limit of "
                    f"{BLIM_MIN}, so a restart would not be this model")
        else:
            out["holds"] = NOT_TLS_ISO
            out["why"] = (
                f"subtracting the stated tensors leaves an isotropic "
                f"tensor for {int(iso.sum())} of {len(off)} atom(s), so "
                f"the anisotropic records are not the stated TLS plus an "
                f"isotropic residual and no restart is offered")
        return out
    except Exception as exc:                                  # noqa: BLE001
        out["why"] = (f"the displacement model could not be decomposed: "
                      f"{type(exc).__name__}: {exc}")
        return out


def write_tlsin(groups: list, dest, with_tensors: bool = True) -> None:
    """A TLSIN file in REFMAC's own element order.

    T and L are `11 22 33 12 13 23`; S is `S22-S11, S11-S33, S12, S13, S23,
    S21, S31, S32`. The trace of S does not enter the contribution, so the
    three diagonal elements a coordinate file states reduce to two.
    """
    lines = ["REFMAC", ""] if with_tensors else []
    for g in groups:
        lines.append(f"TLS    group {g['id']}")
        for (c1, s1, c2, s2) in g["ranges"]:
            if len(c1) != 1 or len(c2) != 1:
                raise TLSRestartRefused({
                    "why": (f"chain identifier {c1!r} is not one character, "
                            f"and a TLSIN range is written as (A1,I4)")})
            lines.append(f"RANGE  '{c1}{s1:4d}.' '{c2}{s2:4d}.' ALL")
        if with_tensors:
            v = g["stated"]
            s11, s22, s33, s12, s13, s23, s21, s31, s32 = v[15:24]
            lines.append("ORIGIN " + " ".join(f"{x:8.3f}" for x in v[0:3]))
            lines.append("T   " + " ".join(f"{x:8.4f}" for x in v[3:9]))
            lines.append("L   " + " ".join(f"{x:8.4f}" for x in v[9:15]))
            lines.append("S   " + " ".join(
                f"{x:8.4f}" for x in (s22 - s11, s11 - s33, s12, s13, s23,
                                      s21, s31, s32)))
        lines.append("")
    pathlib.Path(dest).write_text("\n".join(lines) + "\n")


def prepare(model: str, out_dir: str, *, model_name: str =
            "tls_restart_model.cif", tls_name: str = "tls_restart.tls") -> dict:
    """Write the restart model and its TLSIN, or refuse and write nothing.

    The restart model is the input with three changes and no other: the B
    column of every atom in a group holds the residual, the anisotropic rows
    are gone, and the TLS categories and the file's statement about its U
    values are gone, so that the TLSIN is the only description of the groups
    the refinement program is given.
    """
    import numpy as np
    d = decompose(model)
    if not d.get("restartable"):
        raise TLSRestartRefused({"why": d.get("why") or "not restartable",
                                 "decomposition": d})
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = read_groups(model)
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    flat = [(ch.name, res.seqid.num, a)
            for ch in st[0] for res in ch for a in res]
    doc = gemmi.cif.read(str(model))
    block = _coordinate_block(doc)
    ids = [gemmi.cif.as_string(x).strip()
           for x in block.find_values("_atom_site.id")]
    # Each atom's value goes into the row carrying its own id. Water
    # placement appends rows at the end of the loop and gemmi files them
    # with their chain, so the parsed order and the row order can differ
    # with every id unique; writing by position would then land values
    # on the wrong atoms. Where an id is missing or repeated the row
    # cannot be identified, and nothing is written.
    row_of = {x: i for i, x in enumerate(ids)}
    serials = [str(a.serial) for _, _, a in flat]
    if len(row_of) != len(ids) or len(set(serials)) != len(serials) or \
            set(serials) != set(row_of):
        raise TLSRestartRefused({
            "why": "an `_atom_site.id` is not unique or does not match a "
                   "parsed atom, so the row each value belongs to cannot "
                   "be identified. Nothing was written."})
    bcol = block.find_values("_atom_site.B_iso_or_equiv")
    n_rewritten = 0
    if d["holds"] == TOTAL:
        for cn, sn, a in flat:
            g = _group_of(groups, cn, sn)
            if g is None:
                continue
            dd = _u(a) - u_tls(g, [a.pos.x, a.pos.y, a.pos.z])
            bcol[row_of[str(a.serial)]] = \
                f"{EIGHT_PI2 * float(np.trace(dd)) / 3.0:.3f}"
            n_rewritten += 1
    n_aniso_rows = len(block.find_mmcif_category("_atom_site_anisotrop."))
    if n_aniso_rows:
        block.find_mmcif_category("_atom_site_anisotrop.").erase()
    for cat in TLS_TAGS:
        t = block.find_mmcif_category(cat)
        if len(t):
            t.erase()
    stated = block.find_mmcif_category("_ccp4_refine_tls.")
    if len(stated):
        stated.erase()
    dest_model, dest_tls = out / model_name, out / tls_name
    doc.write_file(str(dest_model))
    write_tlsin(groups, dest_tls, with_tensors=True)

    # POSTCONDITIONS, on the files as written.
    back = gemmi.read_structure(str(dest_model))
    back.setup_entities()
    fb = [(ch.name, res.seqid.num, a)
          for ch in back[0] for res in ch for a in res]
    if len(fb) != len(flat):
        raise RuntimeError("the atom count changed")
    if any(a.aniso.nonzero() for _, _, a in fb):
        raise RuntimeError("an anisotropic record survived")
    if max(a.pos.dist(b.pos) for (_, _, a), (_, _, b) in zip(flat, fb)) > 0:
        raise RuntimeError("a coordinate changed")
    worst = 0.0
    for (cn, sn, a), (_, _, b) in zip(flat, fb):
        g = _group_of(groups, cn, sn)
        if g is None:
            if abs(a.b_iso - b.b_iso) > 1e-6:
                raise RuntimeError("a B outside every group changed")
            continue
        if d["holds"] == TOTAL:
            worst = max(worst, rebuild_difference(
                _u(a), u_tls(g, [a.pos.x, a.pos.y, a.pos.z]), b.b_iso))
        elif abs(a.b_iso - b.b_iso) > 1e-6:
            raise RuntimeError("a residual B stated by the file changed")
    if worst > REBUILD_TOLERANCE:
        raise RuntimeError(
            f"the restart model does not rebuild the deposited record: "
            f"largest difference {worst:.2e} Angstrom^2")
    return {"model": str(dest_model), "tlsin": str(dest_tls),
            "basis": d["basis"], "held": d["holds"],
            "n_groups": len(groups), "atoms_given_a_residual_b": n_rewritten,
            "anisotropic_rows_removed": n_aniso_rows,
            "rebuilt_record_largest_difference": worst,
            "statement_contradicted": d.get("statement_contradicted"),
            "decomposition": d,
            "what_this_establishes": (
                "that the restart model and the TLSIN together describe the "
                "deposited displacement model"),
            "what_this_does_not_establish": (
                "the restraint weights, solvent mask or NCS restraints of "
                "the refinement that produced the model")}


def restart_keywords(keywords: list, tls_cycles: int = 5) -> list:
    """The keyword block for a restart: isotropic residual, the groups held or refined.

    `refi bref ISOT` because the residual is one isotropic parameter per atom.
    `tlsd waters exclude` because REFMAC otherwise adds solvent to the groups,
    which the deposited model did not have in them. `refi tlsc N` only when
    `tls_cycles` is positive: without it the TLSIN tensors are applied as
    stated and not refined, which is what a zero-cycle measurement needs.
    """
    out, has_tlsd = [], False
    for k in keywords:
        low = k.strip().lower()
        if low.startswith("refi") and "bref" in low:
            continue
        if low.startswith("refi") and "tlsc" in low:
            continue
        if low.startswith("tlsd"):
            has_tlsd = True
        out.append(k)
    ncyc = [k for k in out if k.strip().lower().startswith("ncyc")]
    out = [k for k in out if not k.strip().lower().startswith("ncyc")]
    out.append("refi bref ISOT")
    if tls_cycles > 0:
        out.append(f"refi tlsc {int(tls_cycles)}")
    if not has_tlsd:
        out.append("tlsd waters exclude")
    return out + ncyc


def renumber_atom_ids(path: str) -> dict:
    """Make `_atom_site.id` run 1..N, and carry the anisotropic rows with it.

    REFMAC numbers the riding hydrogens it generates and omits them from the
    output under `hout NO`, which leaves gaps in the atom ids. Its own reader
    then fails with "Problem in read aniso" on a file whose anisotropic rows
    are not the first atoms in order, so a model it wrote cannot be given back
    to it.
    """
    doc = gemmi.cif.read(str(path))
    block = _coordinate_block(doc)
    ids = block.find_values("_atom_site.id")
    new = {}
    for i in range(len(ids)):
        if ids[i] in new:
            raise RuntimeError(f"atom id {ids[i]!r} occurs twice")
        new[ids[i]] = str(i + 1)
    changed = sum(1 for k, v in new.items() if k != v)
    an = block.find_values("_atom_site_anisotrop.id")
    for i in range(len(an)):
        an[i] = new[an[i]]
    for i in range(len(ids)):
        ids[i] = str(i + 1)
    if changed:
        doc.write_file(str(path))
    return {"atom_ids_changed": changed, "n_atoms": len(new),
            "anisotropic_rows": len(an)}


def without_statement(model: str, out_dir: str,
                      name: str = "model_without_tls_statement.cif"):
    """A copy lacking `_ccp4_refine_tls.details`, or None where there is none.

    REFMAC 5.8.0431 acts on that item when it reads a model: with
    'with tls added' it subtracts the contribution from the displacement
    parameters and does not apply the tensors unless TLS is switched on, so
    the structure factors are computed without it. A run that is not a TLS
    restart is given the atom records as they stand.
    """
    doc = gemmi.cif.read(str(model))
    block = _coordinate_block(doc)
    cat = block.find_mmcif_category("_ccp4_refine_tls.")
    if not len(cat):
        return None
    cat.erase()
    dest = pathlib.Path(out_dir) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(dest))
    return str(dest)


def finish(refmac_output: str, out_dir: str,
           name: str = "refined_total.mmcif") -> dict:
    """The refined model with the TLS contribution added, as an archive wants it.

    After refinement cycles REFMAC writes the residual B and the refined
    tensors, with no anisotropic rows. That is expanded here by
    `depverdict.fix.tls.expand_tls_into_adp`, which joins each value to its
    atom by `_atom_site.id`: REFMAC keeps the row order of the model it was
    given, and after a water placement that order is not gemmi's parse
    order. After ZERO cycles it writes the
    total with anisotropic rows under a statement that says residual, so
    there the statement is corrected and nothing is added. Either way the
    result is checked by the same arithmetic that licensed the restart, and
    the atom ids are made sequential so that the file can be read back.
    """
    import shutil
    out = pathlib.Path(out_dir)
    dest = out / name
    d = decompose(refmac_output)
    if d.get("holds") == TOTAL:
        shutil.copyfile(refmac_output, dest)
        how = ("the output already carried the contribution; its statement "
               "was corrected")
    elif d.get("holds") == RESIDUAL_STATED:
        from ..fix import tls as _fix
        # The expansion refuses to write into the directory holding its
        # input, which is the right refusal, so the program's output is
        # staged in a directory of its own and the result moved back.
        stage = out / "tls_restart_stage"
        (stage / "in").mkdir(parents=True, exist_ok=True)
        (stage / "out").mkdir(parents=True, exist_ok=True)
        staged = stage / "in" / "refmac_output.mmcif"
        shutil.copyfile(refmac_output, staged)
        rec = _fix.expand_tls_into_adp(str(staged), str(stage / "out"),
                                       out_name=name)
        shutil.move(rec["output"], dest)
        how = "the contribution was added to the residual"
    else:
        raise TLSRestartRefused({
            "why": (f"the refinement output could not be read as either "
                    f"layout this handles: {d.get('why')}"),
            "decomposition": d})
    doc = gemmi.cif.read(str(dest))
    block = _coordinate_block(doc)
    block.set_pair(STATEMENT_TAG, gemmi.cif.quote(STATEMENT_TOTAL))
    doc.write_file(str(dest))
    ren = renumber_atom_ids(str(dest))
    check = decompose(str(dest))
    if check.get("holds") != TOTAL:
        raise RuntimeError(
            f"the finished model does not decompose as TLS plus an "
            f"isotropic residual: {check.get('why')}")
    return {"output": str(dest), "how": how, "renumbered": ren,
            "decomposition": check}
