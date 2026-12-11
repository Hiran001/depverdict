# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Hold the residues the density supports, and free the ones it does not.

A validation report says what is flagged. The density says what to do about
it. A refinement that is free to move everything will move well-ordered
residues to improve a global statistic, and a refinement that is free to
move nothing cannot fix what is wrong. Restraining the residues the density
supports, and leaving the rest free, is the operation that follows from the
rule in `depverdict.diagnose`: one Ramachandran outlier in three sits in
density too poor to support changing the geometry.

Selection. Which residues are held is decided by the density verdict per
residue, with the validation report used only to choose which residues are
examined.

Emission. The restraint is emitted per atom, and the form decides whether
anything is imposed. Measured against REFMAC 5 as shipped with CCP4 9, by
the count the program itself reports as `Number of harmonic restraints`:

  ridge atom sigma <s>                          0 restraints
  external position ... atom CA sigma <s>       0 restraints
  exte harmonic resi <n> chain <c> sigma <s>    0 restraints
  exte harmonic auto                            0 restraints
  exte harmonic first chain <c> residue <n>
       atom <a> sigma <s>                       one per atom named

Only the last imposes anything. Through refmacat (`depverdict.refine.covalent`)
the keywords are read by servalcat before they reach the program, and its
reader refuses the `first` form; there `depverdict.refine.refmac.run`
rewrites every such line, whoever supplied it, to the equivalent
`exte harmonic atinfo chain <c> residue <n> atom <a> sigma <s>`, which
imposes one restraint per atom named under refmacat and under refmac5
alike (30 of 30 on a 30-atom hold, both programs). The others are accepted without a message:
REFMAC exits 0 for all of them, exits 0 even for a keyword it reports as
unrecognised, and prints the line "Harmonic restraints: sum 1/sigma^2
(x-x_c)^2" whether or not a single restraint exists. Neither the exit status
nor that line is evidence. The count is.

Verification. The run is checked by measurement and not by what the program
reports. After refining, the displacement of the held residues is compared
with that of the free ones, matched by chain, residue number, residue name
and atom name rather than by position in the file, and `verify` reports
whether the held set moved measurably less. It takes the same refinement
with no restraints as its control where the caller supplies it, as
`depverdict.refine.local` does; without one its verdict rests on the absolute
ratio `MIN_RATIO` and says so. Four of the five forms above would otherwise
report an anchoring that imposed nothing, and a depositor would read the
ordered part as held.

With the working form, on a 988-atom entry over five cycles holding half a
chain: 571 restraints, the held set moving 0.0528 angstrom against 0.1382
unrestrained, while the free set moves slightly further, 0.1764 against
0.1693, because a refinement with part of the model pinned puts more of the
shift into the part that is not.
"""
from __future__ import annotations

import pathlib

import gemmi

from ..safety import ReadOnlyGuard




# The density verdicts read as supporting the model as built. A residue
# with any other verdict is left free. `depverdict.diagnose.density.assess`
# emits `well_ordered`; the other two are accepted where a diagnosis has them.

# Below this, holding and not holding are the same operation and the claim
# that anything was anchored is not supported by the measurement.
MIN_RATIO = 1.25




def keywords(model, hold: list, sigma: float = 0.02) -> list:
    """REFMAC lines holding every atom of the named residues.

    The restraint is per atom, not per residue: a residue-level form is
    accepted and imposes nothing. `model` is needed because the atom names
    have to be named, so the lines cannot be generated from the residue list
    alone. An atom with an alternate location carries ` alte <id>` after its
    name: without it two conformers write the same line and the program
    imposes nothing for either (refmac5 and refmacat alike). A residue
    with an insertion code carries ` insertion <code>` after its number,
    the token refmac5 and servalcat's reader both take, so residues 52
    and 52A write different lines.
    """
    if isinstance(model, (str, pathlib.Path)):
        st = gemmi.read_structure(str(model))
        st.setup_entities()
    else:
        st = model
    want = set(hold)
    out = []
    for c in st[0]:
        for r in c:
            if (c.name, r.seqid.num) not in want:
                continue
            ins = (r.seqid.icode or "").strip()
            ins = f" insertion {ins}" if ins else ""
            for a in r:
                alt = (f" alte {a.altloc}"
                       if a.altloc not in ("\0", " ", "") else "")
                out.append(f"exte harmonic first chain {c.name} residue "
                           f"{r.seqid.num}{ins} atom {a.name}{alt} sigma "
                           f"{sigma}")
    return out


def restraint_count(log: str) -> int | None:
    """What REFMAC says it imposed, or None if it did not say.

    The one quantity in the log that distinguishes a restraint from a
    keyword the program accepted and ignored.
    """
    import re as _re
    m = _re.findall(r"Number of harmonic restraints\s*=\s*(\d+)", log or "")
    return int(m[-1]) if m else None


def _keyed(path) -> dict:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    return {(c.name, r.seqid.num, r.name, a.name): a.pos
            for c in st[0] for r in c for a in r}


def displacement(before_path, after_path, hold: list, free: list) -> dict:
    """RMS displacement of the held set against the free set.

    Atoms are matched by identity. Matching by position in the file compares
    unrelated atoms whenever the two files order them differently, and
    produces a figure that describes the ordering.
    """
    a, b = _keyed(before_path), _keyed(after_path)
    shared = set(a) & set(b)
    hold_s, free_s = set(hold), set(free)

    def rms(sel):
        v = [a[k].dist(b[k]) ** 2 for k in shared if (k[0], k[1]) in sel]
        return ((sum(v) / len(v)) ** 0.5, len(v)) if v else (None, 0)

    h, nh = rms(hold_s)
    f, nf = rms(free_s)
    return {"held_rms_A": None if h is None else round(h, 4), "held_atoms": nh,
            "free_rms_A": None if f is None else round(f, 4), "free_atoms": nf,
            "atoms_matched": len(shared),
            "ratio_free_over_held": (round(f / h, 3)
                                     if h and f and h > 0 else None)}


def verify(measured: dict, min_ratio: float = MIN_RATIO,
           baseline: dict | None = None) -> tuple:
    """(did the restraints bite, why). Never consults an exit status.

    The control is the same refinement without the restraints, and
    `baseline` is its measurement. The held and free sets are different
    residues, so they move by different amounts whether or not anything is
    restrained: in one measured case the held set moved 0.1382 angstrom and
    the free set 0.1693 with no restraint at all, a ratio of 1.225 that
    owes nothing to anchoring. Only the change in that ratio against the
    unrestrained run is evidence.

    Without a baseline the test falls back to the absolute ratio against
    `min_ratio`, which is weaker, and the verdict text says so.
    """
    h, f = measured.get("held_rms_A"), measured.get("free_rms_A")
    if measured.get("held_atoms", 0) == 0:
        return False, ("no held residue was matched between the two files, so "
                       "nothing was measured and nothing is established")
    if measured.get("free_atoms", 0) == 0:
        return False, ("every residue was held, so there is no free set to "
                       "compare against and the restraint cannot be shown to "
                       "have had an effect")
    if h is None or f is None:
        return False, "a displacement could not be computed"
    if h == 0 and f == 0:
        return False, "nothing moved at all, so the refinement did not run"
    ratio = (f / h) if h > 0 else float("inf")

    if baseline:
        bh, bf = baseline.get("held_rms_A"), baseline.get("free_rms_A")
        if bh and bf and bh > 0:
            base_ratio = bf / bh
            lift = ratio / base_ratio if base_ratio else None
            if lift is None or lift < min_ratio:
                return False, (
                    f"with the restraints the held set moved {h} angstrom "
                    f"against {f} for the free set, a ratio of {ratio:.3f}. "
                    f"Without them the same two sets gave {base_ratio:.3f}. "
                    f"The restraints changed that ratio by a factor of "
                    f"{lift:.3f} against a required {min_ratio}, so they did "
                    f"not bite. The two sets are different residues and move "
                    f"differently whether or not anything is held, which is "
                    f"why the unrestrained run is the control.")
            return True, (
                f"the held set moved {h} angstrom against {f} for the free "
                f"set, a ratio of {ratio:.3f} where the same refinement "
                f"without restraints gave {base_ratio:.3f}, a factor of "
                f"{lift:.3f}")

    if ratio < min_ratio:
        return False, (
            f"the held residues moved {h} angstrom and the free ones {f}, a "
            f"ratio of {ratio:.3f} against a required {min_ratio}. The "
            f"restraints were emitted and the model moved as though they were "
            f"not, so nothing was anchored. The program's exit status does "
            f"not report this: it exits 0 for an unrecognised keyword.")
    return True, (
        f"held residues moved {h} angstrom against {f} for the free ones, a "
        f"ratio of {ratio:.3f}. NO UNRESTRAINED CONTROL WAS SUPPLIED, so this "
        f"rests on an absolute ratio: the two sets are different residues and "
        f"would differ somewhat in any case. Supply a baseline measurement to "
        f"make this a comparison.")




def ligands_and_linked(model) -> list:
    """`[(chain, residue number)]` of every residue a protein refinement holds.

    Every non-polymer residue that is not water, which is each ligand and
    each ion, and every residue joined to one of them by a declared
    covalent link. A metal-coordination link does not bring its protein
    partner in: the coordinating side chain is protein and is refined with
    the protein. Water is not held.
    """
    if isinstance(model, (str, pathlib.Path)):
        st = gemmi.read_structure(str(model))
    else:
        st = model
    st.setup_entities()
    held = set()
    for ch in st[0]:
        for r in ch:
            if r.is_water():
                continue
            if r.entity_type in (gemmi.EntityType.NonPolymer,
                                 gemmi.EntityType.Branched):
                held.add((ch.name, r.seqid.num))
    for c in st.connections:
        if c.type != gemmi.ConnectionType.Covale:
            continue
        a = (c.partner1.chain_name, c.partner1.res_id.seqid.num)
        b = (c.partner2.chain_name, c.partner2.res_id.seqid.num)
        if a in held or b in held:
            held.update({a, b})
    return sorted(held)


def zero_occupancy_atoms(model) -> list:
    """Every atom of model 0 at occupancy zero, as `(chain, residue number,
    insertion code, atom name, altloc)`. Such an atom adds nothing to the
    calculated structure factors; the depositor declared it unobserved."""
    st = (gemmi.read_structure(str(model))
          if isinstance(model, (str, pathlib.Path)) else model)
    out = []
    for ch in st[0]:
        for r in ch:
            ins = (r.seqid.icode or "").strip()
            for a in r:
                if a.occ == 0.0:
                    alt = a.altloc if a.altloc not in ("\0", " ") else ""
                    out.append((ch.name, r.seqid.num, ins, a.name, alt))
    return out


def atom_keywords(atoms: list, sigma: float = 0.02) -> list:
    """REFMAC lines holding exactly the named atoms, one line per atom, in
    the form `keywords` writes."""
    out = []
    for c, n, ins, name, alt in atoms:
        i = f" insertion {ins}" if ins else ""
        a = f" alte {alt}" if alt else ""
        out.append(f"exte harmonic first chain {c} residue {n}{i} atom "
                   f"{name}{a} sigma {sigma}")
    return list(dict.fromkeys(out))


def restore_atoms(source_model, refined_path, atoms: list) -> dict:
    """Write the named atoms' input coordinates back into a refined file,
    as `restore_positions` does for whole residues. Every named atom must
    be found; one that is missing raises."""
    want_keys = {(c, str(n), ins, name, alt) for c, n, ins, name, alt
                 in atoms}
    src = gemmi.read_structure(str(source_model))
    want = {}
    for ch in src[0]:
        for r in ch:
            ins = (r.seqid.icode or "").strip()
            for a in r:
                alt = a.altloc if a.altloc not in ("\0", " ") else ""
                k = (ch.name, str(r.seqid.num), ins, a.name, alt)
                if k in want_keys:
                    want[k] = a.pos
    doc = gemmi.cif.read(str(refined_path))
    blocks = [b for b in doc if len(b.find_mmcif_category("_atom_site."))]
    if len(blocks) != 1:
        raise RuntimeError(f"{refined_path} carries {len(blocks)} blocks with "
                           f"atom records, so the held atoms cannot be found "
                           f"unambiguously")
    tab = blocks[0].find("_atom_site.", [
        "auth_asym_id", "auth_seq_id", "label_atom_id", "label_alt_id",
        "Cartn_x", "Cartn_y", "Cartn_z", "?pdbx_PDB_ins_code"])

    def _plain(v):
        v = gemmi.cif.as_string(v)
        return "" if v in (".", "?") else v

    found, largest = set(), 0.0
    for row in tab:
        key = (_plain(row[0]), _plain(row[1]),
               _plain(row[7]).strip() if row.has(7) else "",
               _plain(row[2]), _plain(row[3]))
        p = want.get(key)
        if p is None:
            continue
        old = gemmi.Position(float(row[4]), float(row[5]), float(row[6]))
        largest = max(largest, old.dist(p))
        row[4], row[5], row[6] = f"{p.x:.3f}", f"{p.y:.3f}", f"{p.z:.3f}"
        found.add(key)
    missing = sorted(set(want) - found)
    if missing:
        raise RuntimeError(f"{len(missing)} held atom(s) are not in "
                           f"{refined_path}, first {missing[:3]}, so the hold "
                           f"could not be completed")
    doc.write_file(str(refined_path))
    return {"atoms_restored": len(found),
            "largest_shift_undone_A": round(largest, 3)}


def restore_positions(source_model, refined_path, hold) -> dict:
    """Write the held residues' input coordinates back into a refined file.

    A harmonic restraint holds an atom near its position and not at it, so
    after the refinement each held atom is returned to its input
    coordinates. The file is edited in place, every data block kept, and
    only the three coordinates of the held atoms change. Every held heavy
    atom of the input has to be found in the refined file; one that is
    missing raises, because the hold would then be incomplete. A held
    hydrogen the refinement did not write back (`make hydrogen ALL hout
    NO`) is counted under `hydrogens_not_in_output` and not required.
    """
    want_keys = set(tuple(h) for h in hold)
    src = gemmi.read_structure(str(source_model))
    want, hydrogens = {}, set()
    for ch in src[0]:
        for r in ch:
            if (ch.name, r.seqid.num) not in want_keys:
                continue
            ins = (r.seqid.icode or "").strip()
            for a in r:
                alt = a.altloc if a.altloc not in ("\0", " ") else ""
                want[(ch.name, str(r.seqid.num), ins, a.name, alt)] = a.pos
                if a.is_hydrogen():
                    hydrogens.add((ch.name, str(r.seqid.num), ins, a.name,
                                   alt))
    doc = gemmi.cif.read(str(refined_path))
    blocks = [b for b in doc if len(b.find_mmcif_category("_atom_site."))]
    if len(blocks) != 1:
        raise RuntimeError(f"{refined_path} carries {len(blocks)} blocks with "
                           f"atom records, so the held atoms cannot be found "
                           f"unambiguously")
    tab = blocks[0].find("_atom_site.", [
        "auth_asym_id", "auth_seq_id", "label_atom_id", "label_alt_id",
        "Cartn_x", "Cartn_y", "Cartn_z", "?pdbx_PDB_ins_code"])

    def _plain(v):
        v = gemmi.cif.as_string(v)
        return "" if v in (".", "?") else v

    found, largest = set(), 0.0
    for row in tab:
        # The insertion code is part of the key: residues 52 and 52A carry
        # atoms of the same names, and a key without it would write one
        # residue's input coordinates onto the other.
        key = (_plain(row[0]), _plain(row[1]),
               _plain(row[7]).strip() if row.has(7) else "",
               _plain(row[2]), _plain(row[3]))
        p = want.get(key)
        if p is None:
            continue
        old = gemmi.Position(float(row[4]), float(row[5]), float(row[6]))
        largest = max(largest, old.dist(p))
        row[4], row[5], row[6] = f"{p.x:.3f}", f"{p.y:.3f}", f"{p.z:.3f}"
        found.add(key)
    missing = sorted(set(want) - found - hydrogens)
    if missing:
        raise RuntimeError(f"{len(missing)} held atom(s) are not in "
                           f"{refined_path}, first {missing[:3]}, so the hold "
                           f"could not be completed")
    doc.write_file(str(refined_path))
    return {"atoms_restored": len(found),
            "hydrogens_not_in_output": len(hydrogens - found),
            "largest_shift_undone_A": round(largest, 3)}
