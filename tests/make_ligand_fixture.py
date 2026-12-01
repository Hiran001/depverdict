#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Build synthetic structures with ligands, for the ligand layer's controls.

The output, `tests/ligand/`, is committed. Building it needs a local
Chemical Component Dictionary for the ideal conformers, which a
continuous-integration runner does not have, so the committed copy is
what lets the controls that read it run on a clean checkout. This script
is the way to change the fixtures: edit here, re-run, and commit what it
writes. A re-run is byte-identical, so a diff after running it is a real
change.

The generator has its own output names under tests/ligand/ and does not
write the protein fixture in tests/synthetic/, so that each path has one
generator.

Everything is generated. The protein is the invented 38-residue chain from
make_synthetic.py. The ligand conformers are the CCD's ideal coordinates,
which are computed from chemistry and are not experimental data.

Each defect below has a designated check that must fire on it, and the clean
cases must stay quiet.

  ligand_clean.cif          ATP complete and ordered, PG4 with an unmodelled
                            terminal atom. Negative control: an unmodelled
                            disordered tail is normal practice and is not
                            reported as the wrong compound.
  ligand_unknown_atom.cif   one ATP atom renamed to X1. OneDep validates atom
                            names against the CCD and rejects it.
  ligand_missing_atom.cif   ATP with N6 deleted: a named CCD atom absent.
  ligand_wrong_element.cif  ATP with PG modelled as sulfur.
  ligand_placeholder.cif    the same ligand labelled UNL.
  ligand_void.cif           a second ATP in a solvent channel, absent from the
                            model the map was calculated from, so it sits in no
                            density at all.
  ligand_covalent.cif       an ethanol with one atom at C-O bonding distance
                            (1.42 A) from a side-chain CB and no _struct_conn
                            entry.
  ligand_inverted.cif       a NAG that is the mirror image of the CCD
                            conformer, so every stereocentre is inverted.
  ligand_undeclared.cif     the clean model with no _chem_comp or
                            _pdbx_entity_nonpoly rows for its ligands.

  ligand_maps.mtz           FWT/PHWT from Fc of the clean model, so every atom
                            modelled in the clean file sits in density.
  ligand_blob_maps.mtz      FWT/PHWT from Fc of the model without the ATP, and
                            DELFWT/PHDELWT = Fc(with) - Fc(without), a positive
                            difference blob at the ATP site. Used to test blob
                            reporting.
  ligand_notes.md           invented crystallisation notes that name the soak.

  python tests/make_ligand_fixture.py [outdir]
"""
from __future__ import annotations

import copy
import math
import pathlib
import random
import sys

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from make_synthetic import build, ENTITY_BLOCK, ANNOTATIONS, SEQ   # noqa: E402
from depverdict.ligand import ccd as ccdmod                          # noqa: E402

# Candidate placements are searched rather than hardcoded, and each is accepted
# on its measured contacts. A fixed position that happened to clash would test
# the fixture rather than the code. The void placement likewise searches for a
# solvent channel rather than assuming one.
BOUND_WINDOW = (3.0, 6.0)      # nearest protein atom: close, not clashing
VOID_MIN = 7.0                 # nearest atom of any symmetry copy
# The bond length for the planted covalent contact is the sum of the covalent
# radii of the two atoms involved, read from the table the check itself uses,
# so the contact lies inside the bonding window the check applies to that
# element pair.
from depverdict.ligand.graph import (COVALENT_RADII as _RADII,        # noqa: E402
                                   bonding_distance_max)

COVALENT_TARGET = _RADII["C"] + _RADII["O"]        # 1.42 A, a C-O single bond


def _neighbour_search(st: gemmi.Structure, radius: float = 12.0):
    ns = gemmi.NeighborSearch(st[0], st.cell, radius).populate()
    return ns


def _min_distance(st, ns, pos: gemmi.Position, radius: float) -> float:
    """Distance to the nearest atom of any symmetry copy, at most `radius`.

    A crystallographic map is periodic, so a position outside the model's
    bounding box is not necessarily empty: it may lie on a neighbouring
    molecule. Every symmetry image is therefore searched.
    """
    best = radius
    for mark in ns.find_atoms(pos, "\0", radius=radius):
        cra = mark.to_cra(st[0])
        d = st.cell.find_nearest_pbc_image(pos, cra.atom.pos,
                                           mark.image_idx).dist()
        best = min(best, d)
    return best


def _placed_min_distance(st, ns, res, radius: float = 12.0) -> float:
    """`radius` is also the ceiling on the returned value, so a printed
    distance equal to it means "at least this", not "exactly this"."""
    """Nearest non-ligand atom to any atom of a placed residue."""
    best = radius
    for a in res:
        for mark in ns.find_atoms(a.pos, "\0", radius=radius):
            cra = mark.to_cra(st[0])
            if cra.chain.name == "L":
                continue
            d = st.cell.find_nearest_pbc_image(a.pos, cra.atom.pos,
                                               mark.image_idx).dist()
            best = min(best, d)
    return best


def search_placement(comp, st, lo: float, hi: float, step: float = 3.0,
                     skip: set | None = None, b_iso: float = 30.0,
                     name: str | None = None, occ: float = 1.0):
    """Place a whole conformer and keep it only if the placed atoms qualify.

    The contact condition is evaluated on the atoms as placed, not on the
    centroid: an ATP spans about 10 A, so a centroid 3 A from the protein
    would put half the ligand inside it. A placement is returned only when
    its nearest contact lies in [lo, hi], and failure to find one raises.
    """
    ns = _neighbour_search(st, radius=12.0)
    a, b, c = st.cell.a, st.cell.b, st.cell.c
    rng = random.Random(20261007)
    xs = list(_frange(2.0, a - 2.0, step))
    ys = list(_frange(2.0, b - 2.0, step))
    zs = list(_frange(2.0, c - 2.0, step))
    rng.shuffle(xs)
    rng.shuffle(ys)
    rng.shuffle(zs)
    best, best_d = None, None
    for x in xs:
        for y in ys:
            for z in zs:
                res = place(comp, gemmi.Position(x, y, z), name=name,
                            b_iso=b_iso, occ=occ, skip=skip)
                d = _placed_min_distance(st, ns, res)
                if lo <= d <= hi:
                    return res, d
                if best_d is None or abs(d - (lo + hi) / 2) < abs(best_d - (lo + hi) / 2):
                    best, best_d = res, d
    raise RuntimeError(
        f"no site found for {comp.code} with nearest contact in "
        f"[{lo}, {hi}] A; closest attempt was {best_d:.2f} A")


def _search_site(st, want_min: float, want_max: float,
                 step: float = 2.0) -> gemmi.Position:
    ns = _neighbour_search(st)
    best, best_score = None, 1e9
    a, b, c = st.cell.a, st.cell.b, st.cell.c
    rng = random.Random(20261007)
    xs = [x for x in _frange(2.0, a - 2.0, step)]
    ys = [y for y in _frange(2.0, b - 2.0, step)]
    zs = [z for z in _frange(2.0, c - 2.0, step)]
    rng.shuffle(xs)
    for x in xs:
        for y in ys:
            for z in zs:
                p = gemmi.Position(x, y, z)
                d = _min_distance(st, ns, p, max(want_max, VOID_MIN) + 4.0)
                if want_min <= d <= want_max:
                    return p
                score = min(abs(d - want_min), abs(d - want_max))
                if score < best_score:
                    best, best_score = p, score
    if best is None:
        raise RuntimeError("no candidate site found")
    return best


def _frange(lo, hi, step):
    v = lo
    while v < hi:
        yield v
        v += step


def place(comp, centre: gemmi.Position, name: str | None = None,
          b_iso: float = 30.0, occ: float = 1.0,
          skip: set | None = None) -> gemmi.Residue:
    """A residue built from the CCD ideal conformer, translated to `centre`.

    The conformer is placed, not fitted: there is no rotation search, no
    torsion fitting and no optimisation against a map. The result is a
    starting model, as it is for the edit layer's own placement.
    """
    coords = comp.ideal_coords()
    if not coords:
        raise RuntimeError(f"CCD entry {comp.code} carries no conformer")
    skip = skip or set()
    kept = {k: v for k, v in coords.items() if k not in skip}
    n = len(kept)
    cx = sum(v[0] for v in kept.values()) / n
    cy = sum(v[1] for v in kept.values()) / n
    cz = sum(v[2] for v in kept.values()) / n
    res = gemmi.Residue()
    res.name = name or comp.code
    res.het_flag = "H"
    for atom_name, (x, y, z) in kept.items():
        a = gemmi.Atom()
        a.name = atom_name
        el = comp.element_of(atom_name) or "C"
        a.element = gemmi.Element(el)
        a.pos = gemmi.Position(centre.x + x - cx, centre.y + y - cy,
                               centre.z + z - cz)
        a.b_iso = b_iso
        a.occ = occ
        res.add_atom(a)
    return res


def add_ligand_chain(st: gemmi.Structure, residues: list,
                     chain_name: str = "L") -> None:
    ch = gemmi.Chain(chain_name)
    for i, res in enumerate(residues, start=1):
        r = gemmi.Residue()
        r.name = res.name
        r.het_flag = "H"
        r.seqid = gemmi.SeqId(i, " ")
        for a in res:
            r.add_atom(a)
        ch.add_residue(r)
    st[0].add_chain(ch)


def chem_comp_block(codes: list) -> str:
    """_chem_comp rows, which OneDep requires for every modelled component."""
    lines = ["", "loop_", "_chem_comp.id", "_chem_comp.type",
             "_chem_comp.name"]
    for c in codes:
        lines.append(f"{c} non-polymer '{c} placed from the CCD conformer'")
    return "\n".join(lines) + "\n"


def nonpoly_block(entries: list) -> str:
    """_pdbx_entity_nonpoly, the entity declaration for a non-polymer."""
    lines = ["", "loop_", "_pdbx_entity_nonpoly.entity_id",
             "_pdbx_entity_nonpoly.name", "_pdbx_entity_nonpoly.comp_id"]
    for i, (code, label) in enumerate(entries, start=2):
        lines.append(f"{i} '{label}' {code}")
    return "\n".join(lines) + "\n"


def write_cif(st: gemmi.Structure, path: pathlib.Path, codes: list,
              extra: str = "", conditions_mention: str = "") -> None:
    import re
    st2 = st.clone()
    st2.setup_entities()
    doc = st2.make_mmcif_document()
    blk = doc.sole_block()
    blk.name = "SYNTH"
    blk.set_pair("_entry.id", "SYNTH")
    text = doc.as_string()
    for cat in ("_entity.", "_entity_poly.", "_struct_asym.", "_chem_comp."):
        text = re.sub(r"loop_\n(?:" + re.escape(cat) + r"\S+\n)+(?:^(?!loop_|_|#).*\n)*",
                      "", text, flags=re.M)
    seqres = "GSHM" + SEQ + "KLEHHHHHH"
    ann = ANNOTATIONS
    if conditions_mention:
        ann = ann.replace("20% synthetic precipitant.",
                          "20% synthetic precipitant. " + conditions_mention)
    text = (text.rstrip() + "\n" + ENTITY_BLOCK.format(seq=seqres) + ann
            + chem_comp_block(codes)
            + nonpoly_block([(c, f"{c} ligand") for c in codes])
            + extra)
    path.write_text(text)


def _with_symmetry(st: gemmi.Structure) -> gemmi.Structure:
    """Populate cell.images, and assert they are there.

    `StructureFactorCalculatorX.calculate_sf_from_model` builds the symmetry
    copies from `cell.images`, and a Structure assembled in memory has none
    until `setup_cell_images` is called. Without them the calculation raises
    nothing and returns the structure factors of the asymmetric unit alone,
    and the resulting map correlates 0.626 with the true Fc map of the same
    model (see the note in make_synthetic.py). The image count is asserted
    here, at the cause, because the effect otherwise shows only later, in a
    density check.
    """
    st.setup_cell_images()
    expected = len(gemmi.find_spacegroup_by_name(st.spacegroup_hm).operations()
                   .sym_ops) - 1
    got = len(st.cell.images)
    if got != expected:
        raise RuntimeError(
            f"{st.spacegroup_hm} should give {expected} symmetry images, got "
            f"{got}; structure factors computed now would be those of the "
            f"asymmetric unit alone")
    return st


def calc_map_mtz(st_obs: gemmi.Structure, out: pathlib.Path,
                 st_diff_from: gemmi.Structure | None = None,
                 d_min: float = 2.5) -> int:
    """Map coefficients from calculated structure factors.

    FWT/PHWT is Fc of `st_obs`, a noiseless map in which every atom of that
    model sits in density. When `st_diff_from` is given,
    DELFWT/PHDELWT = Fc(st_obs) - Fc(st_diff_from). Otherwise the difference
    columns are zero.
    """
    import numpy as np
    _with_symmetry(st_obs)
    if st_diff_from is not None:
        _with_symmetry(st_diff_from)
    calc = gemmi.StructureFactorCalculatorX(st_obs.cell)
    sg = gemmi.find_spacegroup_by_name(st_obs.spacegroup_hm)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(st_obs.cell)
    mtz.add_dataset("maps")
    for lbl, typ in (("FWT", "F"), ("PHWT", "P"), ("DELFWT", "F"),
                     ("PHDELWT", "P")):
        mtz.add_column(lbl, typ)
    calc2 = (gemmi.StructureFactorCalculatorX(st_diff_from.cell)
             if st_diff_from is not None else None)
    rows = []
    for hkl in gemmi.make_miller_array(st_obs.cell, sg, d_min, 50.0):
        h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
        try:
            sf = calc.calculate_sf_from_model(st_obs[0], (h, k, l))
        except Exception:
            continue
        amp, ph = abs(sf), math.degrees(math.atan2(sf.imag, sf.real))
        damp, dph = 0.0, 0.0
        if calc2 is not None:
            try:
                sf2 = calc2.calculate_sf_from_model(st_diff_from[0], (h, k, l))
                dsf = sf - sf2
                damp = abs(dsf)
                dph = math.degrees(math.atan2(dsf.imag, dsf.real))
            except Exception:
                pass
        rows.append([h, k, l, amp, ph, damp, dph])
    mtz.set_data(__import__("numpy").array(rows, dtype="float32"))
    mtz.write_to_file(str(out))
    return len(rows)


def main() -> int:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                       else pathlib.Path(__file__).parent / "ligand")
    out.mkdir(parents=True, exist_ok=True)

    try:
        ccd = ccdmod.shared()
    except ccdmod.CCDNotFound as e:
        # Exit 2 with a one-line message rather than a traceback. The ligand
        # conformers in this fixture come from the Chemical Component
        # Dictionary, which CCP4 ships and which this script does not
        # download, so on a machine without it there is nothing to build from.
        print(f"cannot build the ligand fixture: {e}", file=sys.stderr)
        return 2
    atp = ccd.get("ATP")
    pg4 = ccd.get("PG4")
    nag = ccd.get("NAG")
    for code, comp in (("ATP", atp), ("PG4", pg4), ("NAG", nag)):
        if comp is None:
            raise SystemExit(f"CCD entry {code} not found; cannot build fixture")

    protein = build()
    # Bound means in contact and not clashing: no atom closer than 2.8 A to the
    # protein, and at least one within 4.5 A. Both conditions are tested on the
    # placed atoms.
    atp_res, atp_d = search_placement(atp, protein, 2.8, 4.5, b_iso=28.0)
    print(f"ATP placed, nearest protein atom {atp_d:.2f} A")

    # The clean model: a complete ATP and a PG4 whose terminal O is not
    # modelled, which is ordinary practice and is not flagged as a wrong
    # compound.
    clean = protein.clone()
    pg4_missing = sorted(pg4.ideal_coords())[-1]
    add_ligand_chain(clean, [atp_res])
    pg4_res, pg4_d = search_placement(pg4, clean, 2.8, 5.0, b_iso=42.0,
                                      skip={pg4_missing})
    print(f"PG4 placed, nearest atom {pg4_d:.2f} A, "
          f"terminal atom {pg4_missing} deliberately unmodelled")
    for ch in clean[0]:
        if ch.name == "L":
            r = gemmi.Residue()
            r.name = "PG4"
            r.het_flag = "H"
            r.seqid = gemmi.SeqId(2, " ")
            for a in pg4_res:
                r.add_atom(a)
            ch.add_residue(r)
    clean.setup_entities()
    write_cif(clean, out / "ligand_clean.cif", ["ATP", "PG4"],
              conditions_mention="Soaked with 5 mM ATP; 10% PEG 400 as "
                                 "cryoprotectant.")

    # One map from the clean model, and one from the model with the ATP
    # removed together with the difference map between the two, so that blob
    # reporting is tested on a blob with a known origin.
    n1 = calc_map_mtz(clean, out / "ligand_maps.mtz")
    no_atp = clean.clone()
    for ch in no_atp[0]:
        if ch.name == "L":
            for i in range(len(ch) - 1, -1, -1):
                if ch[i].name == "ATP":
                    del ch[i]
    n2 = _blob_maps(clean, no_atp, out / "ligand_blob_maps.mtz")

    variants = {}

    def variant(tag: str, fn, codes=("ATP", "PG4"), extra="", note=""):
        st = clean.clone()
        fn(st)
        st.setup_entities()
        write_cif(st, out / f"ligand_{tag}.cif", list(codes), extra=extra,
                  conditions_mention="Soaked with 5 mM ATP; 10% PEG 400 as "
                                     "cryoprotectant.")
        variants[tag] = note

    def _atp_of(st):
        for ch in st[0]:
            for res in ch:
                if res.name == "ATP":
                    return res
        raise RuntimeError("no ATP in the clean fixture")

    def rename_one(st):
        res = _atp_of(st)
        for a in res:
            if a.name == "N6":
                a.name = "X1"
                return
        raise RuntimeError("N6 not present")

    def delete_one(st):
        res = _atp_of(st)
        for i in range(len(res) - 1, -1, -1):
            if res[i].name == "N6":
                del res[i]
                return
        raise RuntimeError("N6 not present")

    def wrong_element(st):
        res = _atp_of(st)
        for a in res:
            if a.name == "PG":
                a.element = gemmi.Element("S")
                return
        raise RuntimeError("PG not present")

    def placeholder(st):
        _atp_of(st).name = "UNL"

    def void(st):
        res, d = search_placement(atp, st, VOID_MIN, VOID_MIN + 8.0,
                                  step=3.0, b_iso=60.0)
        print(f"      void ATP: nearest atom of any symmetry copy {d:.2f} A")
        for ch in st[0]:
            if ch.name == "L":
                r = gemmi.Residue()
                r.name = "ATP"
                r.het_flag = "H"
                r.seqid = gemmi.SeqId(9, " ")
                for a in res:
                    r.add_atom(a)
                ch.add_residue(r)
                return
        raise RuntimeError("no ligand chain")

    def covalent(st):
        """Attach an ethanol along a side chain's CA->CB direction.

        EOH has three heavy atoms. Placing them colinear along the extension of
        the CA->CB vector puts exactly one atom at bonding distance and points
        the rest into solvent, which is the geometry of a covalent
        modification. A small ligand is used because translating a large one
        until one atom reaches bonding distance (an ATP spans 10 Angstrom)
        drives the rest of the molecule through the protein, which plants
        clashes rather than a covalent link. The placement is accepted only
        when exactly one contact is within bonding distance.
        """
        eoh = ccd.get("EOH")
        ns = _neighbour_search(st, radius=6.0)

        def try_attach(ca, cb, seqid):
            vx, vy, vz = cb.x - ca.x, cb.y - ca.y, cb.z - ca.z
            norm = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
            ux, uy, uz = vx / norm, vy / norm, vz / norm
            res = gemmi.Residue()
            res.name = "EOH"
            res.het_flag = "H"
            res.seqid = gemmi.SeqId(seqid, " ")
            for nm, dist in (("O", COVALENT_TARGET),
                             ("C1", COVALENT_TARGET + 1.43),
                             ("C2", COVALENT_TARGET + 1.43 + 1.52)):
                a = gemmi.Atom()
                a.name = nm
                a.element = gemmi.Element(eoh.element_of(nm) or "C")
                a.pos = gemmi.Position(cb.x + ux * dist, cb.y + uy * dist,
                                       cb.z + uz * dist)
                a.b_iso = 35.0
                a.occ = 1.0
                res.add_atom(a)
            # Contacts are counted by the same rule the check applies, so the
            # condition the fixture asserts is the one the check tests.
            close = []
            for a in res:
                for mark in ns.find_atoms(a.pos, "\0", radius=2.4):
                    cra = mark.to_cra(st[0])
                    if cra.chain.name == "L":
                        continue
                    limit = bonding_distance_max(a.element.name,
                                                 cra.atom.element.name)
                    if limit is None:
                        continue
                    d = st.cell.find_nearest_pbc_image(
                        a.pos, cra.atom.pos, mark.image_idx).dist()
                    if 0.1 < d <= limit:
                        close.append((a.name, f"{cra.chain.name}/"
                                              f"{cra.residue.name}"
                                              f"{cra.residue.seqid.num}/"
                                              f"{cra.atom.name}", round(d, 2)))
            return res, close

        # Every side chain is tried until one gives exactly one bonding
        # contact. Extending along CA->CB points into solvent for most residues
        # and into a neighbour for some, so each is tested rather than
        # predicted.
        for ch in st[0]:
            if ch.name == "L":
                continue
            for pres in ch:
                ca = cb = None
                for a in pres:
                    if a.name == "CA":
                        ca = a.pos
                    elif a.name == "CB":
                        cb = a.pos
                if ca is None or cb is None:
                    continue
                res, close = try_attach(ca, cb, 5)
                if len(close) == 1:
                    for lch in st[0]:
                        if lch.name == "L":
                            lch.add_residue(res)
                    print(f"      covalent EOH on {ch.name}/{pres.name}"
                          f"{pres.seqid.num}: one contact, {close[0]}")
                    return
        raise RuntimeError(
            "no side chain gave exactly one bonding contact for the covalent "
            "fixture")

    def inverted(st):
        """Add a NAG that is the mirror image of the CCD conformer.

        Reflecting every atom through a plane preserves every bond length and
        every bond angle exactly, and inverts every stereocentre. It changes
        configuration and nothing else, so the check has to report all of NAG's
        declared centres inverted and nothing else wrong. Swapping two
        substituents at one centre is not used: it moves those two atoms
        relative to the rest of the molecule, which changes the perceived
        bonding and leaves the centre near-planar rather than inverted.
        """
        res, _d = search_placement(nag, st, 3.0, 6.0, step=3.0, b_iso=35.0)
        cx = sum(a.pos.x for a in res) / len(res)
        for a in res:
            a.pos = gemmi.Position(2 * cx - a.pos.x, a.pos.y, a.pos.z)
        for ch in st[0]:
            if ch.name == "L":
                r = gemmi.Residue()
                r.name = "NAG"
                r.het_flag = "H"
                r.seqid = gemmi.SeqId(7, " ")
                for a in res:
                    r.add_atom(a)
                ch.add_residue(r)
                return

    variant("unknown_atom", rename_one, note="ligand.atom_names")
    variant("missing_atom", delete_one, note="ligand.atom_names")
    variant("wrong_element", wrong_element, note="ligand.atom_names")
    variant("placeholder", placeholder, codes=("UNL", "PG4"),
            note="ligand.placeholder_code")
    variant("void", void, note="density: unsupported")
    variant("covalent", covalent, codes=("ATP", "PG4", "EOH"),
            note="ligand.undeclared_link")
    variant("inverted", inverted, codes=("ATP", "PG4", "NAG"),
            note="ligand.chirality")

    # A file with the ligands modelled but no _chem_comp declaration at all.
    st = clean.clone()
    st.setup_entities()
    import re
    doc = st.make_mmcif_document()
    blk = doc.sole_block()
    blk.name = "SYNTH"
    blk.set_pair("_entry.id", "SYNTH")
    text = doc.as_string()
    for cat in ("_entity.", "_entity_poly.", "_struct_asym.", "_chem_comp."):
        text = re.sub(r"loop_\n(?:" + re.escape(cat) + r"\S+\n)+(?:^(?!loop_|_|#).*\n)*",
                      "", text, flags=re.M)
    seqres = "GSHM" + SEQ + "KLEHHHHHH"
    (out / "ligand_undeclared.cif").write_text(
        text.rstrip() + "\n" + ENTITY_BLOCK.format(seq=seqres) + ANNOTATIONS)

    (out / "ligand_notes.md").write_text(
        "# Synthetic ligand fixture notes\n\n"
        "Invented data for the test suite. Not a real experiment.\n\n"
        "Crystals grown at pH 7.0, 293 K, soaked with 5 mM ATP.\n"
        "10% PEG 400 added as cryoprotectant.\n"
        "Wavelength 0.97900 A. Resolution 2.00 A.\n")

    print(f"wrote {out}/ligand_clean.cif and {len(variants)} variants")
    print(f"      ligand_maps.mtz ({n1} reflections), "
          f"ligand_blob_maps.mtz ({n2} reflections)")
    for tag, note in variants.items():
        print(f"      ligand_{tag}.cif -> {note}")
    return 0


def _blob_maps(full: gemmi.Structure, partial: gemmi.Structure,
               out: pathlib.Path, d_min: float = 2.5) -> int:
    """FWT from the partial model, DELFWT = Fc(full) - Fc(partial).

    This reproduces a ligand that is present in the crystal and missing from
    the model: the best map shows the rest of the structure, and the difference
    map carries a positive blob where the ligand belongs.
    """
    import numpy as np
    _with_symmetry(full)
    _with_symmetry(partial)
    sg = gemmi.find_spacegroup_by_name(full.spacegroup_hm)
    cf = gemmi.StructureFactorCalculatorX(full.cell)
    cp = gemmi.StructureFactorCalculatorX(partial.cell)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(full.cell)
    mtz.add_dataset("maps")
    for lbl, typ in (("FWT", "F"), ("PHWT", "P"), ("DELFWT", "F"),
                     ("PHDELWT", "P")):
        mtz.add_column(lbl, typ)
    rows = []
    for hkl in gemmi.make_miller_array(full.cell, sg, d_min, 50.0):
        h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
        try:
            sff = cf.calculate_sf_from_model(full[0], (h, k, l))
            sfp = cp.calculate_sf_from_model(partial[0], (h, k, l))
        except Exception:
            continue
        d = sff - sfp
        rows.append([h, k, l, abs(sfp),
                     math.degrees(math.atan2(sfp.imag, sfp.real)),
                     abs(d), math.degrees(math.atan2(d.imag, d.real))])
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.write_to_file(str(out))
    return len(rows)


if __name__ == "__main__":
    sys.exit(main())
