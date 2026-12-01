# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a refinement changed beyond what it was asked to change.

A refinement takes its instructions from what its parameter file says and
also from what the file leaves out. A run whose strategy line is omitted
takes the program's default, which may refine sites, displacement
parameters and occupancies across the whole model while the work in hand
concerns one ligand. Checks made afterwards at the ligand do not show
that, so this module compares the whole model against what it was.

The reference is the starting model, not the previous iteration. The
delivery path compares against the deposited model, because a
difference-from-last-iteration check cannot see a change older than the
last iteration.

The comparison is against an input, not against a standard. Nothing
here says a change is wrong. It reports that a change happened outside
the set the caller declared, which is what a depositor needs to know
before sending a model believed to be edited in one place.

A nomenclature flip is not a change. The aromatic rings of
phenylalanine and tyrosine, and the terminal groups of aspartate,
glutamate and arginine, carry pairs of atoms that are chemically
indistinguishable. A refinement may swap their names freely, which moves
`CD1` to where `CD2` was and reads as two atoms moving about 2.4 A while
the ring occupies the same volume. Counted as changes they would
outnumber the real ones: in one refined entry 40 atoms across 16
residues were flips. They are detected, counted and reported
separately, because a flip is still a difference a depositor may want
to know about.

An exchange that also shifted is not exempted. A refinement can flip a
carboxylate and move the side chain, so that the oxygens land near
where each other were rather than exactly there. Those are reported in
their own category and stay in the moved count, because a looser flip
threshold would also exempt genuine motion of the same size.
"""
from __future__ import annotations

import math

import gemmi

#: Pairs whose two members are chemically equivalent, so exchanging
#: their names is a renaming and not a motion. Keyed by residue name.
#: These are the standard IUPAC ambiguities the wwPDB itself normalises.
EQUIVALENT_PAIRS = {
    "PHE": [("CD1", "CD2"), ("CE1", "CE2"),
            ("HD1", "HD2"), ("HE1", "HE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2"),
            ("HD1", "HD2"), ("HE1", "HE2")],
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "ARG": [("NH1", "NH2"),
            ("HH11", "HH21"), ("HH12", "HH22")],
}

#: Pairs that are not nomenclature-neutral, reported separately.
#:
#: `iotbx.pdb.hierarchy.flip_symmetric_amino_acids` decides the table
#: above on a dihedral, because those groups carry a true two-fold. It
#: decides these on a chiral volume, under its own comment "even less
#: symmetric flips - based on chirals", with a threshold rather than
#: unconditionally.
#:
#: Exchanging these names inverts the chirality at the atom below them,
#: and MolProbity's chi angles are defined on CG1 and CD1, so the archive
#: scores a different rotamer after the swap. They are therefore
#: detected and reported in their own category, and they stay in the
#: moved count.
CHIRAL_PAIRS = {
    "VAL": [("CG1", "CG2"),
            ("HG11", "HG21"), ("HG12", "HG22"), ("HG13", "HG23")],
    "LEU": [("CD1", "CD2"),
            ("HD11", "HD21"), ("HD12", "HD22"), ("HD13", "HD23")],
}

#: A move at or above this is reported. Below it a refinement is
#: settling rather than moving, and the smaller moves are reported as a
#: distribution in bands.
MOVED_A = 1.0

#: An occupancy difference at or above this is reported.
#:
#: Compared with a tolerance, because occupancies are stored as float32
#: and a two-decimal edit does not survive the round trip exactly:
#: 1.00 -> 0.99 reads back as a difference of 0.00999999, and a bare
#: `>= 0.01` is false for it. Measured over the 100 possible one-unit
#: edits, 73 are missed that way, among them 1.00 -> 0.99, 0.80 -> 0.79,
#: 0.75 -> 0.74 and 0.50 -> 0.49, which are the commonest occupancy
#: values in a deposition.
OCC_DELTA = 0.01

#: The float32 slack allowed when comparing against OCC_DELTA. It covers
#: the round-trip error only: gemmi's mmCIF writer round-trips an
#: occupancy to within 4.9e-07, and float32 epsilon near 1.0 is 9.5e-09,
#: so this is several orders above both and several below the smallest
#: edit made in practice.
OCC_EPS = 1e-6

#: A B-factor difference at or above this is reported.
#:
#: A run whose strategy line is omitted takes the program's default,
#: and that default refines sites, ADPs and occupancies, so B factors
#: are compared along with the other two.
#:
#: Reported as a count, a maximum and a fraction, and not as a verdict:
#: a refinement legitimately adjusts every B, so a non-zero count is
#: expected and only its size is informative.
B_DELTA = 1.0

#: Two atoms this close are the same position for the purpose of
#: deciding a flip.
SAME_POSITION_A = 0.3

#: Residue names that are water. "HOH" alone misses DOD, which is
#: ordinary in a neutron structure, and WAT.
_WATER_CODES = {"HOH", "DOD", "WAT", "H2O", "D2O"}

#: A pair whose members land this much closer to each other's old
#: positions than to their own has exchanged places, even though it did
#: not land within SAME_POSITION_A.
#:
#: The second, relative criterion covers a refinement that flips a
#: carboxylate and also shifts the side chain, so that the oxygens land
#: near where each other were rather than exactly there. In one measured
#: case five GLU carboxylates moved 2.0 to 2.3 A while landing 0.20 to
#: 0.59 A from the partner's old position, and one of the five met the
#: strict threshold.
#:
#: These are reported in their own category and stay in the moved
#: count. A looser SAME_POSITION_A would cover them and would also hide
#: genuine motion of the same size.
NEAR_FLIP_RATIO = 0.5


def _altloc(at) -> str:
    """An atom's altloc as a comparable string.

    gemmi returns `'\x00'` for a blank altloc in both mmCIF and PDB, so
    `at.altloc or ""` does not give an empty string. The NUL is mapped
    to `""` here so that keys compare.
    """
    a = at.altloc
    if not a or a == "\x00":
        return ""
    return a.strip()


def _index(st):
    """(atoms of the first model by key, number of models).

    The key includes the insertion code. Residues 1 and 1A of the same
    name are different residues, and without the icode the later would
    overwrite the earlier and atoms would leave the comparison without
    appearing in the only-in-one-model counts.
    """
    out = {}
    n_models = 0
    for model in st:
        n_models += 1
    for model in st:
        for ch in model:
            for res in ch:
                icode = (res.seqid.icode or "").strip()
                for at in res:
                    key = (ch.name, res.seqid.num, icode, res.name,
                           at.name.strip(), _altloc(at))
                    out[key] = at
        break
    return out, n_models


def _flipped_residues(before, after, table=None) -> set:
    """Residues whose equivalent atom pair exchanged names.

    Decided on position, not on distance moved. A pair has flipped when
    each member lands where the other one was, within
    `SAME_POSITION_A`. A residue that genuinely rotated does not satisfy
    that, because its atoms land where neither was.
    """
    # Bucketed by residue and altloc, keyed by atom name within it.
    # Bucketing on the residue alone would collapse alternate
    # conformations, so that one conformer's atoms stood for every
    # conformer of the residue.
    #
    # key is (chain, seqnum, icode, resname, atomname, altloc).
    table = EQUIVALENT_PAIRS if table is None else table
    by_res_before, by_res_after = {}, {}
    for key, at in before.items():
        by_res_before.setdefault(key[:4] + (key[5],), {})[key[4]] = at
    for key, at in after.items():
        by_res_after.setdefault(key[:4] + (key[5],), {})[key[4]] = at

    flipped = set()
    for rkey, atoms_b in by_res_before.items():
        pairs = table.get(rkey[3])
        if not pairs:
            continue
        atoms_a = by_res_after.get(rkey)
        if not atoms_a:
            continue
        for n1, n2 in pairs:
            if not all(n in atoms_b and n in atoms_a for n in (n1, n2)):
                continue
            swapped = (atoms_b[n1].pos.dist(atoms_a[n2].pos)
                       < SAME_POSITION_A
                       and atoms_b[n2].pos.dist(atoms_a[n1].pos)
                       < SAME_POSITION_A)
            same = (atoms_b[n1].pos.dist(atoms_a[n1].pos)
                    < SAME_POSITION_A)
            if swapped and not same:
                flipped.add(rkey)
    return flipped


def compare(before_path: str, after_path: str,
            intended: str | None = None,
            moved_a: float = MOVED_A,
            occ_delta: float = OCC_DELTA) -> dict:
    """What changed between two models, split by whether it was intended.

    `intended` is a residue name, usually the ligand's component code.
    Everything carrying that name is the declared work; everything else
    is reported as unintended. With `intended` unset every change is
    reported, which is the right default for a caller who has not said
    what they meant to change.

    The result is not a verdict. A refinement legitimately settles the
    whole model, and a side chain that moved may be an improvement. The
    record states what moved, so that a caller can say whether it was
    meant.
    """
    b = gemmi.read_structure(before_path)
    a = gemmi.read_structure(after_path)
    b.setup_entities()
    a.setup_entities()
    B, n_models_b = _index(b)
    A, n_models_a = _index(a)

    common = set(B) & set(A)
    only_before = sorted(set(B) - common)
    only_after = sorted(set(A) - common)

    # True nomenclature flips, which are renamings and not motion.
    flipped = _flipped_residues(B, A, EQUIVALENT_PAIRS)
    flip_atoms = {k for k in common
                  if k[:4] + (k[5],) in flipped
                  and any(k[4] in pair
                          for pair in EQUIVALENT_PAIRS.get(k[3], []))}

    # Near-flips: an exchange that also shifted. Counted as moved, and
    # reported separately so that the record explains why carboxylate
    # oxygens appear among the moved atoms.
    near_flip = []
    for rname, pairs in EQUIVALENT_PAIRS.items():
        for n1, n2 in pairs:
            for k in common:
                if k[3] != rname or k[4] != n1:
                    continue
                k2 = k[:4] + (n2, k[5])
                if k2 not in common:
                    continue
                same = B[k].pos.dist(A[k].pos)
                cross = B[k].pos.dist(A[k2].pos)
                if (same >= moved_a and cross < same * NEAR_FLIP_RATIO
                        and k not in flip_atoms):
                    near_flip.append((f"{k[0]}/{k[3]}{k[1]}{k[2]}",
                                      round(same, 2), round(cross, 2)))

    # Chiral-pair exchanges are not exempted from the moved count. They
    # are detected so that a reader can see them, and they stay in
    # `moved` because the archive scores a different rotamer after one.
    chiral = _flipped_residues(B, A, CHIRAL_PAIRS)
    chiral_atoms = {k for k in common
                    if k[:4] + (k[5],) in chiral
                    and any(k[4] in pair
                            for pair in CHIRAL_PAIRS.get(k[3], []))}

    # Every displacement outside a true flip is kept, so that the
    # distribution under the threshold can be reported. A count alone
    # does not distinguish a model in which nothing moved from one in
    # which many atoms moved almost far enough.
    moved, occ_changed, moved_all, b_changed = [], [], [], []
    for k in common:
        d = B[k].pos.dist(A[k].pos)
        if k not in flip_atoms:
            moved_all.append((k, round(d, 3)))
        if d >= moved_a and k not in flip_atoms:
            moved.append((k, round(d, 3)))
        if abs(B[k].occ - A[k].occ) >= occ_delta - OCC_EPS:
            occ_changed.append((k, round(B[k].occ, 3), round(A[k].occ, 3)))
        db = abs(B[k].b_iso - A[k].b_iso)
        if db >= B_DELTA:
            b_changed.append((k, round(db, 2)))

    def split(rows):
        if intended is None:
            return [], rows
        want = intended.strip().upper()
        return ([r for r in rows if r[0][3].strip().upper() == want],
                [r for r in rows if r[0][3].strip().upper() != want])

    moved_in, moved_out = split(moved)
    _all_in, moved_all_out = split(moved_all)
    occ_in, occ_out = split(occ_changed)
    # Water by any of its codes. "HOH" alone would leave a DOD (heavy
    # water, routine in neutron structures) or a WAT out of the water
    # count.
    water_occ = [r for r in occ_out if r[0][3] in _WATER_CODES]

    # The declared component must exist, or nothing was separated.
    #
    # `split` partitions on the residue name. A component that is in
    # neither model matches nothing, so the intended side is empty and
    # the unintended side holds whatever else changed. With nothing else
    # changed that is 0 and 0, which would read as clean although the
    # declared work was never located. A mistyped code, a component
    # renamed between the two files, and a code other than the one in
    # the file all produce it.
    #
    # The two sides are counted separately, because present-in-one is a
    # different and legitimate state: a component added or removed by
    # the operation itself.
    want = intended.strip().upper() if intended else None
    n_before = sum(1 for k in B if k[3].strip().upper() == want) if want else 0
    n_after = sum(1 for k in A if k[3].strip().upper() == want) if want else 0

    return {
        "before": before_path,
        "after": after_path,
        "intended_component": intended,
        "intended_atoms_before": n_before,
        "intended_atoms_after": n_after,
        # Not a verdict on the work: whether this comparison had a
        # subject at all.
        "intended_component_absent": bool(intended) and not n_before
                                     and not n_after,
        "atoms_compared": len(common),
        # Listed by residue as well as by atom. The atom lists are
        # capped at 20, and a cap drops whatever sorts last, which can be
        # the whole of a second component. The residue lists are complete.
        "atoms_only_in_before": [list(k) for k in only_before[:20]],
        "atoms_only_in_after": [list(k) for k in only_after[:20]],
        "atom_list_cap": 20,
        "atoms_only_in_before_truncated": len(only_before) > 20,
        "atoms_only_in_after_truncated": len(only_after) > 20,
        "residues_only_in_before": sorted(
            {f"{k[0]}/{k[3]}{k[1]}{k[2]}" for k in only_before}),
        "residues_only_in_after": sorted(
            {f"{k[0]}/{k[3]}{k[1]}{k[2]}" for k in only_after}),
        # Near-flips, then the B-factor counts (the default strategy also
        # refines B factors), then the models the comparison saw. Only
        # the first model is examined, so for a multi-model file
        # `atoms_compared` is a denominator over that model alone.
        "near_flips": sorted(set(near_flip)),
        "n_near_flips": len(set(near_flip)),
        "near_flip_ratio": NEAR_FLIP_RATIO,
        "b_threshold": B_DELTA,
        "n_b_changed": len(b_changed),
        "b_changed_max": max((d for _k, d in b_changed), default=0.0),
        "b_changed_fraction": (round(len(b_changed) / len(common), 3)
                               if common else 0.0),
        "models_in_before": n_models_b,
        "models_in_after": n_models_a,
        "models_compared": 1,
        # Chiral-pair exchanges, counted and not exempted.
        "chiral_pair_residues": sorted(
            f"{k[0]}/{k[3]}{k[1]}{k[2]}" for k in chiral),
        "n_chiral_pair_residues": len(chiral),
        "n_atoms_in_chiral_pairs": len(chiral_atoms),
        "n_only_in_before": len(only_before),
        "n_only_in_after": len(only_after),
        "moved_threshold_A": moved_a,
        "same_position_A": SAME_POSITION_A,
        "moved_intended": len(moved_in),
        "moved_unintended": len(moved_out),
        # The distribution beside the count. A count reports how many
        # crossed a line, and an operation that moves many atoms partway
        # reports zero. These bands are over the unintended set only.
        "moved_unintended_bands": {
            "0.25-0.50": sum(1 for _k, d in moved_all_out
                             if 0.25 <= d < 0.50),
            "0.50-0.75": sum(1 for _k, d in moved_all_out
                             if 0.50 <= d < 0.75),
            "0.75-1.00": sum(1 for _k, d in moved_all_out
                             if 0.75 <= d < moved_a),
            "over_threshold": sum(1 for _k, d in moved_all_out
                                  if d >= moved_a),
        },
        "moved_unintended_worst": sorted(
            ([list(k), d] for k, d in moved_out),
            key=lambda x: -x[1])[:10],
        "occupancy_threshold": occ_delta,
        "occupancy_changed_intended": len(occ_in),
        "occupancy_changed_unintended": len(occ_out),
        "water_occupancy_changed": len(water_occ),
        "name_flips": sorted(f"{k[0]}/{k[2]}{k[1]}" for k in flipped),
        "n_name_flips": len(flipped),
        "n_atoms_in_flips": len(flip_atoms),
        "what_this_does_not_establish":
            "that an unintended change is WRONG. A refinement settles "
            "the whole model and a side chain that moved may be an "
            "improvement. This reports what moved outside the declared "
            "set so a caller can say whether they meant it, and it "
            "cannot say whether the declared set was the right one.",
    }


def summarise(result: dict) -> str:
    """One readable block, leading with the number that matters."""
    L = [f"compared {result['atoms_compared']} atom(s) present in both"]
    # The absent-component line leads, because it bears on every number
    # under it. A comparison whose declared component is in neither model
    # separated nothing, so a zero on the unintended side means only that
    # nothing else changed.
    if result.get("intended_component_absent"):
        L.append(
            f"DECLARED COMPONENT NOT FOUND: "
            f"{result['intended_component']!r} is in neither model, so "
            f"nothing was separated and the counts below describe the "
            f"whole model rather than the work. Check the component "
            f"code against the file.")
    if result["intended_component"]:
        L.append(f"declared work: {result['intended_component']}")
        L.append(f"  moved >= {result['moved_threshold_A']} A   "
                 f"intended {result['moved_intended']}, "
                 f"UNINTENDED {result['moved_unintended']}")
        L.append(f"  occupancy changed      "
                 f"intended {result['occupancy_changed_intended']}, "
                 f"UNINTENDED {result['occupancy_changed_unintended']} "
                 f"(water {result['water_occupancy_changed']})")
    else:
        L.append("NO INTENDED COMPONENT DECLARED, so every change is "
                 "reported as unintended. Pass the component code to "
                 "separate the work from the rest.")
        L.append(f"  moved >= {result['moved_threshold_A']} A: "
                 f"{result['moved_unintended']}")
        L.append(f"  occupancy changed: "
                 f"{result['occupancy_changed_unintended']}")
    # The lines below are part of the answer. The counts above do not
    # distinguish a model that did not move from one that moved almost
    # far enough.
    _b = result["moved_unintended_bands"]
    if any(_b[k] for k in ("0.25-0.50", "0.50-0.75", "0.75-1.00")):
        L.append(f"  below the {result['moved_threshold_A']} A threshold: "
                 f"{_b['0.75-1.00']} atom(s) at 0.75-1.00, "
                 f"{_b['0.50-0.75']} at 0.50-0.75, "
                 f"{_b['0.25-0.50']} at 0.25-0.50. At 2 A a 0.9 A "
                 f"side-chain displacement can change a rotamer.")
    if result.get("n_near_flips"):
        _n = result["near_flips"]
        L.append(f"  of the moves above, {result['n_near_flips']} are "
                 f"EXCHANGES THAT ALSO SHIFTED: each atom landed nearer "
                 f"the partner's old position than its own, but outside "
                 f"the {result.get('same_position_A', SAME_POSITION_A)} A "
                 f"flip threshold. Counted as moved deliberately. "
                 + "; ".join(f"{r} moved {a} A, {b} A from the partner's "
                             f"old position" for r, a, b in _n[:4]))
    if result.get("n_chiral_pair_residues"):
        L.append(f"  CHIRAL-PAIR EXCHANGES: "
                 f"{result['n_chiral_pair_residues']} residue(s), "
                 f"{result['n_atoms_in_chiral_pairs']} atom(s). These are "
                 f"NOT counted as renamings: exchanging VAL CG1/CG2 or "
                 f"LEU CD1/CD2 inverts the chirality below them and "
                 f"MolProbity scores a different rotamer. "
                 f"{', '.join(result['chiral_pair_residues'][:8])}")
    if result.get("n_b_changed"):
        L.append(f"  B factors changed on {result['n_b_changed']} atom(s), "
                 f"{result['b_changed_fraction']:.1%} of those compared, "
                 f"largest {result['b_changed_max']} A^2. A default "
                 f"strategy refines ADPs, so this is expected; its size "
                 f"is the information.")
    if result.get("models_in_before", 1) > 1 or \
            result.get("models_in_after", 1) > 1:
        L.append(f"  ONLY MODEL 1 WAS COMPARED, of "
                 f"{result['models_in_before']} before and "
                 f"{result['models_in_after']} after. Every atom past it "
                 f"is unexamined and the counts above are over that "
                 f"fraction.")
    if result.get("atoms_only_in_before_truncated") or \
            result.get("atoms_only_in_after_truncated"):
        L.append(f"  the atom lists are capped at "
                 f"{result['atom_list_cap']}; the residues are listed in "
                 f"full: only in before "
                 f"{', '.join(result['residues_only_in_before'][:10])}"
                 + (" ..." if len(result['residues_only_in_before']) > 10
                    else ""))
    if result["n_name_flips"]:
        L.append(f"  name flips: {result['n_name_flips']} residue(s), "
                 f"{result['n_atoms_in_flips']} atom(s), NOT counted as "
                 f"moved: {', '.join(result['name_flips'][:8])}")
    if result["n_only_in_before"] or result["n_only_in_after"]:
        L.append(f"  atoms only in before: {result['n_only_in_before']}, "
                 f"only in after: {result['n_only_in_after']}")
    for k, d in result["moved_unintended_worst"][:5]:
        L.append(f"     {k[0]}/{k[2]}{k[1]} {k[3]} moved {d} A")
    L.append("WHAT THIS DOES NOT ESTABLISH: "
             + result["what_this_does_not_establish"])
    return "\n".join(L)
