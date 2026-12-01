#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Rename a candidate dictionary's atoms to the model's own, so it can be
refined against.

`depverdict.ligand.reference` can establish that a candidate dictionary's
targets agree with the archive's reference where the depositor's do not.
REFMAC matches a restraint to an atom by name, and two generators name the
same molecule differently: a model may call its atoms `O01`, `C02`, `S09`,
`N12` where AceDRG calls them `O1`, `C1`, `C2`, `S1`. A candidate is
therefore usable in refinement only once its atoms carry the model's names,
and writing that file is what this module does.

Two properties of the rename protect the atom loop.

`_chem_comp_atom.alt_atom_id` sits in the same loop as `atom_id` and holds
the candidate's own name. A rename of `atom_id` alone would leave every row
naming an atom the reference does not define, so both tags are renamed, and
`ATOM_TAGS` lists every tag in every category that carries an atom name.

The atom count of the output is compared with the reference's before any
check on the names. A postcondition of the form "every atom id in the output
is one the reference defines" is satisfied vacuously by an empty loop, so it
cannot detect the loss of the set.

Hydrogens. The mapping is over heavy atoms, so a row naming a hydrogen, like
any row naming an atom with no counterpart, is dropped, and the count is
reported per loop. The output then matches a model refined without
hydrogens, and REFMAC generates riding hydrogens from the chemistry if
asked. With `strict=True` nothing is written when any row would be dropped.

Scope. Nothing is refined and the model is not touched. Whether the
candidate's targets are better is `reference.compare_candidate`'s question,
and this is the step after it.
"""
from __future__ import annotations

import pathlib

from . import reference as _ref

#: Every loop that names an atom, with the tags holding a name. `alt_atom_id`
#: is listed because it holds the candidate's own name beside `atom_id`.
ATOM_TAGS = {
    "_chem_comp_atom.": ("atom_id", "alt_atom_id"),
    "_chem_comp_bond.": ("atom_id_1", "atom_id_2"),
    "_chem_comp_angle.": ("atom_id_1", "atom_id_2", "atom_id_3"),
    "_chem_comp_tor.": ("atom_id_1", "atom_id_2", "atom_id_3", "atom_id_4"),
    "_chem_comp_chir.": ("atom_id_centre", "atom_id_1", "atom_id_2",
                         "atom_id_3"),
    "_chem_comp_plane_atom.": ("atom_id",),
}


class CannotRetarget(ValueError):
    """Raised when the output would not be usable against the model."""


def _loop_tags(block, prefix):
    """Every tag of `prefix`'s loop, in file order, or None."""
    for item in block:
        if item.loop is not None and item.loop.tags \
                and item.loop.tags[0].startswith(prefix):
            return list(item.loop.tags)
    return None


def retarget(candidate, reference, out_path, *, comp_id: str = "",
             strict: bool = False) -> dict:
    """Write `candidate` with the reference's atom names. Returns a record."""
    import gemmi

    mapping = _ref.map_atoms(_ref.graph(candidate), _ref.graph(reference))
    ref_el, _ = _ref.graph(reference)
    ref_atoms = set(ref_el)
    doc = gemmi.cif.read(str(candidate))
    dropped: dict = {}
    renamed = 0

    for block in doc:
        # the component id, wherever it is written, including the block name
        if comp_id:
            for r in block.find("_chem_comp.", ["id"]):
                r[0] = comp_id
            for r in block.find("_chem_comp.", ["three_letter_code"]):
                r[0] = comp_id
            if block.name.startswith("comp_") and block.name != "comp_list":
                block.name = f"comp_{comp_id}"
        for prefix, tags in ATOM_TAGS.items():
            all_tags = _loop_tags(block, prefix)
            if not all_tags:
                continue
            short = [t.split(".", 1)[1] for t in all_tags]
            tab = block.find(prefix, short)
            present = [t for t in tags if t in short]
            if not present:
                continue
            idx = [short.index(t) for t in present]
            keep, drop_n = [], 0
            for row in tab:
                vals = [gemmi.cif.as_string(row[i]).strip()
                        for i in range(len(short))]
                names = [vals[i] for i in idx]
                if all(n in mapping for n in names):
                    for i in idx:
                        vals[i] = mapping[vals[i]]
                        renamed += 1
                    if comp_id and "comp_id" in short:
                        vals[short.index("comp_id")] = comp_id
                    keep.append(vals)
                else:
                    drop_n += 1
            if drop_n:
                dropped[prefix] = drop_n
            # The loop is rebuilt rather than edited in place, because a
            # textual edit of a CIF can leave a loop whose declared tags
            # and rows disagree and which still parses.
            loop = block.init_loop("", all_tags)
            for vals in keep:
                loop.add_row([gemmi.cif.quote(v) if v else "." for v in vals])

    # `strict` refuses before anything is written, so a caller passing
    # `strict=True` receives either a file with no row dropped or an
    # exception.
    if strict and dropped:
        raise CannotRetarget(
            f"{sum(dropped.values())} row(s) name an atom with no "
            f"counterpart in the reference, by loop: {dropped}. With "
            f"strict=True nothing is written: the reference may carry those "
            f"atoms under other names, and dropping them would silently "
            f"remove restraints the model needs")

    out = pathlib.Path(out_path)
    out.write_text(doc.as_string())
    record = verify_output(out, reference)
    return {"out": str(out), "component": comp_id or "unchanged",
            "atoms_mapped": len(mapping), "ids_rewritten": renamed,
            "rows_dropped": dropped,
            **record,
            "what_this_does_not_establish": (
                "that the targets are better. That is "
                "reference.compare_candidate's question and this is the step "
                "after it. Nor does it refine, nor touch the model.")}


def verify_output(out_path, reference) -> dict:
    """Refuse a retargeted file that is not usable against the reference.

    These are invariants of the transformation rather than properties of
    an input: `map_atoms` refuses a composition mismatch before `retarget`
    can produce a short atom loop from one. The checks are a separate
    function so that a test can call them directly on a constructed file.

    The count is compared first because "every atom id present is one the
    reference defines" is satisfied vacuously by an empty loop.
    """
    import gemmi

    out = pathlib.Path(out_path)
    ref_atoms = set(_ref.graph(reference)[0])
    back = gemmi.cif.read(str(out))
    names, bad, n_atoms = set(), set(), 0
    for block in back:
        for row in block.find("_chem_comp_atom.", ["atom_id"]):
            n_atoms += 1
        for prefix, tags in ATOM_TAGS.items():
            all_tags = _loop_tags(block, prefix)
            if not all_tags:
                continue
            short = [t.split(".", 1)[1] for t in all_tags]
            present = [t for t in tags if t in short]
            if not present:
                continue
            for row in block.find(prefix, present):
                for i in range(len(present)):
                    v = gemmi.cif.as_string(row[i]).strip()
                    if v in (".", "?", ""):
                        continue
                    names.add(v)
                    if v not in ref_atoms:
                        bad.add(v)
    # The count is compared first, because "every name is defined" is
    # vacuously true of an empty loop.
    if n_atoms != len(ref_atoms):
        raise CannotRetarget(
            f"the file written declares {n_atoms} atom(s) and the reference "
            f"defines {len(ref_atoms)}. They are the same molecule, so a "
            f"difference means rows were lost. An empty or short atom loop "
            f"satisfies every name-level check vacuously, which is why this "
            f"is asserted before them")
    if bad:
        raise CannotRetarget(
            f"the file written names {len(bad)} atom(s) the reference does "
            f"not define: {sorted(bad)[:8]}")
    rb, rr = _ref.bonds(out), _ref.bonds(reference)
    if len(rb) != len(rr):
        raise CannotRetarget(
            f"the file written declares {len(rb)} bonds and the reference "
            f"declares {len(rr)}")
    if set(rb) != set(rr):
        raise CannotRetarget(
            f"the file written declares the same NUMBER of bonds as the "
            f"reference and not the same bonds: "
            f"{len(set(rb) ^ set(rr))} differ. The atom names were rewritten "
            f"and the connectivity no longer matches the model")
    return {"atoms_in_output": n_atoms, "bonds_in_output": len(rb),
            "names_in_output": len(names),
            "verified": ("the atom count equals the reference's, every atom "
                         "id is one the reference defines, and the bond SET "
                         "matches the reference's bond for bond")}
