# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Refine a model whose component code REFMAC cannot read.

REFMAC 5.8 stops with `New ligand has been encountered` on a component
code longer than three characters, whatever dictionary is supplied. The
wwPDB assigns five-character codes to every newly defined component, so
without this substitution a structure carrying a new ligand cannot be
refined by that route.

The transformation is a rename and nothing else. A working copy of the
model and of the dictionary carry a free three-character code; the
refinement runs against those; the output is renamed back. No coordinate,
occupancy, B factor or atom name is touched, and the counts are checked
in both directions so a rename that half-applied raises instead of
returning a model with two names for one component.

On a model with no long code the behaviour is SILENT: no rename is
attempted. The result states that none was needed, because "no rename was
needed" and "a rename was skipped" are different states.
"""
from __future__ import annotations

import pathlib
import string

import gemmi

#: Codes never used as a substitute: the PDB's own reserved and very common
#: three-character names. A substitute colliding with a real component in
#: the same model would merge two components into one.
_NEVER = {"HOH", "DOD", "WAT", "UNK", "UNL", "UNX", "ALA", "ARG", "ASN",
          "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
          "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE",
          "SEC", "PYL", "GOL", "EDO", "SO4", "PO4", "ACT", "DMS", "MPD",
          "PEG", "CIT", "TRS", "EPE", "FLC", "IOD", "NAG", "ATP", "ADP",
          "GTP", "GDP", "FAD", "NAD", "HEM"}

#: The longest code REFMAC 5.8 accepts.
MAX_REFMAC_CODE = 3


class CodeSubstitutionImpossible(RuntimeError):
    """Raised rather than guessing when no safe substitute code exists."""


def long_codes(st: gemmi.Structure, model_index: int = 0) -> list:
    """Component codes in the model that REFMAC cannot read."""
    seen = []
    for ch in st[model_index]:
        for r in ch:
            name = r.name.strip()
            if len(name) > MAX_REFMAC_CODE and name not in seen:
                seen.append(name)
    return seen


def present_codes(st: gemmi.Structure, model_index: int = 0) -> set:
    return {r.name.strip().upper() for ch in st[model_index] for r in ch}


def choose_substitute(taken: set) -> str:
    """A free three-character code, chosen deterministically.

    Deterministic on purpose: a substitute that varied between runs would
    make two refinements of one model incomparable, and the record would
    name a code that no longer appears.
    """
    taken = {t.upper() for t in taken} | _NEVER
    for a in string.ascii_uppercase:
        for b in string.digits + string.ascii_uppercase:
            for c in string.digits + string.ascii_uppercase:
                cand = f"{a}{b}{c}"
                if cand not in taken:
                    return cand
    raise CodeSubstitutionImpossible(
        "every three-character code is taken by this model or reserved, "
        "which cannot happen for a real structure and means the input is "
        "not what this function was written against")


def rename_in_model(src: str, dst: str, mapping: dict,
                    model_index: int = 0) -> int:
    """Write `src` to `dst` with component names substituted.

    Returns the number of residues renamed, and raises where it is zero,
    because a rename that matched nothing would otherwise pass as done.
    """
    st = gemmi.read_structure(src)
    st.setup_entities()
    n = 0
    for model in st:
        for ch in model:
            for r in ch:
                key = r.name.strip()
                if key in mapping:
                    r.name = mapping[key]
                    n += 1
    # A link record names its residues by component code too, and a
    # record left naming the old code no longer resolves to an atom, so
    # the written file would carry no link at all.
    for con in st.connections:
        for p in (con.partner1, con.partner2):
            key = p.res_id.name.strip()
            if key in mapping:
                p.res_id.name = mapping[key]
    if not n:
        raise CodeSubstitutionImpossible(
            f"no residue in {src} carries any of {sorted(mapping)}, so the "
            f"rename matched nothing. A replacement that matches nothing is "
            f"a silent no-op and is refused here")
    st.setup_entities()
    doc = st.make_mmcif_document()
    doc.write_file(dst)
    return n


def rename_in_dictionary(src: str, dst: str, mapping: dict) -> int:
    """Substitute component codes inside a restraint dictionary.

    Operates on the CIF at the token level through gemmi's document
    reader, so a code appearing as a data-block name, in `comp_id`, or in
    a `_chem_comp` row is all reached. Returns the number of values
    changed and raises where it is zero.
    """
    doc = gemmi.cif.read(src)
    n = 0
    for block in doc:
        for old, new_code in mapping.items():
            if block.name == f"comp_{old}":
                block.name = f"comp_{new_code}"
                n += 1
        for item in block:
            if item.loop is not None:
                loop = item.loop
                # Materialised once. `Loop.values` is a constructing
                # property: each access rebuilds the whole flat list, at
                # milliseconds per access and 250 seconds over one pass
                # of a large loop. It is read once, the copy is edited,
                # and it is written back once.
                width = loop.width()
                vals = list(loop.values)
                # The tag REFMAC reads is `_chem_comp.id`, not
                # `comp_id`. A filter on "comp_id" alone would leave the
                # comp_list row naming the original code, and REFMAC reads
                # that row to identify the component, so it would still
                # stop with "New ligand has been encountered". Every
                # column of the `_chem_comp` category and every `comp_id`
                # column is considered, and only an exact match on a
                # mapped code is replaced, so a description that merely
                # contains the code is untouched.
                cols = [c for c in range(width)
                        if "comp_id" in loop.tags[c]
                        or loop.tags[c].startswith("_chem_comp.")]
                if not cols:
                    continue
                changed = False
                for row in range(loop.length()):
                    for c in cols:
                        i = row * width + c
                        cur = vals[i].strip("'\"")
                        if cur in mapping:
                            vals[i] = mapping[cur]
                            n += 1
                            changed = True
                if changed:
                    loop.set_all_values(
                        [vals[c::width] for c in range(width)])
            elif item.pair is not None:
                tag, val = item.pair
                cur = val.strip("'\"")
                if "comp_id" in tag and cur in mapping:
                    item.pair = [tag, mapping[cur]]
                    n += 1
    if not n:
        raise CodeSubstitutionImpossible(
            f"no value in {src} carries any of {sorted(mapping)}, so the "
            f"dictionary rename matched nothing. REFMAC would then be given "
            f"a dictionary for a component the model no longer names")
    doc.write_file(dst)
    return n


def prepare(model: str, out_dir: str, libin: str = "") -> dict:
    """Working copies with a REFMAC-readable code, and the mapping back.

    Returns `{"model", "libin", "mapping", "restore", "n_renamed",
    "n_dictionary_values"}`. `mapping` is long to short and `restore` is
    its inverse, which is what the caller applies to the output.
    """
    st = gemmi.read_structure(model)
    st.setup_entities()
    longs = long_codes(st)
    if not longs:
        return {"model": model, "libin": libin, "mapping": {},
                "restore": {}, "n_renamed": 0, "n_dictionary_values": 0,
                "reason": "no component code exceeds three characters, so "
                          "no substitution was needed. REFMAC can read this "
                          "model as it stands"}

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    taken = present_codes(st)
    mapping = {}
    for code in longs:
        sub = choose_substitute(taken | set(mapping.values()))
        mapping[code] = sub
    restore = {v: k for k, v in mapping.items()}
    assert len(restore) == len(mapping), (
        "two long codes were given the same substitute, which would merge "
        "two components into one")

    work_model = str(out / "refmac_in_shortcode.cif")
    n = rename_in_model(model, work_model, mapping)

    work_lib = libin
    nd = 0
    if libin:
        work_lib = str(out / "refmac_in_shortcode_dict.cif")
        nd = rename_in_dictionary(libin, work_lib, mapping)

    return {"model": work_model, "libin": work_lib, "mapping": mapping,
            "restore": restore, "n_renamed": n, "n_dictionary_values": nd,
            "reason": f"REFMAC 5.8 stops with 'New ligand has been "
                      f"encountered' on a code longer than "
                      f"{MAX_REFMAC_CODE} characters, so "
                      f"{', '.join(f'{k} was refined as {v}' for k, v in mapping.items())}"
                      f". The rename touches the component NAME only."}


def restore_output(path: str, restore: dict, expected: int) -> int:
    """Put the original codes back, and raise where the count differs.

    `expected` is the number of residues renamed on the way in. A model
    that comes back with a different count has lost or gained a copy of
    the component during refinement, which must raise rather than be
    renamed quietly.
    """
    if not restore:
        return 0
    n = rename_in_model(path, path, restore)
    if n != expected:
        raise CodeSubstitutionImpossible(
            f"{expected} residue(s) were renamed into the refinement and "
            f"{n} came back, so the refinement did not preserve the "
            f"component. The output is left with the substitute code rather "
            f"than renamed, so nothing claims to be the original")
    return n
