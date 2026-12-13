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


def library_codes(root) -> set:
    """Every component code the CCP4 monomer library at `root` defines.

    The library holds a component as `<first letter>/<CODE>.cif`, or as
    `<first letter>/<CODE>_<CODE>.cif` for a code that is a reserved
    device name on Windows, so the code is the file stem up to its first
    underscore. Raises `CodeSubstitutionImpossible` where `root` is not a
    readable library or lists nothing: a substitute that cannot be shown
    to be absent from the library the refinement program reads could be
    one of its entries.
    """
    r = pathlib.Path(str(root)) if root else None
    out: set = set()
    try:
        for d in (r.iterdir() if r is not None else ()):
            if d.is_dir() and len(d.name) == 1:
                out.update(f.name[:-4].split("_")[0].upper()
                           for f in d.iterdir() if f.name.endswith(".cif"))
    except OSError as exc:
        raise CodeSubstitutionImpossible(
            f"the monomer library at {root} could not be listed ({exc}), so "
            f"no substitute code can be shown to be absent from it") from exc
    if not out:
        raise CodeSubstitutionImpossible(
            f"no component file was found under {root}, so no substitute "
            f"code can be shown to be absent from the monomer library the "
            f"refinement program reads")
    return out


def _library_entries(root, codes, dst: str) -> None:
    """Write to `dst` one dictionary holding the monomer library's entry
    for each of `codes`, with its `comp_list` row. Raises
    `CodeSubstitutionImpossible` where an entry cannot be found or holds
    no `comp_<CODE>` block or no `comp_list` row for the code, so a
    substitute is never left naming nothing."""
    from ..ligand.ccd import library_file
    tags = ["id", "three_letter_code", "name", "group", "number_atoms_all",
            "number_atoms_nh", "desc_level"]
    out = gemmi.cif.Document()
    loop = out.add_new_block("comp_list").init_loop("_chem_comp.", tags)
    for code in codes:
        p = library_file(root, code)
        doc = gemmi.cif.read(str(p)) if p is not None else None
        blk = doc.find_block(f"comp_{code}") if doc is not None else None
        lst = doc.find_block("comp_list") if doc is not None else None
        rows = ([list(r) for r in lst.find("_chem_comp.", tags)
                 if gemmi.cif.as_string(r[0]).strip().upper()
                 == code.upper()] if lst is not None else [])
        if blk is None or len(rows) != 1:
            raise CodeSubstitutionImpossible(
                f"the monomer library at {root} lists {code} and its entry "
                f"does not hold one comp_list row and a comp_{code} block, "
                f"so the substitute would name nothing the program knows")
        loop.add_row(rows[0])
        out.add_copied_block(blk)
    out.write_file(dst)


def refinement_library_codes() -> tuple:
    """(codes, path) of the monomer library the refinement program reads
    (`geometry.library.chosen`). Raises `CodeSubstitutionImpossible`
    where no library is available."""
    try:
        from ..geometry import library as _lib
        root = _lib.chosen()["path"]
    except Exception as exc:                                  # noqa: BLE001
        raise CodeSubstitutionImpossible(
            f"the monomer library the refinement program reads could not "
            f"be located ({type(exc).__name__}: {exc}), so no substitute "
            f"code can be shown to be absent from it") from exc
    return library_codes(root), str(root)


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
    pairs: list = []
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
                    pairs.append((tag, mapping[cur]))
        # Through the block: `Item.pair` has no setter in this gemmi.
        for tag, value in pairs:
            block.set_pair(tag, value)
            n += 1
        pairs.clear()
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
    # A SUBSTITUTE IS FREE ONLY IF THE REFINEMENT PROGRAM KNOWS NOTHING BY
    # THAT NAME: not a code of this model, not an entry of the monomer
    # library it reads, and not a component the run's dictionary defines.
    # A library entry under the substitute's name is a different compound;
    # the program then restrains the component to that entry, renames its
    # hydrogens to that entry's names, or stops on a name clash.
    lib_codes, lib_path = refinement_library_codes()
    dict_codes: set = set()
    if libin:
        from .. import dictionaries as _dicts
        dict_codes = {str(c).upper() for c in _dicts.components_in(str(libin))}
    taken = present_codes(st) | lib_codes | dict_codes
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

    # A LONG CODE THE MONOMER LIBRARY DEFINES, and the run's dictionary
    # does not, is carried under its substitute: the program looks the
    # substitute up, so the library's own entry for the long code is
    # copied into the working dictionary and renamed with the rest.
    # Without it the substitute names nothing the program knows.
    from_library = sorted(c for c in longs
                          if c.upper() in lib_codes
                          and c.upper() not in dict_codes)
    src_lib = libin
    if from_library:
        carried = str(out / "refmac_in_shortcode_library_entries.cif")
        _library_entries(lib_path, from_library, carried)
        if libin:
            from .. import dictionaries as _dicts
            merged = str(out / "refmac_in_shortcode_merged.cif")
            _dicts.merge([str(libin), carried], merged)
            src_lib = merged
        else:
            src_lib = carried

    work_lib = libin
    nd = 0
    if src_lib:
        work_lib = str(out / "refmac_in_shortcode_dict.cif")
        nd = rename_in_dictionary(src_lib, work_lib, mapping)

    return {"model": work_model, "libin": work_lib, "mapping": mapping,
            "restore": restore, "n_renamed": n, "n_dictionary_values": nd,
            "carried_from_the_monomer_library": from_library,
            "substitutes_exclude": {
                "codes_of_this_model": len(present_codes(st)),
                "monomer_library": lib_path,
                "monomer_library_codes": len(lib_codes),
                "codes_the_runs_dictionary_defines": len(dict_codes)},
            "reason": f"REFMAC 5.8 stops with 'New ligand has been "
                      f"encountered' on a code longer than "
                      f"{MAX_REFMAC_CODE} characters, so "
                      f"{', '.join(f'{k} was refined as {v}' for k, v in mapping.items())}"
                      f". The rename touches the component NAME only."}


def _is_code_tag(tag: str) -> bool:
    """Whether the values under mmCIF `tag` are component codes: every
    `*comp_id` and `*mon_id` column, and `_chem_comp.id`."""
    t = tag.lower()
    return (t.endswith("comp_id") or t.endswith("mon_id")
            or t == "_chem_comp.id")


def rename_in_coordinates(src: str, dst: str, mapping: dict) -> int:
    """Substitute component codes in a coordinate file at the token level.

    Only values under a component-code tag (`_is_code_tag`) that equal a
    mapped code exactly are replaced. Every other category, including
    those a structure reader does not carry (the refinement program's
    statement about its U values, `_ccp4_refine_tls.details`, among them),
    is written back as read. Returns the number of values changed.
    """
    doc = gemmi.cif.read(src)
    n = 0
    pairs: list = []
    for block in doc:
        for item in block:
            if item.loop is not None:
                loop = item.loop
                width = loop.width()
                cols = [c for c in range(width) if _is_code_tag(loop.tags[c])]
                if not cols:
                    continue
                # Materialised once; `Loop.values` rebuilds the flat list
                # on every access (see `rename_in_dictionary`).
                vals = list(loop.values)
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
                if _is_code_tag(tag) and cur in mapping:
                    pairs.append((tag, mapping[cur]))
        # A pair is rewritten through its block: `Item.pair` has no
        # setter in the gemmi this package runs with.
        for tag, value in pairs:
            block.set_pair(tag, value)
            n += 1
        pairs.clear()
    doc.write_file(dst)
    return n


def _residues_named(path: str, codes) -> int:
    st = gemmi.read_structure(str(path))
    want = set(codes)
    return sum(1 for model in st for ch in model for r in ch
               if r.name.strip() in want)


def restore_output(path: str, restore: dict, expected: int) -> int:
    """Put the original codes back, and raise where the count differs.

    `expected` is the number of residues renamed on the way in. A model
    that comes back with a different count has lost or gained a copy of
    the component during refinement, which must raise rather than be
    renamed quietly.

    The rename is made in the refinement program's own file, value by
    value (`rename_in_coordinates`), and not by rewriting the file from a
    parsed structure: a structure reader drops categories it does not
    carry, and the TLS handling that follows reads the program's statement
    about its U values from one of them.
    """
    if not restore:
        return 0
    n = _residues_named(path, restore)
    if n != expected:
        raise CodeSubstitutionImpossible(
            f"{expected} residue(s) were renamed into the refinement and "
            f"{n} came back, so the refinement did not preserve the "
            f"component. The output is left with the substitute code rather "
            f"than renamed, so nothing claims to be the original")
    rename_in_coordinates(path, path, restore)
    left = _residues_named(path, restore)
    back = _residues_named(path, set(restore.values()))
    if left or back < n:
        raise CodeSubstitutionImpossible(
            f"after the rename {left} residue(s) still carry a substitute "
            f"code and {back} carry an original one, against {n} renamed "
            f"back, so the restore is incomplete")
    return n
