# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Carry a deposition's annotation across a refinement.

A refinement program writes coordinates. It does not write a deposition.
When an annotated PDBx/mmCIF file is refined with REFMAC and the result is
counted over the coordinate block, which is the block a deposition is, the
input carries 64 mmCIF categories and the output carries 14, of which 10
are shared. Among the 54 dropped are `_entity`, `_entity_poly`,
`_exptl_crystal_grow`, `_diffrn_source`, `_struct_ref`, `_citation`,
`_audit_author` and `_pdbx_database_status`, 20 in all being deposition
annotation, which is most of what a deposition is. The figures are measured
by `bench/measure_annotation_carry.py` into `bench/annotation_carry.json`
and asserted by `tests/test_carry_annotation.py`. The refined file is a
valid coordinate file and it is not a deposition, and every round of a
prepare-validate-correct loop loses the annotation again.

What it does. It takes the refined coordinates and the annotated file they
came from, and writes a file carrying both: the atoms, displacement
parameters and refinement statistics from the refinement, and every other
category from the annotated file.

Two forms. `merge_values` writes the refinement's coordinates, occupancies,
B factors and anisotropic records into the annotated file's own
`_atom_site` rows, and takes the refinement statistics and refined TLS
records item by item: the refinement's values stand, and every item only
the annotated file carries is kept on the corresponding row unless
`NOT_CARRIED` names it as a statistic of the earlier refinement. It is the
merge the refinement loop calls (`orchestrate.driver.one_block_model`), and
the benchmark and its control measure it. `carry` replaces the whole
`_atom_site` loop with the refinement program's, which brings that
program's label identifiers into a document whose other categories use the
annotated file's.

What it refuses. It does not merge two files that are not the same
structure. The atom count, the chain set, the residue composition and the
space group must agree, because a merge across two different models would
produce a file whose header describes one structure and whose coordinates
are another, and nothing downstream could detect it. It writes only inside
a directory the caller names, never beside an input, and verifies both
inputs byte-identical afterwards.

Scope. It carries annotation forward and creates none. A field absent from
the annotated file is absent from the result, and an incorrect field is
carried across still incorrect. Where a refinement changes something the
header states, the refinement's value wins for the categories listed in
FROM_REFINEMENT and the header's value wins everywhere else, so a header
statement about a quantity outside that list is carried across unexamined
and may disagree with the coordinates. `depverdict`'s own `numbers` and
`consistency` families catch that, and the result is written so that they
can be run on it. Where the refinement supplied no value for a category it
is the authority on, the annotated file's copy is inherited only for the
categories INHERIT_WHEN_SILENT declares sound to inherit, and the merge is
refused otherwise.
"""
from __future__ import annotations

import pathlib

import gemmi

from ..safety import (ReadOnlyGuard, UnsafeDestination,
                      safe_destination)
from ..ligand import inventory as inv


class CarryRefused(ValueError):
    """The merge is refused and no merged file is left. The message says why."""


# Categories the refinement is the authority on. Everything else is carried
# from the annotated file. Stated as an explicit list rather than inferred,
# because "whatever the refinement happened to write" is not a specification
# and would change with the program's version.
FROM_REFINEMENT = (
    "atom_site",
    "atom_site_anisotrop",
    "atom_sites",
    "refine",
    "refine_hist",
    "refine_ls_restr",
    "refine_ls_shell",
    "refine_analyze",
)

# What the merge does when the refinement is silent about a category it is
# the authority on. The annotated file's copy is a statement about the model
# before the refinement, so carrying it forward attaches that statement to
# coordinates it was not made about. Whether that matters is a property of
# the category, so each one is declared here once rather than decided per
# call, and a category with no declaration is refused rather than inherited.
#
# A rule that refused every silent category would refuse every merge. Of
# 200 annotated depositions in the benchmark cohort, 200 carry `atom_sites`
# and `refine_hist`, 184 `refine_ls_restr`, 163 `refine_ls_shell`, 57
# `atom_site_anisotrop` and 47 `refine_analyze`, while a REFMAC output at 0
# or 1 cycles carries `atom_site`, `refine`, `refine_ls_restr` and
# `refine_ls_shell` and none of the rest.
#
# `atom_site` is absent from this table by design. `_coordinate_block`
# selects the refined document's block by the presence of an `_atom_site`
# loop and refuses when no block has one, so that category is never silent
# here.
INHERIT_WHEN_SILENT = {
    "atom_sites": (
        True,
        "the fractional transformation matrix is derived from the cell, and "
        "a refinement that changed the cell is refused by the composition "
        "comparison before this point"),
    "refine_hist": (
        True,
        "a record of how many cycles an earlier refinement ran and over how "
        "many atoms, and the atom count is already required to agree"),
    "refine_analyze": (
        True,
        "the earlier refinement's coordinate error estimates, which are a "
        "statement about that refinement rather than a parameter of this "
        "model"),
    "refine_ls_restr": (
        True,
        "the earlier refinement's restraint counts and weights, which "
        "describe how that refinement was run"),
    "refine_ls_shell": (
        True,
        "the earlier refinement's per-shell statistics, which describe that "
        "refinement against those data"),
    "atom_site_anisotrop": (
        False,
        "the anisotropic loop is keyed by `_atom_site.id` into the "
        "coordinate loop that has just been replaced, and it is the "
        "authority on the displacement parameters, so inheriting it puts "
        "one model's ADPs onto another model's coordinates and leaves "
        "`_atom_site.B_iso_or_equiv` and `_atom_site_anisotrop.U[i][j]` "
        "describing different models"),
    "refine": (
        False,
        "the refinement statistics are what make the file a refinement "
        "output, and inheriting them states an earlier refinement's R "
        "factors over coordinates they were not computed from"),
}

# Program-specific output that is not part of a deposition and is dropped
# from both sides rather than carried.
DROP = ("ccp4_refine", "ccp4_refine_ls", "ccp4_form_factor",
        "ccp4_reflns_twin", "ccp4_mask")


def _coordinate_block(doc):
    """The block holding the atoms.

    A refinement program may write several data blocks into one file: the
    REFMAC output for a structure with ligands carries eight, the extra ones
    being the monomer descriptions it used. Taking the sole block therefore
    raises, and taking the first would sometimes take a monomer. The block
    with `_atom_site` is the model.
    """
    with_atoms = [b for b in doc if len(b.find_mmcif_category("_atom_site.")) > 0]
    if len(with_atoms) != 1:
        raise CarryRefused(
            f"expected exactly one data block carrying atoms, found "
            f"{len(with_atoms)} of {len(doc)} blocks. Nothing was written.")
    return with_atoms[0]


def _categories(block) -> dict:
    """Category name -> list of items, in the order the block holds them."""
    out: dict = {}
    for item in block:
        if item.pair is not None:
            cat = item.pair[0].split(".", 1)[0].lstrip("_")
            out.setdefault(cat, []).append(item)
        elif item.loop is not None and item.loop.tags:
            cat = item.loop.tags[0].split(".", 1)[0].lstrip("_")
            out.setdefault(cat, []).append(item)
    return out


def _composition(path: str) -> dict:
    st = gemmi.read_structure(str(path))
    # A document with no model is refused. A file carrying no `_atom_site`
    # loop reads as a structure with no models, and indexing it would raise
    # an IndexError, which callers of this module do not catch as a refusal
    # and which names neither the file nor the reason.
    if len(st) == 0:
        raise CarryRefused(
            f"{path} carries no model, so it is not a coordinate file and "
            f"there is nothing to compare or to merge. Nothing was written.")
    st.setup_entities()
    chains = {}
    atoms = 0
    for ch in st[0]:
        names = []
        for r in ch:
            names.append((r.seqid.num, r.name))
            atoms += len(r)
        chains[ch.name] = names
    return {"atoms": atoms, "chains": chains,
            "n_chains": len(chains),
            "spacegroup": st.spacegroup_hm,
            "cell": tuple(round(v, 3) for v in
                          (st.cell.a, st.cell.b, st.cell.c,
                           st.cell.alpha, st.cell.beta, st.cell.gamma))}


def _compare(refined: dict, annotated: dict) -> list:
    """Every way the two files disagree about what structure they are."""
    bad = []
    if refined["atoms"] != annotated["atoms"]:
        bad.append(f"atom count {annotated['atoms']} in the annotated file "
                   f"and {refined['atoms']} in the refined one")
    if set(refined["chains"]) != set(annotated["chains"]):
        only_a = sorted(set(annotated["chains"]) - set(refined["chains"]))
        only_r = sorted(set(refined["chains"]) - set(annotated["chains"]))
        bad.append(f"chain sets differ: only in the annotated file {only_a}, "
                   f"only in the refined file {only_r}")
    else:
        for c in sorted(refined["chains"]):
            if refined["chains"][c] != annotated["chains"][c]:
                a, r = annotated["chains"][c], refined["chains"][c]
                if len(a) != len(r):
                    bad.append(f"chain {c} holds {len(a)} residues in the "
                               f"annotated file and {len(r)} in the refined "
                               f"one")
                else:
                    diff = [(x, y) for x, y in zip(a, r) if x != y]
                    bad.append(f"chain {c} has {len(diff)} residue(s) whose "
                               f"number or name differs, first {diff[0]}")
    if refined["spacegroup"] != annotated["spacegroup"]:
        bad.append(f"space group {annotated['spacegroup']} and "
                   f"{refined['spacegroup']}")
    return bad


def carry(refined: str, annotated: str, out_dir: str,
          out_name: str = "", guard: ReadOnlyGuard | None = None,
          drop_when_refinement_silent: tuple = ()) -> dict:
    """Write the refined coordinates under the annotated file's header.

    `refined` is a refinement's mmCIF output, `annotated` the deposition file
    it was refined from. Returns a record naming what was carried, what came
    from the refinement, and the result of verifying both inputs unchanged.

    `drop_when_refinement_silent` names categories whose annotated copy is
    to be dropped from the merge when the refinement supplied none, instead
    of refusing. It is the explicit route for a deposition that deliberately
    abandons a parameterisation the header still describes, for instance an
    anisotropic entry re-refined with isotropic displacement parameters: the
    stale loop is removed and listed under `from_refinement_dropped`. It
    cannot be used to obtain the inherited file, because the named category
    is erased rather than carried.
    """
    guard = guard or ReadOnlyGuard()
    r_path = guard.register(refined)
    a_path = guard.register(annotated)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    r_comp, a_comp = _composition(str(r_path)), _composition(str(a_path))
    bad = _compare(r_comp, a_comp)
    if bad:
        raise CarryRefused(
            "these two files are not the same structure, so merging them "
            "would produce a header describing one model over the "
            "coordinates of another: " + "; ".join(bad) +
            ". Nothing was written.")

    r_doc = gemmi.cif.read(str(r_path))
    a_doc = gemmi.cif.read(str(a_path))
    r_block, a_block = _coordinate_block(r_doc), _coordinate_block(a_doc)
    r_cats, a_cats = _categories(r_block), _categories(a_block)

    # The silent case is decided here. A category the refinement is the
    # authority on, present in the annotated file and absent from the
    # refinement output, is inherited only where INHERIT_WHEN_SILENT
    # declares that sound, dropped where the caller named it, and refused
    # otherwise. `absent` is reported in the record either way, so what the
    # refinement did not supply is stated rather than implied by the
    # absence of a key.
    absent = [c for c in FROM_REFINEMENT if c in a_cats and c not in r_cats]
    drop_silent = tuple(drop_when_refinement_silent)
    refuse = [c for c in absent if c not in drop_silent
              and not INHERIT_WHEN_SILENT.get(c, (False, ""))[0]]
    if refuse:
        why = "; ".join(
            f"`{c}`: " + INHERIT_WHEN_SILENT.get(
                c, (False, "no reading of silence is declared for this "
                           "category, so it is refused rather than "
                           "inherited"))[1]
            for c in refuse)
        raise CarryRefused(
            f"the refinement output carries no {refuse} category, which the "
            f"annotated file carries and which the refinement is the "
            f"authority on, so the merge would state the model before the "
            f"refinement over the coordinates after it: {why}. Re-refine so "
            f"the refinement supplies it, or name it in "
            f"drop_when_refinement_silent to drop the annotated file's copy "
            f"from the merge instead. Nothing was written.")

    # Build the result on the annotated document, so anything this code does
    # not know about is carried rather than dropped. Only the listed
    # categories are replaced.
    out_doc = gemmi.cif.read(str(a_path))
    block = _coordinate_block(out_doc)

    replaced, added, dropped = [], [], []
    inherited, dropped_silent = [], []
    for cat in FROM_REFINEMENT:
        if cat not in r_cats:
            if cat not in a_cats:
                continue
            if cat in drop_silent:
                stale = block.find_mmcif_category("_" + cat + ".")
                if stale and len(stale) > 0:
                    stale.erase()
                dropped_silent.append(cat)
            else:
                inherited.append(cat)
            continue
        existed = block.find_mmcif_category("_" + cat + ".")
        had = bool(existed) and len(existed) > 0
        if had:
            block.find_mmcif_category("_" + cat + ".").erase()
        src = r_block.find_mmcif_category("_" + cat + ".")
        if len(src) == 0:
            continue
        loop = block.init_mmcif_loop("_" + cat + ".",
                                     [t.split(".", 1)[1] for t in src.tags])
        for row in src:
            # row[i] is the token as stored, with its quoting intact.
            # row.str(i) strips the quotes, and writing a dequoted value
            # containing a space back into a loop splits it into two
            # tokens, which makes the row the wrong length and the file
            # unreadable.
            loop.add_row([row[i] if row.has(i) else "?"
                          for i in range(len(src.tags))])
        (replaced if had else added).append(cat)

    for cat in DROP:
        if block.find_mmcif_category("_" + cat + ".") and \
                len(block.find_mmcif_category("_" + cat + ".")) > 0:
            block.find_mmcif_category("_" + cat + ".").erase()
            dropped.append(cat)

    name = out_name or (pathlib.Path(annotated).stem + "_refined.mmcif")
    # The destination passes through the validation every writer uses. An
    # absolute `out_name` would otherwise replace the approved directory
    # outright and could name the annotated input itself.
    try:
        target = safe_destination(out, name, guard)
    except UnsafeDestination as exc:
        raise CarryRefused(str(exc)) from exc
    out_doc.write_file(str(target))

    # Postconditions, asserted before the result is returned. A merge that
    # lost the annotation would be worse than no merge, because the file
    # looks complete.
    w_comp = _composition(str(target))
    w_bad = _compare(w_comp, r_comp)
    if w_bad:
        target.unlink(missing_ok=True)
        raise CarryRefused(
            "the merged file does not carry the refined coordinates: "
            + "; ".join(w_bad) + ". It has been deleted.")

    # The file on disk is what is measured, not the document in memory,
    # so a category lost at serialisation fails this check. The
    # composition check above already reads the file, and
    # `categories_written` below is this same count.
    w_cats = set(_categories(_coordinate_block(gemmi.cif.read(str(target)))))
    lost = sorted((set(a_cats) - w_cats) - set(DROP) - set(dropped_silent))
    if lost:
        target.unlink(missing_ok=True)
        raise CarryRefused(
            f"{len(lost)} annotation category(ies) present in the annotated "
            f"file are absent from the merge: {lost[:8]}. It has been "
            f"deleted.")

    before = inv.inventory(gemmi.read_structure(str(a_path)))
    after = inv.inventory(gemmi.read_structure(str(target)))
    d = inv.diff(before, after)

    return {
        "output": str(target),
        "annotated_input": str(a_path),
        "refined_input": str(r_path),
        "categories_annotated": len(a_cats),
        "categories_refined": len(r_cats),
        "categories_written": len(w_cats),
        "from_refinement_replaced": replaced,
        "from_refinement_added": added,
        "from_refinement_absent": absent,
        "from_refinement_inherited": inherited,
        "from_refinement_dropped": dropped_silent,
        "program_specific_dropped": dropped,
        "atoms": w_comp["atoms"],
        "ligands": d,
        "ligands_summary": inv.summarise_diff(d),
        "inputs_unchanged": guard.verify_unchanged(),
        "what_this_is_not": (
            "This carries annotation forward and creates none. A field absent "
            "from the annotated file is absent here, and a field that was "
            "wrong there is still wrong. Categories outside the refinement's "
            "own list are carried across unexamined, so a header statement "
            "about a quantity the refinement changed may now disagree with "
            "the coordinates. The categories under "
            "from_refinement_inherited are inside that list and the "
            "refinement supplied none, so they still describe the earlier "
            "refinement. Run the deposition checks on this file: that is "
            "what it is for."),
    }


# ----------------------------------------------------------------------------
# A value-level merge. `carry()` above replaces the whole `_atom_site` loop
# with the refinement program's, which brings that program's label identifiers
# into a document whose `_struct_asym`, `_entity` and `_struct_conn` use the
# annotated file's, so the categories do not join. `merge_values()` writes the
# refinement's values into the annotated file's own rows, and is the form to
# use for a model that later operations and a deposition will read.

#: The `_atom_site` items a refinement is the authority on. Nothing else in a
#: row is taken from the refined file.
#: Categories the value-level merge takes from the refinement where it wrote
#: them: a TLS refinement writes the tensors it refined, and the refined
#: anisotropic records are built from those, so a header keeping the
#: earlier tensors would contradict the records it describes. Where the
#: refinement wrote none the annotated file's stand. Kept apart from
#: FROM_REFINEMENT, whose silent categories refuse a merge.
TLS_WHEN_WRITTEN = ("pdbx_refine_tls", "pdbx_refine_tls_group")

#: Items of a category the value-level merge takes from the refinement that
#: are not carried from the annotated file where the refined rows lack them.
#: Each names a statistic, a data selection or a parameter of the
#: refinement that produced the annotated file, so carried beside the new
#: refinement's values it would state a fit these coordinates do not have.
#: An entry names every item beginning with its prefix, and an empty prefix
#: names every item of the category. `pdbx_refine_id` is the key joining a
#: category to `_refine` and is carried whatever this table says. Every
#: other item the annotated file carries is carried, and the merge refuses
#: a written file that lacks one. The classification is a judgement made
#: once, here; an item it does not name is carried.
_EARLIER_FIT = ("a statistic of the refinement that produced the annotated "
                "file; beside this refinement's values it states a fit these "
                "coordinates do not have")
NOT_CARRIED = (
    ("refine", "ls_R_factor_", "an R factor of the earlier refinement, "
     "which beside this refinement's R and R-free would be a stale R"),
    ("refine", "ls_wR_factor_", _EARLIER_FIT),
    ("refine", "ls_number_reflns_", _EARLIER_FIT),
    ("refine", "ls_percent_reflns_", _EARLIER_FIT),
    ("refine", "ls_number_parameters", _EARLIER_FIT),
    ("refine", "ls_number_restraints", _EARLIER_FIT),
    ("refine", "ls_goodness_of_fit_", _EARLIER_FIT),
    ("refine", "ls_shift_over_", _EARLIER_FIT),
    ("refine", "ls_redundancy_reflns_", _EARLIER_FIT),
    ("refine", "B_iso_", _EARLIER_FIT),
    ("refine", "aniso_B[", _EARLIER_FIT),
    ("refine", "occupancy_", _EARLIER_FIT),
    ("refine", "overall_SU_", _EARLIER_FIT),
    ("refine", "pdbx_overall_SU_", _EARLIER_FIT),
    ("refine", "pdbx_overall_ESU_", _EARLIER_FIT),
    ("refine", "correlation_coeff_", _EARLIER_FIT),
    ("refine", "overall_FOM_", _EARLIER_FIT),
    ("refine", "pdbx_overall_phase_error", _EARLIER_FIT),
    ("refine", "pdbx_average_fsc_", _EARLIER_FIT),
    ("refine", "solvent_model_param_", _EARLIER_FIT),
    ("refine", "pdbx_ls_sigma_", "a data selection of the earlier "
     "refinement, which this refinement made for itself"),
    ("refine", "pdbx_data_cutoff_", "a data selection of the earlier "
     "refinement, which this refinement made for itself"),
    ("refine", "pdbx_TLS_residual_ADP_flag", "states whether the B column "
     "holds the residual, which the refined displacement model decides"),
    ("refine_ls_restr", "", "per-restraint statistics of the earlier "
     "refinement, whose rows the refinement's own replace"),
    ("refine_ls_shell", "", "per-shell statistics of the earlier "
     "refinement, whose rows the refinement's own replace"),
    ("refine_hist", "", "atom counts and limits of the earlier refinement, "
     "whose rows the refinement's own replace"),
    ("refine_analyze", "", "coordinate error estimates of the earlier "
     "refinement, whose rows the refinement's own replace"),
    ("pdbx_refine_tls", "T[", "a component of the earlier tensors, which "
     "the refinement replaced"),
    ("pdbx_refine_tls", "L[", "a component of the earlier tensors, which "
     "the refinement replaced"),
    ("pdbx_refine_tls", "S[", "a component of the earlier tensors, which "
     "the refinement replaced"),
    ("pdbx_refine_tls", "origin_", "the origin of the earlier tensors, which "
     "the refinement replaced"),
)

#: The items of `_pdbx_refine_tls_group` that define a group. A row's
#: annotated items are carried onto the refined row with the same id only
#: where these agree, so a group's selection details cannot land on
#: another group.
TLS_GROUP_RANGE = ("refine_tls_id", "beg_auth_asym_id", "beg_auth_seq_id",
                   "end_auth_asym_id", "end_auth_seq_id")


def not_carried_reason(cat: str, item: str):
    """Why the merge does not carry `item` of `cat`, or None if it does."""
    if item == "pdbx_refine_id":
        return None
    for c, prefix, why in NOT_CARRIED:
        if c == cat and item.startswith(prefix):
            return why
    return None

VALUES_FROM_REFINEMENT = ("Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
                          "B_iso_or_equiv")

_KEY_ITEMS = ("auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code",
              "label_comp_id", "label_atom_id", "label_alt_id",
              "pdbx_PDB_model_num")


def _carry_anisotrop(r_block, block, r_tags, r_tab, r_keys,
                     a_tags, a_tab, a_keys) -> dict:
    """The refinement's anisotropic records, written into the annotated
    block under the annotated file's atom ids.

    `_atom_site_anisotrop.id` names an `_atom_site.id`, and the two files
    number their atoms independently, so each refined row is joined to its
    atom through the refined file's id and the atom's identity. Label
    identifiers are taken from the annotated file's `_atom_site`, as for
    the coordinates. The refinement is the authority on displacement:
    where it wrote no anisotropic record, the annotated file's are
    removed, because they would describe a model that no longer exists.
    A refined row whose atom cannot be found refuses the merge.
    """
    r_an = r_block.find_mmcif_category("_atom_site_anisotrop.")
    a_an = block.find_mmcif_category("_atom_site_anisotrop.")
    if len(r_an) == 0 and len(a_an) == 0:
        return {"rows": 0, "removed": False,
                "how": "neither file carries anisotropic records"}
    if len(r_an) == 0:
        n_old = len(a_an)
        a_an.erase()
        return {"rows": 0, "removed": True, "annotated_rows_removed": n_old,
                "how": ("the refinement wrote no anisotropic record, so the "
                        "annotated file's, which described the model before "
                        "refinement, were removed")}
    if "id" not in r_tags or "id" not in a_tags:
        raise CarryRefused(
            "an `_atom_site` loop carries no `id`, so anisotropic records "
            "cannot be joined to their atoms. Nothing was written.")
    rid, aid = r_tags.index("id"), a_tags.index("id")
    key_of_rid = {gemmi.cif.as_string(r_tab[i][rid]): k
                  for k, i in r_keys.items()}
    tags = [t.split(".", 1)[1] for t in r_an.tags]
    if "id" not in tags:
        raise CarryRefused(
            "the refined `_atom_site_anisotrop` carries no `id`. Nothing was "
            "written.")
    t_id = tags.index("id")
    # Only the U values are the refinement's. Every identity column is
    # taken from the annotated atom row it now belongs to, so a record
    # cannot disagree with its atom: a refinement program may write a
    # type symbol in another case (`Zn` against `ZN`), and REFMAC refuses
    # the file when the two differ.
    def _atom_column(t):
        if t in ("type_symbol", "pdbx_PDB_ins_code", "pdbx_PDB_model_num"):
            return t
        if t.startswith("pdbx_label_"):
            return t.replace("pdbx_label_", "label_")
        if t.startswith("pdbx_auth_"):
            return t.replace("pdbx_auth_", "auth_")
        return None
    label_from = {i: a_tags.index(_atom_column(t))
                  for i, t in enumerate(tags)
                  if _atom_column(t) and _atom_column(t) in a_tags}
    rows, unmatched = [], []
    for row in r_an:
        vals = [row[i] for i in range(len(tags))]
        k = key_of_rid.get(gemmi.cif.as_string(vals[t_id]))
        if k is None or k not in a_keys:
            unmatched.append(vals[t_id])
            continue
        arow = a_tab[a_keys[k]]
        vals[t_id] = arow[aid]
        for i, j in label_from.items():
            vals[i] = arow[j]
        rows.append(vals)
    if unmatched:
        raise CarryRefused(
            f"{len(unmatched)} refined anisotropic record(s) name no atom of "
            f"the refined `_atom_site` (first {unmatched[:3]}). Nothing was "
            f"written.")
    if len(a_an):
        a_an.erase()
    loop = block.init_mmcif_loop("_atom_site_anisotrop.", tags)
    for vals in rows:
        loop.add_row(vals)
    return {"rows": len(rows), "removed": False,
            "how": ("the refinement's anisotropic U values, each joined to "
                    "its atom by identity and written under the annotated "
                    "file's atom id and identity columns")}


def _cell(row, i) -> str:
    """A table cell as text, with CIF nulls as the empty string."""
    return gemmi.cif.as_string(row[i]).strip() if row.has(i) else ""


def _merge_category(cat: str, a_table, r_table, refine_id: str,
                    entry: str | None) -> dict:
    """The refined rows of one category, each carrying the annotated items
    the refinement did not write.

    The refinement's rows, and its values for every item it wrote, stand.
    An item only the annotated file carries is added unless
    `not_carried_reason` names it, and takes its value from the annotated
    row that row corresponds to: the same `id` for the TLS categories, the
    same `pdbx_refine_id` (or the sole row of each) for `_refine`.
    `pdbx_refine_id` on a row with no counterpart is `_refine`'s.

    For the TLS categories the two files must state the same groups:
    the same ids and, for `_pdbx_refine_tls_group`, the same ranges.
    Otherwise annotated items would be attached to a group they do not
    describe, and the merge is refused.
    """
    r_tags = [t.split(".", 1)[1] for t in r_table.tags]
    a_tags = ([t.split(".", 1)[1] for t in a_table.tags]
              if len(a_table) else [])
    a_only = [t for t in a_tags if t not in r_tags]
    carried = [t for t in a_only if not_carried_reason(cat, t) is None]
    filled = []
    if (cat != "refine" and refine_id and "pdbx_refine_id" not in r_tags
            and "pdbx_refine_id" not in carried):
        # The key joining the rows to `_refine` is mandatory in these
        # categories. A refinement program may omit it from rows it wrote,
        # and the rows then name the refinement `_refine` states.
        filled = ["pdbx_refine_id"]
    a_rows = [[_cell(row, i) for i in range(len(a_tags))] for row in a_table]
    a_raw = [[row[i] if row.has(i) else "?" for i in range(len(a_tags))]
             for row in a_table]
    r_rows = [[row[i] if row.has(i) else "?" for i in range(len(r_tags))]
              for row in r_table]
    r_text = [[_cell(row, i) for i in range(len(r_tags))] for row in r_table]

    def col(tags, name):
        return tags.index(name) if name in tags else None

    match: dict = {}
    if a_rows:
        if cat in TLS_WHEN_WRITTEN:
            ai, ri = col(a_tags, "id"), col(r_tags, "id")
            if ai is None or ri is None:
                raise CarryRefused(
                    f"`_{cat}` carries no `id` in one of the two files, so "
                    f"the refined groups cannot be matched to the annotated "
                    f"ones. Nothing was written.")
            a_ids = [r[ai] for r in a_rows]
            r_ids = [r[ri] for r in r_text]
            if (len(set(a_ids)) != len(a_ids) or len(set(r_ids)) != len(r_ids)
                    or set(a_ids) != set(r_ids)):
                raise CarryRefused(
                    f"the refinement wrote `_{cat}` ids {sorted(r_ids)} and "
                    f"the annotated file states {sorted(a_ids)}. The groups "
                    f"are not the same, so the annotated items cannot be "
                    f"attached to the refined rows. Nothing was written.")
            pos = {x: k for k, x in enumerate(a_ids)}
            match = {n: pos[x] for n, x in enumerate(r_ids)}
            if cat == "pdbx_refine_tls_group":
                both = [t for t in TLS_GROUP_RANGE
                        if t in a_tags and t in r_tags]
                differ = [(r_ids[n], t, a_rows[m][a_tags.index(t)],
                           r_text[n][r_tags.index(t)])
                          for n, m in match.items() for t in both
                          if a_rows[m][a_tags.index(t)]
                          != r_text[n][r_tags.index(t)]]
                if differ:
                    raise CarryRefused(
                        f"the refined TLS group ranges differ from the "
                        f"annotated ones (group, item, annotated, refined): "
                        f"{differ[:3]}. The groups are not the same, so the "
                        f"annotated selection details cannot be attached to "
                        f"them. Nothing was written.")
        elif cat == "refine":
            ak, rk = col(a_tags, "pdbx_refine_id"), col(r_tags,
                                                         "pdbx_refine_id")
            if ak is not None and rk is not None:
                pos = {r[ak]: k for k, r in enumerate(a_rows)}
                match = {n: pos[r[rk]] for n, r in enumerate(r_text)
                         if r[rk] in pos}
            elif len(a_rows) == 1 and len(r_rows) == 1:
                match = {0: 0}

    tags = r_tags + carried + filled
    rows = []
    for n, vals in enumerate(r_rows):
        vals = list(vals)
        if entry and "entry_id" in r_tags:
            # A refinement program may truncate the entry id, and a
            # `_refine.entry_id` naming no `_entry.id` is a broken key.
            vals[r_tags.index("entry_id")] = entry
        m = match.get(n)
        for t in carried + filled:
            # The annotated cell as written, so `.` and `?` keep their
            # distinct meanings.
            v = (a_raw[m][a_tags.index(t)]
                 if m is not None and t in a_tags else "?")
            if t == "pdbx_refine_id" and gemmi.cif.as_string(v).strip() == "":
                v = refine_id or "?"
            vals.append(v)
        rows.append(vals)
    return {"tags": tags, "rows": rows, "carried": carried, "filled": filled,
            "not_carried": {t: not_carried_reason(cat, t)
                            for t in a_only if t not in carried}}


def _atom_rows(block):
    """(tags, table, {key: row index}) for a block's `_atom_site` loop."""
    table = block.find_mmcif_category("_atom_site.")
    tags = [t.split(".", 1)[1] for t in table.tags]
    ix = {t: i for i, t in enumerate(tags)}
    need = [t for t in ("auth_asym_id", "auth_seq_id", "label_comp_id",
                        "label_atom_id") + VALUES_FROM_REFINEMENT
            if t not in ix]
    if need:
        raise CarryRefused(
            f"the `_atom_site` loop carries no {need}, so its rows cannot be "
            f"keyed or their values read. Nothing was written.")

    def val(row, item):
        if item not in ix:
            return ""
        v = gemmi.cif.as_string(row[ix[item]]).strip()
        return "" if v in (".", "?") else v

    keys = {}
    for n, row in enumerate(table):
        k = tuple(val(row, item) for item in _KEY_ITEMS)
        if k in keys:
            raise CarryRefused(
                f"two `_atom_site` rows share the key {k}, so a value cannot "
                f"be assigned to one of them. Nothing was written.")
        keys[k] = n
    return tags, table, keys


def merge_values(refined: str, annotated: str, out_dir: str,
                 out_name: str = "", guard: ReadOnlyGuard | None = None,
                 refined_is_an_intermediate: bool = False) -> dict:
    """The annotated document, carrying the refinement's coordinates and fit.

    Rows are joined on the author identifiers, the component, the atom name
    and the alternate-location indicator. The two atom sets must be equal.
    Label identifiers, formal charges, `_struct_conn` and every category the
    refinement is not the authority on are the annotated file's, untouched.
    In the categories it is the authority on, the refinement's rows and
    values stand and each annotated item it did not write is kept on the
    corresponding row (`_merge_category`), unless `NOT_CARRIED` names it.
    The written file is compared item by item against the annotated one,
    and an item lost without a declared reason refuses the merge.
    The refinement program's restraint blocks, where it wrote any, are kept
    in a file beside the result rather than inside the coordinate file.

    `refined_is_an_intermediate` is for the caller that has just produced
    `refined` inside its own output directory: the file is then this
    package's product and not a depositor's input, so it is read without
    being registered and the result may be written beside it.
    """
    guard = guard or ReadOnlyGuard()
    r_path = (pathlib.Path(refined).expanduser().resolve()
              if refined_is_an_intermediate else guard.register(refined))
    a_path = guard.register(annotated)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    r_doc = gemmi.cif.read(str(r_path))
    out_doc = gemmi.cif.read(str(a_path))
    r_block, block = _coordinate_block(r_doc), _coordinate_block(out_doc)
    r_tags, r_tab, r_keys = _atom_rows(r_block)
    a_tags, a_tab, a_keys = _atom_rows(block)
    only_r = sorted(set(r_keys) - set(a_keys))
    only_a = sorted(set(a_keys) - set(r_keys))
    if only_r or only_a:
        raise CarryRefused(
            f"the two files do not hold the same atoms: {len(only_a)} only in "
            f"the annotated file (first {only_a[:3]}) and {len(only_r)} only "
            f"in the refined one (first {only_r[:3]}). A merge of two "
            f"different atom sets would describe neither. Nothing was written.")

    rix = {t: i for i, t in enumerate(r_tags)}
    aix = {t: i for i, t in enumerate(a_tags)}
    for k, n in a_keys.items():
        src_row, dst_row = r_tab[r_keys[k]], a_tab[n]
        for item in VALUES_FROM_REFINEMENT:
            dst_row[aix[item]] = src_row[rix[item]]
    aniso = _carry_anisotrop(r_block, block, r_tags, r_tab, r_keys,
                             a_tags, a_tab, a_keys)

    a_cats, r_cats = _categories(block), _categories(r_block)
    entry = block.find_value("_entry.id")
    replaced, added = [], []
    # Item-level: the refinement's rows and values stand, and every item
    # the annotated file carries that the refinement did not write is
    # kept on the corresponding row unless `NOT_CARRIED` names it. The
    # annotated items of each replaced category are recorded first, so
    # the postcondition below compares the written file against them.
    a_items: dict = {}
    carried_items: dict = {}
    not_carried: dict = {}
    filled_items: dict = {}
    for cat in FROM_REFINEMENT + TLS_WHEN_WRITTEN:
        if cat in ("atom_site", "atom_site_anisotrop", "atom_sites"):
            continue
        srcc = r_block.find_mmcif_category("_" + cat + ".")
        if len(srcc) == 0:
            continue
        had = cat in a_cats
        a_table = block.find_mmcif_category("_" + cat + ".")
        if had:
            a_items[cat] = [t.split(".", 1)[1] for t in a_table.tags]
        ids = [gemmi.cif.as_string(x).strip()
               for x in block.find_values("_refine.pdbx_refine_id")]
        refine_id = None
        if len({x for x in ids if x}) == 1:
            refine_id = gemmi.cif.quote(next(x for x in ids if x))
        got = _merge_category(cat, a_table, srcc, refine_id, entry)
        if had:
            a_table.erase()
        loop = block.init_mmcif_loop("_" + cat + ".", got["tags"])
        for vals in got["rows"]:
            loop.add_row(vals)
        if got["carried"]:
            carried_items[cat] = got["carried"]
        if got["not_carried"]:
            not_carried[cat] = got["not_carried"]
        if got["filled"]:
            filled_items[cat] = got["filled"]
        (replaced if had else added).append(cat)

    name = out_name or (pathlib.Path(annotated).stem + "_refined.mmcif")
    try:
        target = safe_destination(out, name, guard)
    except UnsafeDestination as exc:
        raise CarryRefused(str(exc)) from exc
    out_doc.write_file(str(target))

    restraints = None
    extra = [b for b in r_doc if b.name != r_block.name]
    if extra:
        side = gemmi.cif.Document()
        for b in extra:
            side.add_copied_block(b)
        restraints = safe_destination(
            out, pathlib.Path(name).stem + "_restraints.cif", guard)
        side.write_file(str(restraints))

    # Postconditions, on the file as written.
    w_doc = gemmi.cif.read(str(target))
    if len(w_doc) != 1:
        target.unlink(missing_ok=True)
        raise CarryRefused(f"the merge wrote {len(w_doc)} data blocks.")
    w_block = w_doc.sole_block()
    lost = sorted(set(a_cats) - set(_categories(w_block))
                  - ({"atom_site_anisotrop"} if aniso.get("removed")
                     else set()))
    if lost:
        target.unlink(missing_ok=True)
        raise CarryRefused(f"the merge lost {lost}. It has been deleted.")
    # Item level, for every category the refinement replaced: each item
    # the annotated file carried is in the written file, or the declared
    # table names it. The reason is read from the table, not from what
    # the merge reports it did, so an item dropped by the merge and not
    # declared is refused.
    items_lost = {}
    for cat, items in a_items.items():
        t = w_block.find_mmcif_category("_" + cat + ".")
        w_items = {x.split(".", 1)[1] for x in t.tags}
        gone = sorted(i for i in items if i not in w_items
                      and not_carried_reason(cat, i) is None)
        if gone:
            items_lost[cat] = gone
    if items_lost:
        target.unlink(missing_ok=True)
        raise CarryRefused(
            f"the merge lost annotated item(s) that no declared reason "
            f"covers: {items_lost}. It has been deleted.")
    st_a, st_r, st_w = (gemmi.read_structure(str(p))
                        for p in (a_path, r_path, target))

    def links(st):
        return sorted((str(c.type), c.partner1.chain_name,
                       c.partner1.res_id.seqid.num, c.partner1.atom_name,
                       c.partner2.chain_name, c.partner2.res_id.seqid.num,
                       c.partner2.atom_name) for c in st.connections)

    if links(st_w) != links(st_a):
        target.unlink(missing_ok=True)
        raise CarryRefused(
            "the merged file does not declare the annotated file's links "
            "with their types. It has been deleted.")
    # A link that names an absent atom is reported and not refused. It is
    # a property of the annotated file and not of this merge, and a refusal
    # would leave the caller with the refinement program's own file.
    unresolved = [c.name for c in st_w.connections
                  if st_w[0].find_cra(c.partner1).atom is None
                  or st_w[0].find_cra(c.partner2).atom is None]

    def positions(st):
        return {(ch.name, r.seqid.num, r.seqid.icode, r.name, a.name,
                 a.altloc): (round(a.pos.x, 3), round(a.pos.y, 3),
                             round(a.pos.z, 3), round(a.occ, 2),
                             round(a.b_iso, 2))
                for ch in st[0] for r in ch for a in r}

    if positions(st_w) != positions(st_r):
        target.unlink(missing_ok=True)
        raise CarryRefused(
            "the merged file does not carry the refined coordinates, "
            "occupancies and B factors. It has been deleted.")
    asym = {r[0] for r in w_block.find("_struct_asym.", ["id"])}
    used = {r[0] for r in w_block.find("_atom_site.", ["label_asym_id"])}
    if asym and not used <= asym:
        target.unlink(missing_ok=True)
        raise CarryRefused(
            f"`_atom_site.label_asym_id` uses {sorted(used - asym)}, which "
            f"`_struct_asym` does not declare. It has been deleted.")

    return {
        "output": str(target), "annotated_input": str(a_path),
        "refined_input": str(r_path), "atoms": len(a_keys),
        "values_from_refinement": list(VALUES_FROM_REFINEMENT),
        "anisotropic_records": aniso,
        "from_refinement_replaced": replaced, "from_refinement_added": added,
        "annotated_items_carried": carried_items,
        "annotated_items_not_carried": not_carried,
        "pdbx_refine_id_filled_from_refine": filled_items,
        "restraints_kept_beside": str(restraints) if restraints else None,
        "links_carried_with_their_types": len(st_w.connections),
        "links_naming_an_absent_atom": unresolved,
        "blocks_written": 1,
        "inputs_unchanged": guard.verify_unchanged(),
        "what_this_is_not": (
            "a statement that the annotation is right. It is the annotated "
            "file's own, carried under the refined values. `_software` is "
            "the annotated file's and does not yet name this refinement."),
    }
