# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""File-level problems that make OneDep reject a deposition outright."""
from __future__ import annotations
import re, collections
from .registry import check, Finding, Context, BLOCKER, WARNING, INFO


@check("format.duplicate_category", requires=("cif",))
def duplicate_category(ctx: Context) -> list[Finding]:
    """An mmCIF category whose items are not contiguous within its data block.

    It happens when a model is edited by successive tools that each append
    their own items, and it is invisible to most viewers because the file
    still parses.

    Reported at BLOCKER on the evidence of one observed rejection. CIF
    imposes no ordering on tag-value pairs inside a data block, a file
    flagged here is legal CIF, and gemmi reads it correctly. The deposition
    system nevertheless refuses it: a coordinate file carrying a split
    `_chem_comp`, produced by a refinement appending its restraint
    dictionary to its own output, was refused on upload with:

        ERROR - Read file 'input_file_1' failed: Warning - Duplicate
        category name chem_comp at line 6416 in comp_A1DRK

    and the upload as a whole reported `File upload failed`. Such a file
    does not reach validation, which is the condition a BLOCKER names. The
    finding text names the category, the number of non-contiguous runs and
    the data block they are in.

    The scan is per data block. Two data blocks each carrying their own
    `_cell` is an ordinary multi-block mmCIF, not a split category.

    A `;`-delimited value holds arbitrary lines, and a line inside one
    beginning with an underscore is a value and not an item, so the scan
    tracks the field: it opens on a `;` in column one and closes on the
    next.
    """
    if not ctx.raw_model or not ctx.model_path.endswith((".cif", ".mmcif")):
        return []
    per_block: dict[str, list[str]] = {}
    block = ""
    seq: list[str] = []
    per_block[block] = seq
    in_text = False
    for line in ctx.raw_model.splitlines():
        if line.startswith(";"):
            in_text = not in_text
            continue
        if in_text:
            continue
        s = line.strip()
        if s.startswith("data_"):
            block = s
            seq = per_block.setdefault(block, [])
            continue
        if s.startswith("_") and "." in s:
            cat = s.split(".", 1)[0]
            if not seq or seq[-1] != cat:
                seq.append(cat)
    out = []
    for blk, order in per_block.items():
        counts = collections.Counter(order)
        for cat in sorted(c for c, n in counts.items() if n > 1):
            where = f" in data block {blk[5:]}" if blk.startswith("data_") else ""
            out.append(Finding(
                "format.duplicate_category", BLOCKER,
                f"mmCIF category {cat} has items in "
                f"{counts[cat]} non-contiguous runs{where}",
                evidence=f"items of {cat} appear, are interrupted by another "
                         f"category's items, then resume ({counts[cat]} runs"
                         f"{where}). The deposition system refuses such a file: an "
                         f"upload of a coordinate file carrying a split "
                         f"_chem_comp was rejected with \"Read file failed: "
                         f"Warning - Duplicate category name chem_comp\", so "
                         f"it does not reach validation at all.",
                fix=f"Merge all {cat} items into one contiguous run, or "
                    f"remove the appended block entirely where it is a "
                    f"restraint dictionary a refinement wrote into its own "
                    f"output: a coordinate file for deposition carries "
                    f"coordinates and the dictionary is supplied separately. "
                    f"The coordinates themselves are not at issue and must "
                    f"not change.",))
    return out


@check("format.entry_id", requires=("cif",))
def entry_id(ctx: Context) -> list[Finding]:
    """`_entry.id` must exist and agree with the `data_` block name."""
    if not ctx.raw_model or not ctx.model_path.endswith((".cif", ".mmcif")):
        return []
    data_block = re.search(r"^data_(\S+)", ctx.raw_model, re.M)
    entry = re.search(r"^_entry\.id\s+(\S+)", ctx.raw_model, re.M)
    out = []
    if not entry:
        out.append(Finding("format.entry_id", BLOCKER,
                           "_entry.id is missing",
                           fix="Add `_entry.id <NAME>` matching the data_ block.",
                           where=ctx.model_path))
    elif data_block and data_block.group(1) != entry.group(1).strip("'\""):
        out.append(Finding("format.entry_id", WARNING,
                           "_entry.id does not match the data_ block name",
                           evidence=f"data_{data_block.group(1)} vs "
                                    f"_entry.id {entry.group(1)}",
                           fix="Make them identical.",
                           where=ctx.model_path))
    return out


@check("format.parses")
def parses(ctx: Context) -> list[Finding]:
    if ctx.st is None:
        return [Finding("format.parses", BLOCKER,
                        "the coordinate file could not be parsed",
                        fix="Check the file is valid mmCIF or PDB.",
                        where=ctx.model_path)]
    # A structure carrying no model is not a parsed coordinate file. gemmi
    # returns one for a reflection mmCIF, where `ctx.st[0]` would raise
    # IndexError, so that case is reported here as a BLOCKER that asks for
    # the coordinate file. An MTZ in the same position is not read as a
    # structure and reaches the BLOCKER above.
    if len(ctx.st) == 0:
        return [Finding("format.parses", BLOCKER,
                        "the file was read and carries no model, so no "
                        "coordinates were parsed",
                        evidence="a reflection file in mmCIF has this shape: "
                                 "it parses as mmCIF and declares no "
                                 "_atom_site rows",
                        fix="Supply the coordinate file. If this is the "
                            "reflection data, pass it with --sf.",
                        where=ctx.model_path)]
    n_at = sum(len(r) for ch in ctx.st[0] for r in ch)
    return [Finding("format.parses", INFO,
                    f"model parsed: {len(ctx.st[0])} chains, {n_at} atoms, "
                    f"{ctx.st.spacegroup_hm}",
                    where=ctx.model_path)]


#: A PDB id is four characters beginning with a digit 1 to 9. The extended
#: form is `pdb_` followed by eight, of which the last four are that id.
_PDB_ID = re.compile(r"^[1-9][A-Za-z0-9]{3}$")
_REL_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def _real_accession(value: str) -> bool:
    """Whether a `_database_2` value is an accession and not a placeholder.

    In the extended form the placeholder has the same shape as a real
    accession: `pdb_0000xxxx` is what the deposition tools write before an
    id exists, and `pdb_00001abc` is a released entry, so a pattern over
    the whole string matches both. The test therefore reads the four
    characters that are the id itself. In the placeholder these are `xxxx`,
    which fails on its first character, a digit 1 to 9 being required.
    `XXXX`, `?`, `.` and an empty value fail for the same reason.
    """
    v = (value or "").strip().strip("'\"")
    if v.lower().startswith("pdb_") and len(v) == 12:
        v = v[-4:]
    return bool(_PDB_ID.match(v))


@check("format.archival_entry", requires=("cif",))
def archival_entry(ctx: Context) -> list[Finding]:
    """Note when the file is an entry already in the PDB archive.

    This tool is for preparing a new deposition. Run against an archived entry
    it will report annotations that current OneDep requires and that older
    entries predate, which is accurate but should not be read as a claim that a
    deposited structure is invalid.
    """
    if ctx.cif is None:
        return []
    # Only a value shaped like a date counts as a release date. The column
    # carries `?` on a file prepared for a new deposition.
    rel = [d.strip() for d in
           ((ctx.cif.column("_pdbx_audit_revision_history", "revision_date")
             or ctx.cif.column("_database_PDB_rev", "date")) or ())
           if _REL_DATE.match((d or "").strip())]
    # Only a real accession counts, not the presence of the tag.
    # `pdb_extract` writes `_database_2.database_code XXXX` and
    # `_database_2.pdbx_database_accession pdb_0000xxxx` into the file it
    # prepares for a new deposition, so the category alone does not show
    # that the entry is in the archive.
    ids = [v for tag in ("database_code", "pdbx_database_accession")
           for v in (ctx.cif.column("_database_2", tag) or ())
           if _real_accession(v)]
    if not (rel or ids):
        # SILENT. A file carrying placeholders alone is the ordinary input
        # of this package, so nothing is reported.
        return []
    first = min(rel) if rel else "unknown"
    return [Finding(
        "format.archival_entry", INFO,
        f"this is an entry already in the PDB archive (first released "
        f"{first})"
        + (f", accession {ids[0]}" if ids else ""),
        evidence="Findings below describe what a NEW deposition would need. "
                 "Entries released before a requirement existed will report it "
                 "as missing; that is history, not a defect in the entry.",
        where=ctx.model_path)]


@check("format.tls_needs_anisou", requires=("cif",))
def tls_needs_anisou(ctx: Context) -> list[Finding]:
    """TLS groups in the header require anisotropic U on the atoms.

    wwPDB policy: a file stating TLS groups must carry the anisotropic
    displacement parameters they imply. The standalone validation service
    enforces it before assessment: a file in this state is refused rather
    than reported on, as observed on submission. Without them the
    displacement parameters are ambiguous, because a file refined with TLS
    can state either the residual value or the total and nothing in the file
    says which.

    This is the condition a refinement program creates by default.
    *REFMAC5* writes residual B factors and the TLS tensors separately, and
    the anisotropic loop is not carried through unless it is asked for, so
    a model that went in with one comes out without it.
    """
    if ctx.cif is None:
        return []
    has_tls = (ctx.cif.has_category("_pdbx_refine_tls")
               or ctx.cif.has_category("_pdbx_refine_tls_group"))
    if not has_tls:
        return []
    n_aniso = len(ctx.cif.column("_atom_site_anisotrop", "id"))
    if n_aniso:
        return []
    n_tls = max(len(ctx.cif.column("_pdbx_refine_tls", "id")),
                len(ctx.cif.column("_pdbx_refine_tls_group", "id")))
    return [Finding(
        "format.tls_needs_anisou", BLOCKER,
        "the file states TLS groups and carries no anisotropic "
        "displacement parameters",
        evidence=(f"{n_tls} TLS group record(s) in the header and 0 rows in "
                  f"_atom_site_anisotrop. A file refined with TLS can state "
                  f"residual or total displacement parameters and nothing "
                  f"here says which. **THE STANDALONE VALIDATION SERVICE "
                  f"REFUSES SUCH A FILE**, as observed on submission, so "
                  f"this is not only a deposition "
                  f"requirement: the file cannot be assessed at all until "
                  f"it is repaired, which makes the repair the entry "
                  f"condition rather than a step inside the loop."),
        fix=("The two repairs are NOT interchangeable and which is right "
             "is a fact about this file, not a preference: either the "
             "deposited parameters are residual, and the TLS contribution "
             "must be written in with TLSANL, or they are already totals "
             "and the records must be removed. Writing in a contribution "
             "the parameters already carry double-counts it. Run "
             "`depverdict --diagnose-tls MODEL --sf SF`, or the "
             "`diagnose_tls` tool, which reports three witnesses and "
             "returns UNDECIDED rather than guessing when they do not "
             "agree. OneDep refuses the file as it stands either way."),
        where="_atom_site_anisotrop"),
    ]
