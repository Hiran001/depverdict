# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a depositor still has to supply, as a list rather than findings.

A deposition report is a verdict on a model: every registered check
reports with its own severity and evidence. The answer to "what do I
still need?" is spread through its four severity sections, and the
items are not all of one kind. This view collects them and divides
them by who can close each.

Three kinds of item, each calling for a different action:

  Supply a file. The construct's sequence, the merged reflections and
  their free-set flag, the map coefficients and the text that will
  accompany the deposition are files the depositor holds, and the
  package can use each directly.

  Answer a question. The source organism, the expression host and the
  crystallisation conditions are facts about how the sample was made.
  No file on disk holds them and no tool can derive them. The
  collection temperature is placed here as well, because it is commonly
  absent from image headers.

  Find a file. The wavelength, beamline and detector are in an image
  header or a processing log, not in the coordinate file.

Scope. The list is not a verdict and does not rank. It states what is
absent and who can provide it, so that the remaining work can be
divided before any of it is done.
"""
from __future__ import annotations

from .checks.metadata import PROVENANCE, REQUIRED_ITEMS

#: Findings that mean "something is absent" rather than "something is
#: wrong", keyed to what closes them. A check not named here is either
#: declared a judgement on the model in `JUDGEMENTS`, and excluded from
#: the list, or reported under `not_classified`. The exception is
#: `metadata.required_fields`, which `needs` divides item by item.
#:
#: Each row is `(who closes it, the item, why, at which severities)`.
#: The fourth element is the set of severities at which the row lists
#: its item, or None for the general rule in `_WORTH_LISTING`. It is
#: needed because one check reports both the absence and the presence
#: of the same thing: `data.free_set` at INFO reads
#: "free set 'FreeR_flag': binary flag, test = 0; 1336 of 27192 flagged",
#: and `data.cell_and_symmetry` at INFO reads "model and data agree".
#: The severity decides whether anything is absent, so a finding that
#: reports its subject as present is not listed as an item to obtain.
ABSENCE_CLOSED_BY = {
    "data.free_set": (
        "supply",
        "the reflection file's free-set flag, the column the refinement "
        "withheld, carried unchanged from the file that produced the "
        "model",
        "A free set generated afresh is not the one the model was "
        "refined against, and R-free computed against a new set is not "
        "comparable with the value in the header. The flag has to come "
        "from the original file.",
        None),
    "data.cell_and_symmetry": (
        "answer",
        "which cell and space group the deposited model belongs to, "
        "where the coordinate file and the reflection file disagree",
        "Matching cell and symmetry do not establish that two files "
        "describe one experiment, and a disagreement does not say which "
        "is wrong. The primary record is the processing log.",
        None),
    "entity.seqres_present": (
        "supply",
        "the construct's sequence, declared in the depositor's own "
        "mmCIF as `_entity_poly_seq` or "
        "`_entity_poly.pdbx_seq_one_letter_code_can`",
        "A deposition states the sequence of what was in the crystal, "
        "which is not the same as the residues that were modelled: the "
        "disordered ones belong in the declaration and not in the "
        "coordinates. A PDB file carries no such declaration at all. "
        "THE DECLARATION HAS TO BE IN THE COORDINATE FILE. A FASTA "
        "passed as `--reference-sequence` is compared against the "
        "modelled chains and reports what it finds; it does not close "
        "this item, because the check reads the coordinate file's own "
        "categories.",
        None,
    ),
    "data.structure_factors_supplied": (
        "supply",
        "the merged reflections the scaling produced",
        "An X-ray deposition requires experimental data. This is a file "
        "you have rather than a question to answer.",
        None,
    ),
    # The component code is asked for at the start because that is the
    # cheapest resolution. A ligand declared by a laboratory's own
    # shorthand is correct inside that laboratory and wrong for the
    # archive, and the two are indistinguishable in a coordinate file.
    # Detecting it afterwards takes an atom-name comparison against the
    # libraries, which decides only the case where the names match a
    # component exactly. Asking for the archive's code costs one line
    # and settles every case.
    #
    # For example, a compound modelled under a code the dictionary
    # defines as a different molecule can be identified from its atom
    # names only where that name set matches the right component
    # exactly.
    "ligand.component_known": (
        "answer",
        "the wwPDB Chemical Component Dictionary code for every ligand, "
        "written in full and not as a local abbreviation",
        "A laboratory's shorthand for a compound is not the archive's "
        "code for it, and a coordinate file cannot tell them apart: "
        "both are three or five characters in the same column. A code "
        "that means a different compound in the dictionary will be "
        "read as that compound. Give the CCD code, or name the "
        "compound and its formula so the code can be established.",
        None,
    ),
    # The same question, raised by the other check.
    # `ligand.component_known` fires when the code is in no dictionary,
    # so nothing can be read from it. `ligand.atom_names` fires when the
    # code is a valid component and the modelled atoms are not its
    # atoms, the case in which a file is read as a different compound
    # with no error. This row makes the question appear for a wrong code
    # as well as for an unknown one.
    "ligand.atom_names": (
        "answer",
        "the wwPDB Chemical Component Dictionary code for every ligand, "
        "written in full and not as a local abbreviation",
        "The declared code is a real component and the modelled atoms "
        "are not its atoms. Either the names are wrong for the right "
        "component, or the component is wrong for the right names, and "
        "those have opposite fixes. Give the CCD code, or name the "
        "compound and its formula.",
        None,
    ),
    # Asked with reference to the measurement. A contact at covalent
    # distance has three readings that the file cannot separate:
    # declared and real, undeclared and real, or undeclared and not a
    # bond. The distance and the atoms are measurable here and the
    # chemistry is not: only the person who made the crystal knows
    # whether the link was intended. The item therefore asks, and points
    # to the reported atoms and separation so that the question can be
    # answered.
    "ligand.undeclared_link": (
        "answer",
        "whether each close contact listed below is a covalent bond you "
        "intended, with the tool's measurement given for each",
        "A contact at bonding distance is reported with the two atoms "
        "and the separation. If it is covalent, declare it: a "
        "`_struct_conn` row, or a LINK record in a PDB-format model, "
        "which this package reads as the same declaration. If it is "
        "not, the close approach is a modelling question rather than a "
        "chemical one. Nothing here decides which: the geometry is "
        "consistent with both and only you know the chemistry.",
        None,
    ),
    "entity.tag_declared": (
        "answer",
        "whether any expression tag remains in the construct",
        "Only the person who made the sample knows whether the tag was "
        "cleaved, and a tag modelled without being declared is a "
        "mismatch the archive will raise.",
        # Listed at INFO, which is the only severity this check emits.
        # The finding states that a tag is present in the declared
        # sequence, a fact about the file rather than a verdict on it.
        # Whether the tag was cleaved remains open and only the
        # depositor can say, so the item belongs in the list. Under the
        # general rule, which excludes INFO, this row would never list
        # it.
        frozenset({"INFO", "BLOCKER", "REQUIRED", "WARNING", "UNCHECKED"}),
    ),
    # The four checks that cannot run without a further input. Each
    # reports UNCHECKED and names the input it needs, and an UNCHECKED
    # check holds the verdict at INCOMPLETE. Each row is scoped to
    # UNCHECKED alone: at any other severity the check ran, and what it
    # then reports is a judgement on the model rather than a missing
    # file.
    "entity.reference_sequence": (
        "supply",
        "the construct's sequence as an external reference, a FASTA "
        "passed as `--reference-sequence`",
        "Without it the modelled sequence is compared against nothing "
        "outside the coordinate file, so a residue the construct does "
        "not contain cannot be detected. This does not close "
        "`entity.seqres_present`, which reads the coordinate file's own "
        "declaration.",
        frozenset({"UNCHECKED"}),
    ),
    "consistency.numbers_across_files": (
        "supply",
        "the text that will accompany the deposition, the methods draft "
        "or the deposition remarks, passed as `--notes`",
        "The numbers a reader meets are in the prose as well as in the "
        "files. Without the text there is nothing to compare the "
        "model's own values against, and a resolution or a wavelength "
        "that disagrees between the two is invisible.",
        frozenset({"UNCHECKED"}),
    ),
    "consistency.ligand_provenance": (
        "supply",
        "the text that will accompany the deposition, the methods draft "
        "or the deposition remarks, passed as `--notes`",
        "A ligand named in the prose and absent from the model, or the "
        "reverse, is a mismatch the archive will raise. It cannot be "
        "looked for until the prose is supplied.",
        frozenset({"UNCHECKED"}),
    ),
    "density.unsupported_atoms": (
        "supply",
        "the refinement's map coefficients, passed as `--maps`",
        "Whether the data supports the atoms that were modelled is a "
        "question about the map. With no map it is not answered, and "
        "the absence of a finding is not the absence of unsupported "
        "atoms.",
        frozenset({"UNCHECKED"}),
    ),
}

#: The buckets, and the heading each is printed under. `n` and `text()`
#: are both built from this one tuple, so a bucket cannot be counted
#: without being printed.
BLOCKS = (
    ("supply_a_file",
     "SUPPLY A FILE. depverdict can use these directly."),
    ("answer_a_question",
     "ANSWER A QUESTION. Nobody can derive these from a file."),
    ("find_a_file",
     "FIND A FILE YOU ALREADY HAVE. An image header or a "
     "processing log."),
    ("not_classified",
     "NOT PLACED BY THIS TABLE. Who closes these is not recorded "
     "here. They are real, and the full report carries the evidence "
     "for each."),
)

#: Checks that report a judgement on the model, declared rather than
#: inferred from their absence from the table above.
#:
#: Two requirements meet here: an item with no declared provenance is
#: not dropped silently, and a verdict about the model is not an item
#: to obtain. A check named in the absence table is routed by its row,
#: and a check named here is excluded and counted. A finding at a
#: listing severity from a check named in neither is printed under
#: `not_classified`, so a check added to the registry appears there
#: until it is placed.
#:
#: `metadata.required_fields` is named in neither and has its own
#: branch in `needs`. `ligand.atom_names`, `ligand.component_known` and
#: `ligand.undeclared_link` are named in both, and the absence table,
#: which is consulted first, decides for them.
JUDGEMENTS = frozenset({
    "data.completeness", "data.resolution", "data.resolution_supported",
    "entity.atom_connectivity", "entity.chain_connectivity",
    "entity.chains_grouped", "entity.seqres_vs_modelled",
    "format.archival_entry", "format.duplicate_category",
    "format.entry_id", "format.occupancy", "format.parses",
    "format.tls_needs_anisou", "geometry.close_contacts",
    "ligand.atom_names", "ligand.bond_order_consistency",
    "ligand.chirality", "ligand.component_known",
    "ligand.declared_as_entity", "ligand.declared_link",
    "ligand.inventory",
    "ligand.occupancy", "ligand.placeholder_code",
    "ligand.restraint_coverage", "ligand.undeclared_link",
    "metadata.ion_provenance", "metadata.method_scope",
    "numbers.atom_counts", "numbers.header_freshness",
    "numbers.r_factors",
})

# `density.unsupported_atoms` is not in this set. Its row in the
# absence table is scoped to `UNCHECKED`: with no map the check could
# not run, and the map is what to ask for. At INFO or UPSTREAM the
# finding is counted in `examined_and_nothing_absent`. At BLOCKER,
# REQUIRED or WARNING it is a verdict on the model, counted in
# `judgements_excluded`.


#: The keys that make up `n`, in print order.
BUCKETS = tuple(k for k, _ in BLOCKS)


#: How each metadata provenance reads in the list.
_KIND = {
    "depositor": ("answer", "a fact about how the sample was made"),
    "instrument": ("find", "in an image header or a processing log"),
}


#: Severities that belong in a list of what a depositor must still
#: provide. An INFO finding states something about the entry and asks
#: for nothing, so it is not listed.
_WORTH_LISTING = frozenset({"BLOCKER", "REQUIRED", "WARNING", "UNCHECKED"})

#: Severities that state the item is not wanted. `UPSTREAM` names a
#: defect in a program rather than something a depositor supplies.
_ASKS_FOR_NOTHING = frozenset({"INFO", "UPSTREAM"})

#: The closed enumeration a check may carry, from `checks/registry.py`.
_RECOGNISED = _WORTH_LISTING | _ASKS_FOR_NOTHING


def _severity(f) -> str:
    return ((f.get("severity") if isinstance(f, dict)
             else getattr(f, "severity", "")) or "").upper()


def _lists(sev: str, when=None) -> bool:
    """Whether a finding of severity `sev` asks for something.

    `when` is the set of severities at which a row applies, or None for
    the general rule, which is `_WORTH_LISTING`.

    An unrecognised severity is listed, not dropped. The enumeration is
    closed, so a severity outside it means the finding was built by hand
    or by code that does not agree with the registry, and neither
    establishes that nothing is needed. Listing it costs one line that a
    reader can dismiss.
    """
    if sev not in _RECOGNISED:
        return True
    return sev in (_WORTH_LISTING if when is None else when)


def needs(findings) -> dict:
    """Divide what is absent by who can close it.

    `findings` is the list a check run produced. Nothing is recomputed
    here, so the list cannot disagree with the report it accompanies.
    """
    supply, answer, find = [], [], []
    unclassified = []
    judgements = []
    seen = set()
    nothing_absent = []

    for f in findings or ():
        name = f.get("check") if isinstance(f, dict) else getattr(f, "check", "")
        summary = (f.get("summary") if isinstance(f, dict)
                   else getattr(f, "summary", "")) or ""
        sev = _severity(f)

        row = ABSENCE_CLOSED_BY.get(name)
        if row is not None:
            kind, what, why, when = row
            # The table classifies and the severity triggers. A row says
            # what would close the item, and the severity says whether
            # anything is absent, so a check's INFO finding, which
            # reports its subject as present, is not listed.
            if _lists(sev, when):
                if name not in seen:
                    seen.add(name)
                    (supply if kind == "supply" else answer).append(
                        {"item": what, "why": why, "raised_by": name})
                continue
            if sev in _ASKS_FOR_NOTHING:
                # Counted and named. The count accompanies the list, so
                # a reader can see how many findings were examined to
                # produce it.
                nothing_absent.append(f"{name} [{sev}]")
                continue
            # The row does not apply at this severity, so the check is
            # reporting a verdict. Outside the severities its row names,
            # a check states a finding about the model rather than an
            # absence. `density.unsupported_atoms` is the example: at
            # UNCHECKED there is no map and the map is what to ask for,
            # while at WARNING the map was read and some atoms are not
            # supported, which no file closes. The finding is counted
            # and named in `judgements_excluded` rather than listed.
            if name not in seen:
                seen.add(name)
                judgements.append(
                    f"{name} [{sev}] (the row applies at "
                    f"{'/'.join(sorted(when))} only)")
            continue

        # A finding from a check the table does not name is still
        # accounted for. One that asks for nothing is counted in
        # `examined_and_nothing_absent`, a declared judgement is counted
        # in `judgements_excluded`, and any other is listed under
        # `not_classified` rather than dropped.
        if name != "metadata.required_fields" and not _lists(sev):
            nothing_absent.append(f"{name} [{sev}]")
            continue

        # A declared judgement is excluded and counted, not listed. A
        # verdict about the model is not something a depositor can
        # obtain, so it does not belong under a heading that asks for a
        # file. It is named in `judgements_excluded`, which keeps the
        # exclusion visible.
        if name in JUDGEMENTS:
            if name not in seen:
                seen.add(name)
                judgements.append(f"{name} [{sev}]")
            continue

        if name != "metadata.required_fields" and name not in seen:
            seen.add(name)
            unclassified.append(
                {"item": summary or name, "raised_by": name,
                 "why": ("this table does not record who can close this "
                         "one, so it is listed rather than dropped. The "
                         "finding itself is in the full report with its "
                         "evidence.")})
            continue

        # The metadata items name themselves in their summary, which is
        # how one check reports seven different absences.
        if name == "metadata.required_fields" and not _lists(sev):
            nothing_absent.append(f"{name} [{sev}]")
        elif name == "metadata.required_fields":
            for item in REQUIRED_ITEMS:
                if not summary.startswith(item):
                    continue
                where = PROVENANCE.get(item)
                if where is None:
                    # An item with no declared provenance is a gap in
                    # the table. It is listed with that reason, so the
                    # list a depositor works from is not shortened.
                    answer.append(
                        {"item": item,
                         "why": "no provenance is declared for this item, "
                                "so who can supply it is not recorded here",
                         "raised_by": name})
                    break
                if item == "collection temperature":
                    # Its provenance is an instrument and its source is
                    # a person. The item's own entry in
                    # `checks/metadata.py` reads "commonly absent from
                    # headers and known only to the person who was at
                    # the beamline", so it is placed under the question
                    # heading and not, on provenance alone, under the
                    # heading about image headers and processing logs.
                    # The other six items agree with their own `why`.
                    answer.append(
                        {"item": item,
                         "why": "commonly absent from image headers and "
                                "known to the person who was at the "
                                "beamline",
                         "raised_by": name})
                    break
                row = _KIND.get(where)
                if row is None:
                    # An unrecognised provenance value is listed with
                    # that reason rather than raised on, so one such
                    # value cannot cost the whole list. The declared
                    # values are `instrument` and `depositor`, and this
                    # branch is reached only if the table gains a
                    # third.
                    answer.append(
                        {"item": item,
                         "why": f"the provenance recorded for this item "
                                f"is {where!r}, which is not one of "
                                f"{', '.join(sorted(_KIND))}, so who "
                                f"can supply it is not established "
                                f"here",
                         "raised_by": name})
                    break
                kind, note = row
                (answer if kind == "answer" else find).append(
                    {"item": item, "why": note, "raised_by": name})
                break

    out = {
        "supply_a_file": supply,
        "answer_a_question": answer,
        "find_a_file": find,
        "not_classified": unclassified,
        # Excluded, with the reason. Not part of `n`, because `n` counts
        # what a depositor must still provide, and a judgement is not.
        "judgements_excluded": judgements,
        "n": 0,
        # The denominator accompanies the list. A short list and a list
        # assembled from no findings read the same, so the findings that
        # were examined and ask for nothing are named in the output.
        "examined_and_nothing_absent": sorted(set(nothing_absent)),
        "what_this_is_not": (
            "a verdict, and not a ranking. It lists what is absent and "
            "who can provide it. A model that supplies every item here "
            "can still be refused on its own merits. Items under "
            "`not_classified` are findings this table does not yet "
            "place: they are real and who closes them is not recorded "
            "here, so read the full report for those."),
    }
    # Computed from the buckets the renderer prints, so the total and the
    # printed rows cannot disagree.
    out["n"] = sum(len(out[k]) for k in BUCKETS)
    return out


def text(d: dict) -> str:
    """The list as a depositor reads it.

    Every bucket in `BLOCKS` is printed, and the printed rows are counted
    against `n`. Where the two differ the text says NOT A PASS and refers
    the reader to the JSON form, which carries every bucket.
    """
    examined = d.get("examined_and_nothing_absent") or [] if d else []
    if not d or not d.get("n"):
        # NOT A PASS. Nothing absent is not the same as ready, and the
        # count examined is stated so that an empty list can be told from
        # a list assembled from no findings.
        return ("NOTHING ABSENT that this view covers, over "
                f"{len(examined)} finding(s) examined. That is not a "
                "verdict: it covers items a depositor supplies, and says "
                "nothing about whether the model itself is acceptable.")
    out = ["WHAT YOU STILL NEED", "=" * 60]
    rendered = 0
    for key, head in BLOCKS:
        rows = d.get(key) or []
        if not rows:
            continue
        out.append("")
        out.append(head)
        for r in rows:
            rendered += 1
            out.append(f"  - {r['item']}")
            out.append(f"      {r['why']}")
            out.append(f"      raised by {r['raised_by']}")
    out.append("")
    if rendered != d["n"]:
        out.append(
            f"NOT A PASS: {rendered} item(s) printed against a total of "
            f"{d['n']}. This list is incomplete and the missing items are "
            f"in a bucket this renderer has no heading for. Read the JSON "
            f"form, which carries every bucket.")
    else:
        out.append(f"{rendered} item(s) above, which is every item this "
                   f"view counted.")
    if examined:
        out.append(
            f"NOT LISTED: {len(examined)} check(s) report the thing they "
            f"look for as present, or as nobody's to supply: "
            f"{', '.join(examined)}.")
    out.append(f"WHAT THIS IS NOT: {d['what_this_is_not']}")
    return "\n".join(out)
