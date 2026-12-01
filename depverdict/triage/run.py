# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Place every flag a validation report reader returns into one outcome.

The coverage figure is a figure over the flags the reader returned, which
is a smaller statement than the flags the report contains. The PDF
reader reconciles each list against the count the report declares for it,
and reports which declared sections of the report it has no handler for, so
for that reader a report-level denominator exists and travels beside the
result. The XML reader carries the rows as data, declares no per-list count
to reconcile against and supplies no section accounting, so for that reader
how much of the report was read is UNMEASURED rather than complete.
`READER_CAPABILITY` states this per reader, every record carries it, and
`triage` passes it through to its caller.

The unit is a flag and not an operation. Several operations may address
one flag, one operation may address several, and a flag can survive an
accepted move. An accepted-operation fraction therefore says nothing about
how much of the report was answered, and the two denominators have to be
visible separately: coverage over the flags the reader returned, and
performance over the flags an operation was eligible to address.

The outcome is computed and not advised. Each outcome below is reached
from a measurement: an applied operation and its before and after values, a
decline and the number that declined it, a density verdict at those
coordinates, or the absence of an operation for that flag class. A
crystallographer still decides what to do; what they decide from is
reproducible from the command line and identical between runs. An outcome
that depended on a model's judgement would not be.

Not decided here: which action is scientifically correct for a residue.
For a flag class with no operation the triage applies (`chirality`,
`ramachandran`) it reports that, and returns the evidence it has. A
chirality flag is corrected inside the improvement loop instead
(`protein.fix_ca_hand`, `ligand.rebuild_hand`), whose records the triage
does not read.
"""
from __future__ import annotations

import pathlib

import gemmi

OUTCOMES = (
    "resolved_verified",
    "applied_awaiting_verification",
    "declined_would_damage",
    "not_assessed",
    "not_supported_by_data",
    "needs_judgement",
    "no_operation",
    "unchecked",
)

#: An applied operation is not a resolved flag. `resolved_verified` requires
#: a measurement under the criterion the flag was raised under, which for a
#: wwPDB flag means a new validation report. Nothing this package computes
#: can supply that: the restraint library's standard deviations are not the
#: archive's, so an operation that satisfies the library says nothing about
#: whether the report would still raise the flag. An accepted edit therefore
#: reports `applied_awaiting_verification` and stays there until a report
#: says otherwise.
#:
#: An operation is matched to a flag by the atoms the flag names (see
#: `_targets`) and not by residue, so an edit elsewhere in a residue does not
#: mark that residue's other flags as addressed.
VERIFIED_NEEDS_A_NEW_REPORT = True

#: Which operation kinds can target which flag class. An operation of
#: another kind at the same residue is not evidence about this flag.
OPERATION_FOR_FLAG = {
    "bond": ("bond",),
    "angle": ("angle", "tau"),
    "planarity": ("idealise",),
    "clash": ("flip",),
    "rotamer": ("rotamer",),
}

#: Which flag classes an operation in this package can address at all.
#: A class with no operation is still counted and reported rather than
#: omitted (as `no_operation` where no map was supplied, and on the density
#: evidence where one was), because a denominator that hides what was out of
#: scope overstates coverage.
ADDRESSABLE = {
    "bond": ("bond",),
    "angle": ("angle", "tau"),
    "planarity": ("idealise",),
    "chirality": (),
    "ramachandran": (),
    # A rotamer operation exists and abstains unless its conditions hold.
    # It proposes a target only where a strict majority of the NCS copies
    # agree on a conformation the evaluator accepts, that conformation's
    # density beats the flagged copy's, and the flagged copy is itself
    # unsupported by the map. A flag that does not meet them is reported
    # with the condition it failed, which is a different statement from
    # having no operation at all.
    "rotamer": ("rotamer",),
    # The real-space operations address this class. Naming them here
    # makes an RSRZ flag addressable and is not a licence to act: a
    # refit is proposed only where the gap is within what a refit
    # reaches and the density supports the destination, and the
    # deciding branches and the pre-write gate apply as for any other
    # operation.
    "rsrz": ("real_space.apply_fits", "coot_rsr.refine_flagged"),
    # `geometry.declash` relieves a close contact where the data
    # licenses the move. Clashes are the largest flag class in a
    # typical entry (`134` of `256` rows in one measured package).
    "clash": ("flip", "geometry.declash"),
}

#: Whether a density verdict is independent evidence about a flag of this
#: class. RSRZ is itself a real-space fit statistic, so a density verdict of
#: "not placed" at an RSRZ outlier is close to the same measurement twice and
#: corroborates nothing. The geometric and contact classes are independent of
#: the map, so for those the verdict is evidence the flag did not contain.
INDEPENDENT_OF_DENSITY = {
    "ramachandran": True, "rotamer": True, "clash": True,
    "bond": True, "angle": True, "planarity": True, "chirality": True,
    "rsrz": False,
}

#: The density verdicts that say the atoms are not placed where the model
#: puts them. A geometry correction at those coordinates moves atoms the
#: data does not locate, so the flag is reported against the evidence rather
#: than against the geometry.
UNSUPPORTED = ("backbone_not_in_density", "sidechain_absent")


def _atoms_of(flag) -> frozenset:
    """The atom names a flag names, where it names any."""
    raw = flag.get("atoms") or flag.get("atom") or ""
    if isinstance(raw, (list, tuple, set)):
        return frozenset(str(x).strip() for x in raw if str(x).strip())
    return frozenset(x for x in str(raw).replace(",", "-").split("-")
                     if x.strip())


def _targets(flag, op) -> bool:
    """Does this operation address this flag, rather than its residue?

    An operation is evidence about a flag only if it is of a kind that can
    address that class, the flag names its atoms, and the operation moved
    or acted on every atom the flag names. A bond edit at N-CA says
    nothing about a clash on CB.
    """
    kinds = OPERATION_FOR_FLAG.get(flag.get("kind"), ())
    if op.get("op") not in kinds:
        return False
    want = _atoms_of(flag)
    if not want:
        # A flag naming no atom cannot be matched by atom. It is reported as
        # unmatched rather than credited to a nearby operation.
        return False
    touched = set(op.get("atoms") or []) | set(op.get("atoms_moved") or [])
    touched = {str(a).strip() for a in touched}
    # Every atom the flag names, not any one of them. With an
    # intersection, an operation on CA-CB would match a flag on N-CA
    # through CA although it does not touch the restraint the flag names.
    return want <= touched


#: A decline whose reason is a missing input is not evidence that the move
#: would damage the model. These substrings mark the reasons that are about
#: absent knowledge rather than a measured acceptance condition.
MISSING_INPUT = (
    "restraint library defines no",
    "is not in the Chemical Component Dictionary",
    "carries no conformer",
    "the library defines no",
    "gives this angle no standard deviation",
    "gives this bond no standard deviation",
    "is not modelled",
    "no atom beyond",
)


def _key(chain, resnum, icode=""):
    return (str(chain), str(resnum).strip(), (icode or "").strip())


def _split_resnum(raw: str):
    """'109' or '109A' -> ('109', '') or ('109', 'A')."""
    t = str(raw).strip()
    if t and t[-1].isalpha():
        return t[:-1], t[-1]
    return t, ""


def _as_resnum(v):
    """A residue number as text, with the trailing `.0` a float carries.

    The XML parses the number as a float. Left as `213.0`, it would reach
    a consumer that splits an insertion code off the end and reads `0` as
    one.
    """
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


#: The literal the XML writes in `rota` and `rama` for an outlier.
OUTLIER = "OUTLIER"
#: The real-space Z above which the archive counts a residue an outlier.
#: Checked against the percentage the report declares, not assumed: on
#: one returned report this gives 3 of 216, and that report states 1.41
#: per cent, which is 3.0.
RSRZ_OUTLIER = 2.0

#: What each reader can account for, by reader, because the two answer the
#: coverage question differently and a caller cannot tell which one ran from
#: the flag list alone. Two separate properties, and neither implies the
#: other:
#:
#:   reconciles_each_list   whether a parsed list can be compared against a
#:                          count the report declares for that list, which
#:                          is what detects a short read within a class.
#:   accounts_for_sections  whether the reader can say that a declared
#:                          section of the report has no handler here and
#:                          was therefore not read at all, which is the
#:                          only denominator that covers the whole report.
#:
#: Declared here and asserted against the behaviour by
#: tests/test_reader_capability.py, which requires each reader's record to
#: carry an accounting exactly where it claims to reconcile and a section
#: count exactly where it claims to account for sections.
READER_CAPABILITY = {
    "pdf": {
        "reconciles_each_list": True,
        "accounts_for_sections": True,
        "reports_ligand_geometry_coverage": True,
        "because": (
            "the lists are extracted from text and can be truncated, so "
            "each is checked against the count the report states for it, "
            "and every declaration line in the extracted text is recorded "
            "with whether a handler claimed it"),
    },
    "xml": {
        "reconciles_each_list": False,
        "accounts_for_sections": False,
        # Measured. The XML's per-residue `mogul_bonds_rmsz` is the obvious
        # candidate and does not answer the question: over the 200-entry
        # cohort it is absent on 3777 non-polymer rows in 93 of 200 entries,
        # because it is absent for nucleic-acid residues and for monatomic
        # ions as well as for components with no dictionary entry.
        "reports_ligand_geometry_coverage": False,
        "because": (
            "the XML carries the rows as data and declares neither a "
            "per-list count to reconcile them against nor a section "
            "structure to count handlers over, so no short read and no "
            "unread section can be detected from it. How much of the "
            "report was read is UNMEASURED, which is not a clean "
            "accounting"),
    },
}


def looks_like_xml(path: str) -> bool:
    """Is this an XML document, read from its first bytes?

    Not from the extension. A report saved under the wrong suffix is
    still the format it is, and a dispatch on the name would send it to
    a reader that cannot read it and report that reader's failure as a
    fact about the file.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(512).lstrip()
    except OSError:
        return False
    return head.startswith(b"<?xml") or head.startswith(b"<wwPDB")


def read_report(report: str) -> dict:
    """The outlier lists, from whichever format this report is in.

    Either format, dispatched on content and not on the name. A report
    saved under the wrong suffix is still the format it is.

    The XML is preferred wherever it is what was supplied. It carries the
    rows as data and needs no text extraction, so it cannot break a row
    across lines or mix a watermark fragment into one. The PDF reader
    refuses a report whose lists do not reconcile against the counts the
    report declares: of three real reports it refused two, and the XML
    reader read all three.

    The two readers account for different things, and the record says which
    one ran and what it could account for. `source` names the reader,
    `reader_capability` carries its two declarations, and the keys they
    govern are absent rather than zero where the reader cannot supply them:
    `accounting` is None for the XML, as is `n_declared_sections`. An
    absent accounting is not a clean one: read as a zero, either key would
    report complete coverage of a report whose coverage was not measured.
    """
    if looks_like_xml(report):
        from ..diagnose.valreport import ValidationReport
        r = ValidationReport(report)
        geom = r.geometry_outliers()
        out = {k: list(v) for k, v in geom.items() if isinstance(v, list)}
        # The chirality outliers, which the XML declares as their own
        # element under each residue, so that a chirality flag is placed
        # by the triage as the PDF reader's is.
        out["chirality"] = [dict(x) for x in r.chiral_outliers()]
        # One class name for both readers. The XML reader calls the
        # planarity class `plane` and the PDF reader `planarity`, and the
        # consumers of this function are keyed on `planarity`.
        if "plane" in out:
            if "planarity" in out:
                raise ValueError("the report reader returned both `plane` "
                                 "and `planarity`, so the two cannot be "
                                 "merged without counting a row twice")
            out["planarity"] = out.pop("plane")
        pairs = r.clash_pairs()
        # One row shape for both readers. The XML carries a contact as
        # two nested atom records and the PDF reader flattens it into
        # resnum1/chain1/atom1 and the same with 2, which is the shape
        # every consumer of this function reads. The XML's shape is
        # flattened here rather than at each caller.
        out["clash"] = []
        for pr in pairs.get("pairs", []):
            a1, a2 = pr.get("atom_1") or {}, pr.get("atom_2") or {}
            out["clash"].append({
                "chain1": a1.get("chain"),
                "resnum1": _as_resnum(a1.get("resnum")),
                "resname1": a1.get("resname"),
                "atom1": a1.get("atom"),
                "chain2": a2.get("chain"),
                "resnum2": _as_resnum(a2.get("resnum")),
                "resname2": a2.get("resname"),
                "atom2": a2.get("atom"),
                "overlap": pr.get("clashmag"),
                "dist": pr.get("dist"),
                "cid": pr.get("cid")})
        # The XML parses a residue number as a float, so `77` arrives as
        # `77.0`, and a consumer that splits an insertion code off the end
        # would read `0` as one. Normalised once here, for every row shape,
        # rather than at each of the places that consume them.
        def _norm(row):
            out = dict(row)
            if "resnum" in out:
                out["resnum"] = _as_resnum(out["resnum"])
            return out

        rows = [_norm(x) for x in r.residues()]
        for k in list(out):
            out[k] = [_norm(x) if isinstance(x, dict) else x
                      for x in out[k]]
        # The markers the XML carries. `rota` and `rama` hold a conformer
        # name, with the literal "OUTLIER" where the residue is one, and
        # `rsrz` holds a value for every residue that has one, so a
        # real-space outlier is a value above `RSRZ_OUTLIER` and not the
        # presence of a value. Both readings are checked against the
        # percentages the report declares.
        out["rsrz"] = [x for x in rows
                       if x.get("rsrz") is not None
                       and float(x["rsrz"]) > RSRZ_OUTLIER]
        out["ramachandran"] = [x for x in rows
                               if str(x.get("rama", "")).upper() == OUTLIER]
        out["rotamer"] = [x for x in rows
                          if str(x.get("rota", "")).upper() == OUTLIER]
        return {"outliers": out, "source": "xml", "path": report,
                # Which denominators this reader can supply, in the record
                # rather than in prose, with the classes it returned on
                # this file beside the two declarations.
                "reader_capability": {**READER_CAPABILITY["xml"],
                                      "classes_returned": sorted(out)},
                # The same keys the PDF branch returns, so that a
                # consumer written against one reader works with the
                # other.
                "report": str(pathlib.Path(report)),
                # Not determined, rather than False. The PDF states on its
                # face whether it is preliminary; the XML carries no such
                # marker, and answering False would assert a full report
                # on no evidence.
                "is_preliminary": None,
                "is_preliminary_not_determined_because": (
                    "the validation XML carries no preliminary marker. "
                    "The PDF states one on its first page."),
                # The XML reader does not reconcile each list against a
                # declared count, because the XML declares none: it
                # carries the rows themselves. So there is no accounting
                # to report and saying so is not the same as reporting a
                # clean one.
                "accounting": None,
                "accounting_absent_because": (
                    "the XML carries the rows as data and declares no "
                    "per-list count to reconcile them against, so there "
                    "is no short-read to detect. The PDF reader's "
                    "accounting exists because its lists are extracted "
                    "from text and can be truncated."),
                "unpaired_contacts": list(pairs.get("unpaired", [])),
                "what_this_is": (
                    "read from the report's XML, which carries the rows "
                    "as data. No text was extracted and no row was "
                    "reassembled."),
                # Not available from the XML, and the reason is measured.
                # The XML's `mogul_bonds_rmsz` is the obvious candidate
                # and it does not answer the question: over the 200-entry
                # cohort it is absent on 3777 non-polymer rows in 93 of
                # 200 entries, because it is absent for nucleic-acid
                # residues and for monatomic ions as well as for components
                # with no definition. The PDF's `Atoms n/?` column carries
                # the specific fact.
                "ligand_geometry_coverage": None,
                "ligand_geometry_coverage_absent_because": (
                    "the XML carries no count of the atoms a component's "
                    "dictionary defines, and its per-residue Mogul RMSZ is "
                    "absent for three different reasons. Supply the PDF "
                    "from the same validation session for this denominator.")}
    from ..diagnose import valreport_pdf as vp
    # Which ligand copies the report's geometry verdict covers. A component
    # with no Chemical Component Dictionary entry is excluded from Mogul
    # analysis and the section then prints "There are no bond length
    # outliers", scoped to what it did analyse. This is a denominator, so it
    # travels with the other three rather than as a finding.
    #
    # Read first, and carried onto a refusal. `outliers` refuses a PDF whose
    # declared counts do not reconcile. That refusal concerns the outlier
    # lists; the coverage is independently accounted, coming from the
    # Ligands and Mogul tables, and does not depend on the clash list
    # reconciling. Only the PDF can supply this denominator, so it is
    # attached to the exception for the caller to report.
    coverage = vp.ligand_geometry_coverage(report)
    try:
        d = vp.outliers(report)
    except vp.ReportUnreadable as e:
        e.ligand_geometry_coverage = coverage
        raise
    d["ligand_geometry_coverage"] = coverage
    d.setdefault("source", "pdf")
    d.setdefault("path", report)
    d.setdefault("reader_capability",
                 {**READER_CAPABILITY["pdf"],
                  "classes_returned": sorted(d.get("outliers") or {})})
    return d


def flags_from_report(report: str) -> tuple[list, dict]:
    """Every per-residue flag the reader returns, and the reader's accounting.

    Either format. `read_report` dispatches on the content of the file and
    prefers the XML where that is what was supplied, so this accepts the PDF
    a depositor keeps and the XML from the same session.

    The completeness guarantee is the PDF reader's, and it is a guarantee
    within a class: that reader checks each list against the count the report
    states for it and refuses a short read, so a class it returns is either
    whole or the call raises. The XML reader has no count to check against
    and refuses nothing on that ground.

    Neither reader establishes that the whole report was read. That is a
    separate denominator over the report's declared sections, which only the
    PDF reader supplies; the second element of the returned pair carries
    `reader_capability`, the accounting where there is one, and the section
    counts where the reader can count them.
    """
    d = read_report(report)
    flags = []
    # Every class the reader returns, not a list written here, so that a
    # class added to the reader is not absent from the triage.
    for kind, rows in d["outliers"].items():
        if kind == "clash":
            continue
        for row in rows:
            num, ic = _split_resnum(row["resnum"])
            flags.append({"kind": kind, "chain": row["chain"],
                          "resnum": num, "icode": ic,
                          "resname": row["resname"],
                          # The atoms a standard-geometry row names, which
                          # is what lets an operation be matched to this
                          # flag rather than to its residue.
                          "atoms": row.get("atoms"),
                          "group": row.get("group"),
                          # The XML reader's statement of which plane it
                          # measured; the text reader states it as `group`.
                          "plane_type": row.get("plane_type"),
                          "z": row.get("z"),
                          "observed": row.get("observed"),
                          # The report's own expected value, under either
                          # reader's name for it: the PDF reader calls it
                          # `ideal` and the XML reader `report_mean`. The
                          # sigma comes with it, because a target without
                          # one cannot be scored against the report.
                          "ideal": (row.get("ideal")
                                    if row.get("ideal") is not None
                                    else row.get("report_mean")),
                          "report_stdev": row.get("report_stdev"),
                          # The archive's own link id. An angle spanning a
                          # peptide or phosphodiester bond is restrained by
                          # a LINK record and its three atoms are not one
                          # residue's, so an operation writing a
                          # one-residue restraint for it acts on a
                          # different angle. The id is passed on, so that
                          # a consumer does not infer it from atom names.
                          "link": row.get("link"),
                          "value": row.get("rsrz")})
    # A close contact is one flag naming two residues. It is recorded once,
    # against the first atom's residue, with the partner carried, so the
    # count reconciles with the number the report states.
    for row in d["outliers"].get("clash", []):
        num, ic = _split_resnum(row["resnum1"])
        flags.append({"kind": "clash", "chain": row["chain1"],
                      "resnum": num, "icode": ic,
                      "resname": row["resname1"],
                      "atom": row["atom1"],
                      "partner": f"{row['chain2']}/{row['resname2']}"
                                 f"{row['resnum2']} {row['atom2']}",
                      "value": row["overlap"]})
    return flags, d


def denominator_lines(t: dict) -> list:
    """The denominators of a triage as text lines.

    One function for every text surface, so the command line and the
    server state them identically. The lines are `coverage` (flags the
    reader returned), `report` (declared sections, frequently UNMEASURED),
    `ligands` (copies the geometry verdict covers), `eligible` and
    `addressed`. They answer different questions: a figure over the flags
    read is labelled as such, because a reader would otherwise take a bare
    `coverage` figure for the report.
    """
    decl = t.get("report_sections_declared")
    if decl is None:
        report_line = (
            "report     UNMEASURED: this reader supplies no section "
            "accounting, so how much of the report was read was not "
            "established")
    else:
        report_line = (
            f"report     {decl} declared section(s), "
            f"{t.get('report_sections_without_a_handler')} with no handler "
            f"here, carrying "
            f"{t.get('flags_declared_in_sections_without_a_handler')} "
            f"declared flag(s) that were never examined")
    return [
        f"coverage   {t['flags_read']} of {t['flags_read']} flag(s) this "
        f"reader returned, placed in an outcome",
        report_line,
        ligand_line(t.get("ligand_geometry_coverage"),
                    t.get("ligand_geometry_coverage_absent_because")),
        f"eligible   {t['flags_an_operation_could_address']} flag(s) an "
        f"operation in this package could address at all",
        f"addressed  {t['of_those_corrected_or_declined']} of those applied "
        f"or declined",
    ]


def ligand_line(cov, absent_because: str | None = None) -> str:
    """The ligand-coverage denominator, as one line.

    A separate function because the refusal path prints it too: `outliers`
    refuses a report whose declared counts do not reconcile, and the
    coverage attached to that exception is formatted here for the caller.

    A monatomic copy is reported as having nothing to analyse rather than as
    uncovered, so that an entry carrying a metal ion or a halide does not
    read as one whose geometry verdict is incomplete.
    """
    if cov is None:
        return ("ligands    UNMEASURED: " + (
            absent_because
            or "this reader does not report which ligand copies the "
               "report's geometry verdict covers"))
    a = cov["accounting"]
    if a["state"] == "report states no ligands":
        return ("ligands    the report states this entry has no ligand, so "
                "there is nothing for the geometry verdict to cover")
    if a["state"] == "no ligands table found":
        return ("ligands    NO VERDICT: no Ligands table was found and the "
                "report does not say it has none, so coverage was not "
                "established. This is not an entry with no ligand")
    held = cov.get("unanalysed_withheld") or []
    mono = cov.get("unanalysed_monatomic") or []
    if held:
        named = ", ".join(f"{u['comp']} {u['chain']}/{u['res']}"
                          for u in held[:6])
        extra = f" and {len(held) - 6} more" if len(held) > 6 else ""
        tail = (f". A further {len(mono)} monatomic cop(ies) have no bond "
                f"or angle to analyse" if mono else "")
        return (f"ligands    {a['analysed_copies']} of "
                f"{a['modelled_copies']} modelled ligand cop(ies) were "
                f"analysed against Mogul. The report's 'no outliers' "
                f"verdict does NOT cover: {named}{extra}{tail}")
    if mono:
        return (f"ligands    {a['analysed_copies']} of "
                f"{a['modelled_copies']} modelled ligand cop(ies) analysed; "
                f"the other {len(mono)} are monatomic and have no bond or "
                f"angle to analyse, so the verdict covers everything it can")
    return (f"ligands    {a['analysed_copies']} of "
            f"{a['modelled_copies']} modelled ligand cop(ies) "
            f"analysed, so the geometry verdict covers them all")


def triage(model: str, report: str, maps: str = "",
           geometry_record: dict | None = None) -> dict:
    """One outcome per flag, with the measurement that produced it."""
    # The model is read before any model-dependent outcome is emitted. With
    # no maps supplied nothing else here needs the coordinate file, so
    # without this check a path naming no file would yield a full set of
    # counts and outcomes that appear to describe it.
    mp = pathlib.Path(model)
    if not mp.is_file():
        raise FileNotFoundError(
            f"{model} is not a file, so nothing here would describe the "
            f"model it names. No triage was produced.")
    try:
        _st = gemmi.read_structure(str(mp))
        _st.setup_entities()
    except Exception as exc:                                 # noqa: BLE001
        raise ValueError(
            f"{model} could not be read as a coordinate file "
            f"({type(exc).__name__}: {exc}), so no outcome can be attached "
            f"to a residue in it. No triage was produced.") from exc

    flags, reader = flags_from_report(report)

    # The report is compared against the model it is claimed to describe.
    # A report and a model arrive as two paths with no cryptographic
    # relationship, so every flag below rests on the assumption that they
    # belong together. The comparison is over residue identity and is
    # reported rather than asserted: it can refute a pairing and it cannot
    # confirm one.
    from ..diagnose import binding
    _model_res = binding.model_residue_names(_st)
    _cmp = binding.compare_resnames(_model_res, flags)
    pairing = {
        "flags_matching_a_residue_in_the_model": _cmp["agrees"],
        "flags_naming_a_residue_absent_from_the_model":
            _cmp["absent_from_model"],
        "flags_naming_a_different_residue_type": _cmp["disagrees"],
        "flags_with_no_residue_name_to_compare":
            _cmp["positions_with_no_residue_name"],
        "status": _cmp["status"],
        "examples_absent": _cmp["examples_absent"],
        "examples_mismatched": _cmp["examples"],
        # Every flag the pairing refutes is named here, not only counted, so
        # a consumer can see which rows carry no verdict without re-deriving
        # the comparison.
        "flags_quarantined": sorted(
            f"{c}/{n}{ic}" for (c, n, ic)
            in (_cmp["contradicted_keys"] | _cmp["absent_keys"])),
        "what_this_establishes": (
            "that the report's residue identities are consistent with this "
            "model's, which can REFUTE a pairing and cannot confirm one. Two "
            "models of the same protein agree on every residue identity and "
            "are different models. Nothing here is a cryptographic binding "
            "between the report and the file. Every flag this comparison "
            "refutes is held without a verdict and is listed in "
            "`flags_quarantined`."),
    }
    if flags and _cmp["agrees"] == 0 and _cmp["status"] != binding.UNCHECKED:
        raise ValueError(
            f"no flag in {report} names a residue this model carries under "
            f"the name the report gives it, so the report does not describe "
            f"this model ({model}). No triage was produced. "
            f"{_cmp['refusal']}")

    # Density evidence, where maps were supplied. Absent maps is an absent
    # input, not a verdict: the flags that would have rested on it are
    # reported `unchecked` and counted.
    verdicts, map_error = {}, ""
    if maps:
        from ..diagnose.run import diagnose
        d = diagnose(str(model), str(maps))
        map_error = d.get("map_error") or ""
        for r in d["residues"]:
            verdicts[_key(r["chain"], r["seqid"], r["icode"])] = \
                r.get("density_verdict")

    # What the geometry run did, keyed by residue, where one was supplied.
    applied, declined = {}, {}
    for op in (geometry_record or {}).get("operations_applied", []):
        applied.setdefault(_key(op.get("chain"), op.get("seqid"),
                                op.get("icode")), []).append(op)
    for op in (geometry_record or {}).get("operations_declined", []):
        declined.setdefault(_key(op.get("chain"), op.get("seqid"),
                                 op.get("icode")), []).append(op)

    quarantined_keys = _cmp["contradicted_keys"] | _cmp["absent_keys"]
    out = []
    for f in flags:
        k = _key(f["chain"], f["resnum"], f["icode"])
        verdict = verdicts.get(k)
        ops = ADDRESSABLE.get(f["kind"], ())
        row = dict(f)
        row["density_verdict"] = verdict
        # A flag naming a residue this model does not carry is placed on
        # that fact. Every explanation below describes a residue in the
        # model and does not apply to it. The pairing block above reports
        # the count; this puts each such flag in an outcome of its own.
        if k in quarantined_keys:
            # No verdict at a position the pairing refutes. The density
            # verdict is cleared rather than left in place: it is measured
            # on whatever residue the model carries here, and beside this
            # flag it would attribute the model's evidence to a residue
            # the report does not describe.
            row["density_verdict"] = None
            row["outcome"] = "unchecked"
            row["because"] = binding.quarantine_reason(f, _model_res.get(k))
            out.append(row)
            continue

        hit = [o for o in applied.get(k, []) if _targets(f, o)]
        refused = [o for o in declined.get(k, []) if _targets(f, o)]
        if hit:
            o = hit[0]
            row["outcome"] = "applied_awaiting_verification"
            row["operations"] = [o.get("op") for o in hit]
            row["because"] = (
                f"{len(hit)} operation(s) targeting this flag's atoms were "
                f"applied ({', '.join(o.get('op') for o in hit)}). The "
                f"restraint it targeted now measures Z "
                f"{o.get('z_after')} against {o.get('z_before')} before, "
                f"against the restraint library. **That is not the "
                f"criterion this flag was raised under.** Whether the "
                f"report still raises it requires a new validation report.")
        elif refused:
            o = refused[0]
            why = str(o.get("declined") or "")
            if any(m in why for m in MISSING_INPUT):
                row["outcome"] = "not_assessed"
                row["because"] = (
                    f"an operation for this flag could not be evaluated "
                    f"because an input was missing: {why} Missing knowledge "
                    f"is not evidence that the move would damage the model.")
            else:
                row["outcome"] = "declined_would_damage"
                row["because"] = why
        elif verdict in UNSUPPORTED:
            row["outcome"] = "not_supported_by_data"
            indep = INDEPENDENT_OF_DENSITY.get(f["kind"], True)
            row["density_is_independent_evidence"] = indep
            row["because"] = (
                f"the density verdict at these coordinates is {verdict}, so "
                f"the atoms this flag is raised against are not placed by "
                f"the experiment. Correcting the geometry here moves atoms "
                f"the data does not locate."
                + ("" if indep else
                   " NOTE: an RSRZ flag is itself a real-space fit "
                   "statistic, so this verdict is close to the same "
                   "measurement a second time and is not independent "
                   "corroboration of it."))
        elif not ops:
            if maps and not map_error:
                row["outcome"] = "needs_judgement"
                row["because"] = (
                    f"a {f['kind']} flag is corrected by changing a "
                    f"conformation, which this package does not do. The "
                    f"density verdict here is {verdict or 'not assessed'}, "
                    f"so the site is modelled where the data supports it and "
                    f"the conformation is the question.")
            elif maps:
                row["outcome"] = "unchecked"
                row["because"] = (f"map coefficients were supplied and "
                                  f"refused: {map_error}")
            else:
                row["outcome"] = "no_operation"
                row["because"] = (
                    f"a {f['kind']} flag is corrected by changing a "
                    f"conformation, which this package does not do, and no "
                    f"map was supplied to say whether the data supports the "
                    f"atoms as modelled.")
        else:
            row["outcome"] = "needs_judgement"
            row["because"] = (
                f"an operation exists for a {f['kind']} flag "
                f"({', '.join(ops)}) and none was proposed at this residue, "
                f"so the measurement did not find it correctable here.")
        out.append(row)

    counts = {o: sum(1 for r in out if r["outcome"] == o) for o in OUTCOMES}
    by_kind = {}
    for r in out:
        by_kind.setdefault(r["kind"], {}).setdefault(r["outcome"], 0)
        by_kind[r["kind"]][r["outcome"]] += 1

    # Every flag lands in exactly one outcome, and the total must equal what
    # was read. A triage whose parts do not sum to its input has lost or
    # double-counted a flag, and either makes the coverage figure wrong.
    if sum(counts.values()) != len(flags):
        raise RuntimeError(
            f"{len(flags)} flag(s) were read and {sum(counts.values())} were "
            f"placed, so the triage has lost or duplicated a flag and its "
            f"coverage figure cannot be quoted.")

    eligible = sum(1 for r in out if ADDRESSABLE.get(r["kind"]))
    unsupported = [r for r in out if r["outcome"] == "not_supported_by_data"]
    unsupported_independent = [
        r for r in unsupported if INDEPENDENT_OF_DENSITY.get(r["kind"], True)]
    # Applied, verified and refused are reported as separate counts. A
    # justified refusal is a useful outcome and is not a correction, so
    # the sum below is labelled `addressed` (applied or declined) and is
    # not a success rate.
    applied_n = counts["applied_awaiting_verification"]
    verified_n = counts["resolved_verified"]
    refused_n = counts["declined_would_damage"]
    addressed = applied_n + refused_n
    # The outer denominator, or the fact that there is none. A reader that
    # does not report its section coverage has not established that it read
    # the whole report, and `0 sections without a handler` would say it had.
    _sections = reader.get("n_declared_sections")
    _no_handler = reader.get("n_sections_without_a_handler")
    _unhandled = reader.get("sections_without_a_handler") or []
    if _sections is None:
        _how_much_of_the_report = (
            "How much of the REPORT was read is UNMEASURED here: the reader "
            "supplied no section accounting, so this result cannot say "
            "whether a declared section went unexamined. That is not the "
            "same as none having done")
    else:
        _how_much_of_the_report = (
            f"How much of the REPORT was read is the separate number: of "
            f"{_sections} declared section(s), {_no_handler} "
            f"{'has' if _no_handler == 1 else 'have'} no "
            f"handler in this reader and their "
            f"{reader.get('flags_declared_in_sections_without_a_handler')} "
            f"declared flag(s) were never examined"
            + (": " + "; ".join(e["text"] for e in _unhandled[:4])
               if _unhandled else ""))
    return {
        "model": str(pathlib.Path(model)),
        "report": reader.get("report") or str(pathlib.Path(report)),
        "report_is_preliminary": reader.get("is_preliminary"),
        "report_is_preliminary_not_determined_because":
            reader.get("is_preliminary_not_determined_because"),
        "report_model_pairing": pairing,
        "reader_source": reader.get("source"),
        # Which reader ran and what it can account for. Carried so a
        # consumer does not have to infer the denominator's existence from
        # whether a key is None.
        "reader_capability": reader.get("reader_capability"),
        "reader_accounting": reader.get("accounting"),
        "reader_accounting_absent_because":
            reader.get("accounting_absent_because"),
        "ligand_geometry_coverage": reader.get("ligand_geometry_coverage"),
        "ligand_geometry_coverage_absent_because":
            reader.get("ligand_geometry_coverage_absent_because"),
        # The outer denominator: how much of the report this reader has a
        # handler for at all, which no tally over the handled classes can
        # express. A section with no handler is content that was not read.
        "report_sections_declared": _sections,
        "report_sections_without_a_handler": _no_handler,
        "report_sections_without_a_handler_detail":
            reader.get("sections_without_a_handler"),
        "flags_declared_in_sections_without_a_handler":
            reader.get("flags_declared_in_sections_without_a_handler"),
        "maps": str(maps) if maps else None,
        "map_error": map_error or None,
        "flags_read": len(flags),
        "counts": counts,
        "by_flag_class": by_kind,
        "flags_an_operation_could_address": eligible,
        "applied_awaiting_verification": applied_n,
        "resolved_verified": verified_n,
        "justified_refusals": refused_n,
        "verification_requires": (
            "a new wwPDB validation report. No count here is a count of "
            "resolved report flags, and resolved_verified is zero until one "
            "exists."),
        "not_supported_by_data_total": len(unsupported),
        "not_supported_by_data_on_independent_evidence":
            len(unsupported_independent),
        "of_those_corrected_or_declined": addressed,
        "flags": out,
        "scope": (
            f"every one of the {len(flags)} flags this reader returned is "
            f"placed in exactly one outcome, which is a property of the "
            f"classification and not a measure of how much of the report "
            f"was read. " + _how_much_of_the_report
            + f". Performance is {addressed} of {eligible} flags an "
            f"operation in this package could address at all. The "
            f"denominators differ and none is hidden: a flag class with "
            f"no operation is counted, not omitted. Of the "
            f"{len(unsupported)} flags the density places outside the "
            f"model's coordinates, {len(unsupported_independent)} are of a "
            f"class independent of the map; the rest are RSRZ, which is "
            f"itself a real-space fit statistic, so for those the verdict "
            f"restates the flag rather than corroborating it. Nothing here "
            f"states which action is scientifically correct for a "
            f"residue."),
    }
