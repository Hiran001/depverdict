# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Annotations OneDep requires that are not in any automatically generated file.

These are the fields that live in a lab notebook rather than in the output of
any program, and are therefore the ones routinely missing at deposition time.
"""
from __future__ import annotations
import re
from .registry import UNCHECKED, check, Finding, Context, REQUIRED, WARNING, INFO

#: A FASTA header names its organism in square brackets, by convention:
#: `>example_1 example protein [Nullibacter exemplaris strain 1]`. The
#: pattern is deliberately narrow and does not attempt to read an organism
#: out of prose.
_FASTA_ORGANISM = re.compile(r"^>.*?\[([^\[\]]{3,80})\]\s*$", re.M)


def organism_candidates(notes_text: str) -> list:
    """Organisms named by a FASTA header in the accompanying text.

    The source organism is required and lives in the coordinate file, and a
    sequence file supplied alongside it routinely names the organism in its
    header. Reading it there gives the finding a candidate to confirm
    rather than a bare request.

    Returns (organism, the header line it came from), de-duplicated on the
    organism, in the order encountered. The header travels with the name so
    that a finding can quote its source rather than assert a name.

    The result is not an identification. A header is what somebody typed
    when the file was made, the sequence may have been edited since, and a
    construct's organism is a fact about the experiment. A candidate is
    supplied with its provenance and never satisfies the requirement.

    On text with no such header: an empty list, which the caller reports as
    nothing found rather than as nothing present.
    """
    out, seen = [], set()
    for m in _FASTA_ORGANISM.finditer(notes_text or ""):
        name = " ".join(m.group(1).split())
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        out.append((name, " ".join(m.group(0).split())[:160]))
    return out


#: Who can supply each item, which is a different question from whether
#: it is required.
#:
#:   `depositor`  nobody can derive it. It is a fact about how the
#:                sample was made or how the data was collected, and it
#:                lives in a notebook or a beamline log.
#:   `instrument` it is in a file the depositor already has, usually
#:                an image header or a processing log, and a tool can
#:                read it from there.
#:
#: The two call for different actions: one is a question to answer, the
#: other is a file to find.
PROVENANCE = {
    "experimental method": "instrument",
    "source organism": "depositor",
    "expression host": "depositor",
    "crystallisation conditions": "depositor",
    "wavelength": "instrument",
    "beamline": "instrument",
    "detector": "instrument",
    "collection temperature": "instrument",
}

# What a deposition requires, and at what severity. Each entry maps a label
# to the tags that can carry the item, its severity, and the reason.
#
# Source: wwPDB Policies and Processing Procedures, Section A, March 2025,
# version 5.5, section 1 "PDB Entry Requirements". The policy states the
# requirements as information categories rather than as mmCIF items:
# coordinates, composition of the structure (sample sequences, source
# organisms, molecule names, chemistry), information about the experiment,
# details of the structure determination, author contact information, and
# structure factors for X-ray. It does not itemise tags, so the mapping from
# a requirement to the tags that can carry it is made here and stated.
#
# Severity rule: REQUIRED means a deposition cannot complete without it. A
# released entry that lacks an item is therefore proof that the item does
# not block, because that entry completed. Severities below are set against
# that evidence, measured over 200 released X-ray entries by
# bench/measure_false_positives.py. An item absent from any released entry
# is reported at WARNING, however strongly it is expected in practice.
#
# Every per-item count below is exact, against a denominator of 200. It is
# obtained by running this check over all 200 cohort entries and counting
# every finding. The benchmark artefact records only the first finding per
# check per entry, so counts taken from it alone are lower bounds and
# understate by up to a factor of four: 68 actionable findings sit across 29
# of 200 released entries, and an entry lacking several items is attributed
# in that artefact to one of them. bench/recount_cohort_rates.py regenerates
# the counts into bench/cohort_rates.json and refuses a figure it does not
# emit.
#
# `tags` is the set of items that can satisfy the requirement. A requirement
# satisfied by any of them is met, because the same requirement is carried by
# different categories according to how the sample was obtained: a test of
# one category would report a missing source organism on an entry that
# declares it in another.
REQUIRED_ITEMS = {
    "experimental method": {
        "tags": ("_exptl.method",),
        "severity": REQUIRED,
        "why": "the validation program refuses a model that does not "
               "state it, with \"Model must have _exptl.method defined\", "
               "so without it no validation report can be produced",
    },
    "source organism": {
        "tags": ("_entity_src_gen.pdbx_gene_src_scientific_name",
                 "_entity_src_nat.pdbx_organism_scientific",
                 "_pdbx_entity_src_syn.organism_scientific"),
        "severity": REQUIRED,
        "why": "the policy requires the source organism as part of the "
               "composition of the structure. A recombinant sample declares "
               "it under _entity_src_gen, one purified from its natural "
               "source under _entity_src_nat, and a synthetic one under "
               "_pdbx_entity_src_syn",
    },
    "expression host": {
        "tags": ("_entity_src_gen.pdbx_host_org_scientific_name",),
        "severity": WARNING,
        "only_if_recombinant": True,
        "why": "expected for a recombinant sample. 7 of 200 released "
               "entries lack it, so its absence does not block a "
               "deposition",
    },
    "crystallisation conditions": {
        "tags": ("_exptl_crystal_grow.pdbx_details",),
        "severity": WARNING,
        "why": "expected, and the only way to settle the identity of ions "
               "that density cannot distinguish. 16 of 200 released "
               "entries lack it, so its absence does not block a deposition",
    },
    "wavelength": {
        "tags": ("_diffrn_radiation_wavelength.wavelength",),
        "severity": WARNING,
        "why": "take it from the image headers rather than from notes. 13 "
               "of 200 released entries lack it, so its absence does not "
               "block a deposition",
    },
    "beamline": {
        "tags": ("_diffrn_source.pdbx_synchrotron_beamline",),
        "severity": WARNING,
        "only_if_beam_source": ("SYNCHROTRON", "FREE ELECTRON LASER"),
        "why": "expected for synchrotron data. A home source has no "
               "synchrotron beamline, and asking for one is not a missing "
               "annotation, so the requirement is applied only where "
               "_diffrn_source.source names one. An entry whose source "
               "names something other than a synchrotron carries this "
               "item as not applicable, and an entry stating no source at "
               "all carries it as not evaluated, those being different "
               "claims. HOW MANY ENTRIES FALL IN EACH IS NOT STATED HERE, "
               "because no committed artefact partitions the cohort by "
               "beam source and the entries themselves are not part of "
               "this repository, so a count would be one nothing here can "
               "regenerate. The rule is what this justifies, and the rule "
               "does not depend on the count",
    },
    "detector": {
        "tags": ("_diffrn_detector.detector",),
        "severity": WARNING,
        "why": "expected; read it from the image headers",
    },
    "collection temperature": {
        "tags": ("_diffrn.ambient_temp",),
        "severity": WARNING,
        "why": "expected; commonly absent from headers and known only to the "
               "person who was at the beamline",
    },
}


def experimental_method(ctx: Context) -> str:
    """The method as the file declares it, upper-cased."""
    if ctx.cif is None:
        return ""
    v = ctx.cif.column("_exptl", "method")
    return (v[0] if v else "").upper()


def is_xray(ctx: Context) -> bool:
    """Is this entry X-ray crystallography, which is the scope of this tool.

    The test is on "X-RAY" alone. Accepting any method whose name contains
    "DIFFRACTION" would take in NEUTRON DIFFRACTION, FIBER DIFFRACTION and
    POWDER DIFFRACTION. X-ray-only annotation would then be demanded of an
    entry that cannot carry it, and `metadata.method_scope`, which reports
    that such an entry is outside what this package covers, would not fire.

    An unstated method is treated as X-ray, which is the archive's
    overwhelming majority and the only kind this tool claims to cover.
    """
    m = experimental_method(ctx)
    return (not m) or "X-RAY" in m


@check("metadata.method_scope", requires=("cif",))
def method_scope(ctx: Context) -> list[Finding]:
    """Report when the file is not X-ray, and check nothing X-ray-specific.

    An electron-microscopy entry has no crystallisation conditions because there
    is no crystal, and no X-ray wavelength or synchrotron beamline, so none of
    those is reported as missing.
    """
    m = experimental_method(ctx)
    if not m or is_xray(ctx):
        return []
    return [Finding(
        "metadata.method_scope", INFO,
        f"experimental method is {m}; X-ray-specific checks were skipped",
        evidence="This tool covers X-ray crystallography. Structure and data "
                 "checks still apply; crystallisation, wavelength and beamline "
                 "annotations do not.",
        fix="For this method, use the deposition requirements appropriate to it. "
            "Nothing here validates microscopy metadata.",
        where=ctx.model_path)]


@check("metadata.required_fields", requires=("cif",))
def required_fields(ctx: Context) -> list[Finding]:
    if ctx.cif is None:
        return []
    if not is_xray(ctx):
        return []                      # see metadata.method_scope
    out = []
    # Two kinds of skip, which are different claims. `not_applicable` is a
    # fact about the experiment: the file states something that excludes
    # the requirement. `not_evaluated` is a fact about this file: the item
    # deciding whether the requirement applies is itself unstated, so the
    # requirement is neither demanded nor dismissed. Each entry is (label,
    # the item that would decide it, why).
    not_applicable: list = []
    not_evaluated: list = []
    src_methods = {v for v in ctx.cif.column("_entity", "src_method")
                   if v and v not in ("?", ".")}
    for label, spec in REQUIRED_ITEMS.items():
        # A protein purified from its natural source was never expressed in a
        # host, so asking for one is not a missing annotation. With
        # `_entity.src_method` unstated neither that nor the opposite is
        # known, and the requirement is recorded as unevaluated.
        if spec.get("only_if_recombinant"):
            if not src_methods:
                not_evaluated.append(
                    (label, "_entity.src_method",
                     "unstated, so whether the sample was expressed in a "
                     "host is not known from this file"))
                continue
            if "man" not in src_methods:
                not_applicable.append(
                    (label, "_entity.src_method",
                     f"states {', '.join(sorted(src_methods))}, so the "
                     f"sample was not expressed in a host"))
                continue
        # An attribute of a synchrotron is not a missing annotation on a
        # home source. Where the source is not stated the requirement
        # cannot be evaluated, so it is recorded as not evaluated. The two
        # states are reported apart because only one of them is a statement
        # about the experiment.
        want = spec.get("only_if_beam_source")
        if want:
            beam = " ".join(v.upper() for v
                            in ctx.cif.column("_diffrn_source", "source")
                            if v and v not in ("?", "."))
            if not beam:
                not_evaluated.append(
                    (label, "_diffrn_source.source",
                     "unstated, so whether the data came from a synchrotron "
                     "is not known from this file"))
                continue
            if not any(w in beam for w in want):
                not_applicable.append(
                    (label, "_diffrn_source.source",
                     f"names {beam!r}, which is not one of "
                     f"{', '.join(want)}"))
                continue
        found = ""
        for tag in spec["tags"]:
            cat, key = tag.rsplit(".", 1)
            vals = [v for v in ctx.cif.column(cat, key)
                    if v and v not in ("?", ".")]
            if vals:
                found = tag
                break
        if not found:
            why = spec["why"]
            evidence = ("none of " + ", ".join(spec["tags"])
                        + " carries a value" if len(spec["tags"]) > 1
                        else f"{spec['tags'][0]} absent or empty")
            fix = f"Add it. {why[0].upper()}{why[1:]}."
            # The accompanying text is searched for a candidate. The
            # requirement is still unmet, so the severity does not move:
            # the finding carries the candidate and the line it came from.
            if label == "source organism":
                cands = organism_candidates(ctx.notes_text)
                if len(cands) == 1:
                    name, header = cands[0]
                    evidence += (f". The accompanying text names an organism "
                                 f"in a sequence header: {name!r}, from "
                                 f"{header!r}")
                    fix += (f" The accompanying text supplies a candidate, "
                            f"{name!r}. Confirm it describes the construct "
                            f"that was crystallised and write it into the "
                            f"coordinate file. A header is what somebody "
                            f"typed when the file was made and is not an "
                            f"identification, so it does not satisfy this "
                            f"on its own.")
                elif len(cands) > 1:
                    names = ", ".join(repr(n) for n, _ in cands)
                    evidence += (f". The accompanying text names "
                                 f"{len(cands)} different organisms in "
                                 f"sequence headers: {names}")
                    fix += (f" The accompanying text names {len(cands)} "
                            f"organisms, {names}, so it does not settle "
                            f"this: establish which describes the construct "
                            f"that was crystallised.")
                elif ctx.notes_text:
                    evidence += (". The accompanying text was searched and "
                                 "names no organism in a sequence header")
            # A model converted by this package carries no deposition
            # metadata: a PDB file holds almost none of it, so the
            # conversion has nothing to copy, and the absence is a limit
            # of the conversion rather than a defect in the file
            # supplied. These are items the depositor enters at
            # deposition, so they are reported at UNCHECKED as inputs to
            # supply.
            _sev = spec["severity"]
            if getattr(ctx, "model_was_converted", False):
                _sev = UNCHECKED
                evidence = (
                    (evidence + ". " if evidence else "")
                    + "The model read here was converted from the "
                    "supplied PDB, which carries no deposition "
                    "metadata for the conversion to copy, so nothing "
                    "was checked. This is an input to supply, not a "
                    "defect in the file supplied.")
            out.append(Finding(
                "metadata.required_fields", _sev,
                f"{label} is not recorded",
                evidence=evidence, fix=fix, where=ctx.model_path))
    # The four counts partition the requirement table. They are computed
    # after the loop because an item is classified as it is reached, so a
    # total is final only once every item has been seen.
    n_applicable = (len(REQUIRED_ITEMS) - len(not_applicable)
                    - len(not_evaluated))
    n_missing = len(out)
    n_present = n_applicable - n_missing
    unevaluated_labels = ", ".join(lbl for lbl, _, _ in not_evaluated)

    # The coverage is appended to every finding. The INFO line below is
    # suppressed by the text report unless --verbose is given, so the
    # WARNING and REQUIRED rows carry the denominator themselves.
    coverage = (f"Coverage: {n_applicable} of {len(REQUIRED_ITEMS)} "
                f"required items evaluated")
    if not_evaluated:
        coverage += (f", {len(not_evaluated)} not evaluated "
                     f"({unevaluated_labels})")
    for f in out:
        f.evidence = (f.evidence.rstrip(". ") + ". " + coverage + ".").lstrip()

    # The coverage line is emitted whatever the outcome, so the list of
    # what was not evaluated also appears in a report that has items
    # missing.
    if n_missing:
        msg = f"{n_missing} of {n_applicable} applicable annotations missing"
    else:
        msg = f"all {n_applicable} applicable annotations present"
    if not_applicable:
        msg += (f"; {len(not_applicable)} not applicable to this experiment "
                f"({', '.join(lbl for lbl, _, _ in not_applicable)})")
    if not_evaluated:
        msg += (f"; {len(not_evaluated)} not evaluated "
                f"({unevaluated_labels})")
    evidence = (f"{len(REQUIRED_ITEMS)} required items: {n_present} present, "
                f"{n_missing} missing, {len(not_applicable)} not applicable "
                f"to this experiment, {len(not_evaluated)} not evaluated.")
    for lbl, tag, why in not_applicable:
        evidence += f" NOT APPLICABLE, {lbl}: {tag} {why}."
    for lbl, tag, why in not_evaluated:
        evidence += f" NOT EVALUATED, {lbl}: {tag} {why}."
    fix = ""
    if not_evaluated:
        evidence += (" An item not evaluated was neither found nor reported "
                     "missing: nothing here establishes whether it is "
                     "present, and its absence from the findings above is "
                     "not a pass.")
        tags = sorted({tag for _, tag, _ in not_evaluated})
        fix = (f"State {', '.join(tags)} and run this again, so the "
               f"{len(not_evaluated)} requirement(s) that depend on them "
               f"are evaluated rather than skipped.")
    out.append(Finding("metadata.required_fields", INFO, msg,
                       evidence=evidence, fix=fix, where=ctx.model_path))
    return out


@check("metadata.ion_provenance", requires=("cif",))
def ion_provenance(ctx: Context) -> list[Finding]:
    """Every non-water heteroatom needs a source in the experiment.

    Density cannot distinguish species that differ by one or two electrons:
    phosphate and sulfate are one electron apart and refine identically. The
    identity must come from what was actually in the drop. A modelled ion with
    no source in the crystallisation or purification is a deposition error that
    no geometry check will catch.
    """
    if ctx.cif is None or ctx.st is None:
        return []
    het = {}
    for ch in ctx.st[0]:
        for r in ch:
            if r.het_flag == "H" and r.name != "HOH":
                het[r.name] = het.get(r.name, 0) + 1
    if not het:
        return []
    cond = " ".join(v for v in ctx.cif.column("_exptl_crystal_grow", "pdbx_details")
                    if v and v not in ("?", ".")).upper()
    notes = (ctx.notes_text or "").upper()
    haystack = (cond + " " + notes).strip()

    # With no crystallisation record and no notes there is nothing to
    # search, so "no source in the recorded conditions" would describe an
    # absent input rather than the model.
    if not haystack:
        # Reported at UNCHECKED with `measured` False: the check ran and
        # could not measure, which is the state that field records. At
        # UNCHECKED the finding appears in the default report, is named
        # in `checks_that_could_not_run_named`, and is not counted as
        # passed.
        from .registry import UNCHECKED
        return [Finding(
            "metadata.ion_provenance", UNCHECKED,
            f"did not run: provenance UNCHECKED for {len(het)} modelled "
            f"component(s): nothing was recorded to search",
            measured=False,
            evidence="_exptl_crystal_grow.pdbx_details is absent or empty and "
                     "no notes were supplied. This is not a statement that the "
                     "components lack a source.",
            fix="Supply the crystallisation conditions, or pass the methods "
                "draft and purification notes with notes=, and run this again.",
            where=ctx.model_path)]

    from ..components import describe
    haystack = haystack.lower()

    # The reason provenance matters is that density cannot tell apart species
    # separated by one or two electrons: sulfate and phosphate refine
    # identically, as do sodium, magnesium and a water. That argument is about
    # isoelectronic ambiguity, and it holds for monatomic ions and small
    # oxyanions. It does not hold for a 43-atom haem or a 44-atom NAD, whose
    # identity the map settles on its own. The boundary is 5 heavy atoms
    # because sulfate and phosphate, the motivating pair, have 5. Above it the
    # question is whether the component is declared, not whether it is the
    # right species, and that is reported without a warning.
    AMBIGUOUS_MAX_HEAVY = 5
    heavy = {}
    for ch in ctx.st[0]:
        for r in ch:
            if r.het_flag == "H" and r.name != "HOH":
                heavy.setdefault(r.name,
                                 len({a.name for a in r
                                      if a.element.name != "H"}))

    out = []
    for name, n in sorted(het.items(), key=lambda kv: -kv[1]):
        terms = describe(name)
        if terms == []:                      # ubiquitous, no source needed
            continue
        if terms is None:
            # Not knowing what a code means is not evidence that its source
            # is absent, so it is reported at INFO for a check by hand: the
            # conditions may name the component in words.
            out.append(Finding(
                "metadata.ion_provenance", INFO,
                f"{n}x {name}: cannot verify provenance automatically "
                f"(component not in the local name table)",
                fix=f"Check by hand that the experiment accounts for {name}.",
                where=ctx.model_path))
        elif any(t in haystack for t in terms):
            out.append(Finding("metadata.ion_provenance", INFO,
                               f"{n}x {name}: source found in the recorded conditions",
                               where=ctx.model_path))
        elif heavy.get(name, 99) > AMBIGUOUS_MAX_HEAVY:
            out.append(Finding(
                "metadata.ion_provenance", INFO,
                f"{n}x {name}: no source found in the recorded conditions, "
                f"reported without a warning because a component of "
                f"{heavy.get(name)} heavy atoms is identified by its own "
                f"density rather than by what was in the drop",
                fix=f"Worth confirming the experiment accounts for {name}, "
                    f"but its identity is not in question from the map.",
                where=ctx.model_path))
        else:
            out.append(Finding(
                "metadata.ion_provenance", WARNING,
                f"{n}x {name} modelled, but no source for it in the recorded "
                f"crystallisation or purification",
                evidence=f"searched conditions and notes for: {', '.join(terms[:4])}",
                fix="State where this species came from, or reconsider the "
                    "assignment. Species differing by one or two electrons "
                    "(e.g. sulfate vs phosphate) refine identically and cannot "
                    "be told apart by density; chemistry decides, not the map.",
                where=ctx.model_path))
    return out
