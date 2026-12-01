# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Check registry and result types.

A finding carries a severity that means something specific:

  BLOCKER  OneDep will reject the file, or the deposition is scientifically
           wrong. Must be fixed.
  REQUIRED A mandatory annotation is missing. Deposition cannot complete, but
           the file itself is valid.
  WARNING  Likely a problem, or an internal inconsistency worth explaining.
  INFO     Worth a human glance; not necessarily wrong.

Two further names are not severities of the file. UNCHECKED says a check
could not run, so nothing was established. UPSTREAM says the finding concerns
the model or the data, so the remedy lies upstream of deposition.

Every finding states the evidence it is based on and, where possible, the file
and line. A finding a depositor cannot act on is noise.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Callable

BLOCKER, REQUIRED, WARNING, INFO = "BLOCKER", "REQUIRED", "WARNING", "INFO"
# UNCHECKED is not a severity of the file. It is a statement about
# coverage: this check could not run, so nothing was established either
# way. It is never a pass.
UNCHECKED = "UNCHECKED"
# UPSTREAM is not a severity of the file either. It says the finding
# concerns the model or the data rather than the file, so the remedy, if
# there is one, lies upstream of deposition: a refinement decision, a
# resolution decision, solvent building, reprocessing. The file may be
# entirely valid and depositable while one stands.
#
# It does not assert that the model is unfinished. A measured property of
# the data is not a verdict on the model: mean I/sigma below 2 in the outer
# shells is ordinary where the cutoff was decided on CC-half, which a merged
# reflection file does not carry. An UPSTREAM finding is a point to review
# in the right place, and what it establishes is whatever its own evidence
# establishes.
#
# It is a separate name rather than a rung on the ladder. BLOCKER, REQUIRED,
# WARNING and INFO are a ladder of consequence and answer "how bad". This
# answers "what kind". On the ladder it would sit either above a rejection,
# which is false, or beside a missing crystallisation note, where a
# depositor reading WARNING tidies the file and the remedy is not in the
# file.
#
# The test for whether a finding belongs here: would the depositor fix it
# by editing the file, or by going back to the data? Only the second.
#
# It does not enter the file verdict.
UPSTREAM = "UPSTREAM"
#: The names reported about the file, in the order a report prints them.
#: UNCHECKED is among them as the statement of coverage described above.
FILE_SEVERITIES = (BLOCKER, REQUIRED, WARNING, UNCHECKED, INFO)
#: Severities that describe the model rather than the file.
MODEL_SEVERITIES = (UPSTREAM,)
_ORDER = {BLOCKER: 0, REQUIRED: 1, UPSTREAM: 2, WARNING: 3,
          UNCHECKED: 4, INFO: 5}


@dataclass
class Finding:
    check: str
    severity: str
    summary: str
    evidence: str = ""
    fix: str = ""
    where: str = ""
    # How the finding was decided. Empty for the deterministic majority: a
    # category is split or it is not, a required item is present or it is
    # not, two files state the same number or they do not. A statistical
    # finding is a different kind of claim, which can be wrong at a rate,
    # and a reader sorting a report by what to do first needs to see which
    # is which. Set to a short phrase naming the comparison where one was
    # made.
    basis: str = ""
    # Whether this check measured anything. `None` for the majority, where
    # emitting a finding and measuring are the same act. Set False by a
    # check that ran, could not measure, and said so.
    #
    # The model verdict distinguishes "nothing was found" from "nothing
    # looked", and a finding such as `the trend was NOT measured` is the
    # second. The field records that explicitly, so the verdict does not
    # depend on the wording of a summary.
    measured: bool | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Context:
    """Everything the checks share. Populated once, never mutated by a check."""
    model_path: str = ""
    sf_path: str = ""
    maps_path: str = ""        # map coefficients, for density checks
    notes_paths: list = field(default_factory=list)
    st: object = None          # gemmi.Structure
    mtz: object = None         # gemmi.Mtz
    cif: object = None         # depverdict.cif.Cif, for mmCIF inputs
    ccd: object = None         # path to the Chemical Component Dictionary,
                               # or None where this machine has none
    raw_model: str = ""        # the mmCIF/PDB text, for line-level checks
    notes_text: str = ""       # concatenated notes/methods drafts
    # Notes the caller supplied that could not be read. Declared rather than
    # attached ad hoc, so a check can see it and the report can say so: a note
    # listed as used but never read is a false claim about which files the
    # cross-file checks actually had.
    notes_unreadable: list = field(default_factory=list)
    # Why an mmCIF model could not be parsed, when one was given. Declared
    # for the same reason as the line above: a run that reports every
    # category absent owes the reader the difference between a file that
    # carries none and a file that could not be read.
    cif_error: str = ""
    # The same for the reflection file, and for the same reason. A file
    # that was supplied and could not be read is not the same state as no
    # file at all. The reader of a check's UNCHECKED line needs to know
    # which of the two it is: one is fixed by supplying data, the other by
    # looking at the data already supplied.
    sf_unreadable: list = field(default_factory=list)
    # Which route read the reflection file: "mtz", "sf-mmcif", or "".
    sf_format: str = ""
    # A reference sequence the deposition should agree with, as FASTA
    # text. The deposition's own SEQRES and its modelled residues are
    # derived from each other and routinely agree, so a check comparing
    # them reports nothing when both are wrong together. Only an external
    # sequence can show that, so it has to be supplied.
    reference_sequence: str = ""
    #: Where it came from, for the finding to name. A path, an
    #: accession, or a description.
    reference_sequence_source: str = ""
    #: Paths the caller gave as reference sequences that could not be
    #: read. Declared rather than dropped, for the same reason as
    #: `notes_unreadable`: a reference listed as used but never read is
    #: a false claim about what this run compared against.
    reference_sequence_unreadable: list = field(default_factory=list)
    # Caller-supplied standards, where a check applies one that is a house
    # preference rather than a measurement or an archive requirement.
    # A check reads its own default from a module constant and consults
    # this to let a caller override it; the finding then states the figure
    # it applied, so a reader can tell which standard produced a verdict.
    # Empty means every check uses its default.
    standards: dict = field(default_factory=dict)
    # Notes about the inputs themselves, raised while reading rather than
    # by a check. A file that had to be normalised before it could be
    # parsed is not the file the depositor holds, and the report says so.
    input_notes: list = field(default_factory=list)
    # Whether the model was converted by this package. A category absent
    # from an mmCIF generated here is a limit of the conversion, not a
    # defect in the depositor's file, so a check that depends on such a
    # category asks for the input instead of blocking.
    model_was_converted: bool = False
    # The restraint dictionaries the refinement used, as paths. Read
    # by `ligand.bond_order_consistency`, which compares the bond
    # orders they declare with the formula the file states. Declared
    # here so that every route building a context can supply them,
    # and so that an empty list reads as "none supplied" rather than
    # as an attribute nothing sets.
    restraint_dictionaries: list = field(default_factory=list)


# (name, function, requirements). A requirement names an input the check
# cannot work without. Declaring it is what lets the runner tell "checked and
# found nothing" apart from "never ran", which are the same empty list.
_REGISTRY: list[tuple[str, Callable, tuple]] = []

# What each requirement needs, the message when it is absent, and the
# action that resolves it. The action is per requirement, so that a check
# which needs reflection data is not answered with advice to convert the
# model.
_REQUIREMENTS = {
    "cif": ("ctx.cif",
            "needs PDBx/mmCIF input and none was read from this model, so "
            "the categories this check reads were not available. A PDB-"
            "format model carries none of them; an mmCIF that could not be "
            "parsed reports the reason with this run",
            "Convert the model to PDBx/mmCIF and run again. Most "
            "refinement programs will write it directly."),
    # The Chemical Component Dictionary is a requirement of a different
    # kind. The others are inputs a depositor supplies with a flag; this
    # one is an installation. Declaring it means that a check which did
    # not run for want of the dictionary is explained in the report by a
    # named requirement.
    "ccd": ("ctx.ccd",
            "needs the wwPDB Chemical Component Dictionary and none was "
            "found on this machine, so no atom was compared against the "
            "definition of its component",
            "CCP4 ships it as $CCP4/share/libcifpp/components.cif. Source "
            "CCP4, set $DEPVERDICT_CCD to a components.cif, or run the fetch "
            "command `depverdict --doctor` prints. Nothing is downloaded by "
            "this package."),
    "mtz": ("ctx.mtz",
            "needs the reflection file; none was supplied to this run, so "
            "nothing was compared against the experimental data",
            "Supply the reflection file with --sf. Either MTZ or the "
            "archive's structure-factor mmCIF is read."),
    # A reference sequence is an input like any other. Declaring it makes
    # the registry report its absence at UNCHECKED under the name of the
    # check that needs it, so that the line reaches
    # `checks_that_could_not_run_named`.
    "reference_sequence": (
        "ctx.reference_sequence",
        "needs the construct's sequence as an external reference; none "
        "was supplied to this run, so the deposited sequence was "
        "compared against nothing. The file's own SEQRES and its "
        "modelled residues come from the same model-building and agree "
        "even when both are wrong",
        "Supply the construct's sequence as FASTA with "
        "--reference-sequence, or the database accession the deposition "
        "claims."),
    # Map coefficients are an input like any other. A density verdict
    # needs a map of this model, and the reflection file alone is not
    # one: `--sf` may carry only Fobs. Declaring it means a run without
    # one reports that the density checks did not run, rather than
    # reporting nothing and reading as a model with no density problem.
    "maps": ("ctx.maps_path",
             "needs map coefficients; none were supplied to this run, so "
             "no atom was compared against the experimental density",
             "Supply them with --maps, as an MTZ carrying FWT/PHWT and "
             "DELFWT/PHDELWT, which REFMAC and servalcat write beside "
             "the refined coordinates."),
    # The accompanying text is an input like any other. The cross-file
    # checks compare the coordinate file against the written account of
    # the experiment, so with no text supplied they have nothing to
    # compare and are reported as not run.
    "notes": ("ctx.notes_text",
              "needs the text that will accompany the deposition; none was "
              "supplied to this run, so nothing in the coordinate file was "
              "compared against the written account of the experiment",
              "Supply the methods draft, deposition remarks or crystallisation "
              "notes with --notes. The comparison is only as complete as the "
              "text it is given."),
}


def check(name: str, requires: tuple = ()):
    for r in requires:
        assert r in _REQUIREMENTS, f"unknown requirement {r!r} on {name}"

    def deco(fn):
        _REGISTRY.append((name, fn, tuple(requires)))
        return fn
    return deco


def unmet(ctx: "Context", requires: tuple) -> list:
    """Which declared requirements this context does not satisfy."""
    out = []
    for r in requires:
        attr = _REQUIREMENTS[r][0].split(".", 1)[1]
        v = getattr(ctx, attr, None)
        # An empty string is as absent as None: the text inputs arrive as
        # "" when nothing was supplied. The emptiness rule is applied to
        # strings alone, because a parsed file object's truthiness is not
        # a statement about whether it was supplied.
        if v is None or (isinstance(v, str) and not v.strip()):
            out.append(r)
    return out


def run_all(ctx: Context) -> list[Finding]:
    out: list[Finding] = []
    for name, fn, requires in _REGISTRY:
        # A check that could not run is reported as not run. Returning an
        # empty list here would be indistinguishable from "checked and found
        # nothing", and the verdict would then be computed as though the
        # file had been checked.
        missing = unmet(ctx, requires)
        if missing:
            req = missing[0]
            why, fix = _REQUIREMENTS[req][1], _REQUIREMENTS[req][2]
            evidence = ("No conclusion about this aspect of the file should "
                        "be drawn from its absence from this report.")
            # A reflection file or a reference that was supplied and could
            # not be read is a different fact from one that was not
            # supplied, and only the second is fixed by supplying it. The
            # message, the evidence and the fix say which.
            if req == "reference_sequence" and getattr(
                    ctx, "reference_sequence_unreadable", None):
                u = ctx.reference_sequence_unreadable
                why = ("needs the construct's sequence as an external "
                       "reference; one WAS supplied and could not be "
                       "read, so the deposited sequence was compared "
                       "against nothing")
                evidence = (f"{len(u)} supplied reference(s) could not "
                            f"be read: {u}. " + evidence)
                fix = ("Check the reference. It is read as FASTA; that "
                       "route did not accept this one.")
            if req == "mtz" and getattr(ctx, "sf_unreadable", None):
                u = ctx.sf_unreadable[0]
                why = (f"needs the reflection file; one WAS supplied and "
                       f"could not be read, so nothing was compared against "
                       f"the experimental data")
                evidence = (f"{u.get('path', '')}: "
                            f"{'; '.join(u.get('errors', []))}. " + evidence)
                fix = ("Check the reflection file. It is read as MTZ, and "
                       "failing that as structure-factor mmCIF; neither "
                       "route accepted this one.")
            out.append(Finding(
                name, UNCHECKED,
                f"did not run: {why}",
                # A check that did not run measured nothing. `report.py`
                # computes which checks looked as those whose `measured`
                # is not False, so the field is set to False explicitly
                # rather than left at its default of None.
                measured=False,
                evidence=evidence,
                fix=fix,
                where=ctx.model_path))
            continue
        try:
            got = fn(ctx) or []
        except Exception as e:
            # UNCHECKED rather than WARNING. A check that raised did not
            # run, so nothing was established about what it covers, which
            # is the same state as an input being absent. At UNCHECKED the
            # coverage line counts it.
            out.append(Finding(name, UNCHECKED,
                               f"did not run: check '{name}' raised",
                               # Same reason as the unmet-requirement
                               # branch: a check that raised measured
                               # nothing.
                               measured=False,
                               evidence=f"{type(e).__name__}: {e}. This is a "
                                        f"bug in the checker rather than "
                                        f"necessarily a problem with your "
                                        f"files, and no conclusion about "
                                        f"what it covers follows from its "
                                        f"absence from this report.",
                               fix="Report it. Re-run without this check's "
                                   "inputs to see the rest of the battery.",
                               where=ctx.model_path))
            continue
        out.extend(got)
    out.sort(key=lambda f: (_ORDER.get(f.severity, 9), f.check))
    return out
