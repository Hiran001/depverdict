# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Agreement between the coordinate file and the documents written alongside it.

A deposition is assembled from several files that are edited at different times
by different people: the model, a Methods draft, deposition remarks, processing
logs. When a fact is corrected in one of them and not the others, the stale
version is often the one in the coordinate file, the file least often
re-read.

A coordinate file can, for example, attribute a set of modelled ions to one
stage of the experiment while the Methods and the deposition remarks, corrected
later, attribute them to another. The coordinate file is the one that goes to
the archive, and the provenance is what justifies the ligands.

`numbers_across_files` compares the wavelength, the resolution, R-work and
R-free. `ligand_provenance` compares the stage of the experiment a modelled
component is attributed to.
"""
from __future__ import annotations
import re
from .registry import (check, Finding, Context, WARNING, INFO,
                       UNCHECKED)

# Numbers that appear in both the model header and the prose, with the tolerance
# within which two statements of the same quantity should be considered equal.
NUMERIC = {
    "wavelength": (r"(?:wavelength|lambda|λ)\s*(?:=|of|:)?\s*([01]\.\d{3,5})\s*(?:A|Å)?",
                   0.0005, "_diffrn_radiation_wavelength", "wavelength"),
    # The unit is a token and must end a word. `(?:A|Å)` under re.I would
    # match the "a" that opens the next word, so that in "refined at 2.83 A
    # resolution to an R-work of 0.40 and ..." the 0.40 would be read as a
    # resolution in Angstrom.
    #
    # Both word orders are accepted. "at 2.83 A resolution" places the
    # value before the word, and it is the commonest way the quantity is
    # written.
    "resolution": (r"(?:(?:resolution|resolved to|diffracted to)\D{0,18}?"
                   r"(\d\.\d{1,2})\s*(?:Å|A\b|Angstroms?\b)"
                   r"|(\d\.\d{1,2})\s*(?:Å|A\b|Angstroms?\b)\s*resolution)",
                   0.02, "_refine", "ls_d_res_high"),
    # An R factor written to two decimals is accepted, so that "an R-work
    # of 0.40" is read as a statement and compared. Two decimals change
    # the precision of the statement, not whether it was made, and
    # `_half_width` below carries that precision into the comparison.
    "R-work":     (r"R[\s_-]*work\D{0,24}?(0?\.\d{2,4}|\d{1,2}(?:\.\d{1,2})?\s*%)",
                   0.0015, "_refine", "ls_R_factor_R_work"),
    "R-free":     (r"R[\s_-]*free\D{0,24}?(0?\.\d{2,4}|\d{1,2}(?:\.\d{1,2})?\s*%)",
                   0.0015, "_refine", "ls_R_factor_R_free"),
}

# The pair is written together far more often than separately, and the
# paired form defeats a pattern that reads forward from one label. In
# "R-work / R-free ........ 0.2352 / 0.2749" such a pattern matches on
# `R-free`, skips the dots and captures 0.2352, the R-work value.
#
# The paired form is therefore matched first, within each sentence, and
# its span removed before the single-label patterns run. Either order is
# accepted, since "R-free / R-work = 0.2749 / 0.2352" is written as often
# as the other way round. The labels are captured, so that each value is
# read from the position its own label gives it.
_PAIR = re.compile(
    r"R[\s_-]*(work|free)\s*(?:/|,|and|vs\.?|versus)\s*R[\s_-]*(work|free)"
    r"\D{0,15}?(0?\.\d{2,4}|\d{1,2}(?:\.\d{1,2})?\s*%)"
    r"\s*(?:/|,|and)\s*(0?\.\d{2,4}|\d{1,2}(?:\.\d{1,2})?\s*%)",
    re.I)


# A number introduced by "by" after a label is a difference, not a value.
# In "cutting at 2.83 A ... lowers R-free by 0.005" the 0.005 is not an
# R-free, and such a number is not compared with the header.
_CHANGE_WORD = re.compile(r"\b(by|difference|delta|gap|margin)\b", re.I)


def _is_a_change(between: str) -> bool:
    return bool(_CHANGE_WORD.search(between))


# A percentage is the same quantity. "R-free = 31.00%" and "R-free = 0.3100"
# are one statement written two ways, so both forms are captured and the
# percentage is divided by 100.
_PERCENT = r"\d{1,2}(?:\.\d{1,2})?\s*%"


def _as_fraction(raw: str) -> float | None:
    """A captured R factor as a fraction, whichever form it was written in."""
    t = raw.strip()
    try:
        if t.endswith("%"):
            return round(float(t[:-1].strip()) / 100.0, 5)
        return round(float(t), 5)
    except ValueError:
        return None


# A value can be historical. "R-free improved from 0.3100 to 0.2700" states
# the final value and one earlier value, and only the final one is a
# statement about the deposited model. Where a sentence carries one of the
# markers in `_HISTORICAL`, the last value in it is taken as the statement
# about the model and the earlier ones as its history. Where the sentence
# carries a marker and a single value, which cannot be taken as final,
# nothing is compared and the sentence is recorded as uncompared.
_VALUE = r"(?:0?\.\d{2,4}|\d{1,2}(?:\.\d{1,2})?\s*%)"

# "X to Y", anchored on the label, is the one form of history that names
# the final value unambiguously: it is Y. It is matched first and removed
# from the sentence, so that the pattern reading a value near its label
# cannot capture X as a statement about the model.
#
# The word "from" is optional, because a refinement summary writes the form
# as a table row. REFMAC's summary gives it as
# "Rfree           0.4021 to 0.4066", which carries no "from" and no marker
# that `_HISTORICAL` matches.
_LABEL_FROM_TO = re.compile(
    r"R[\s_-]*(work|free)\b[^.;\d]{0,30}?(?:\bfrom\s+)?(" + _VALUE +
    r")\s+to\s+(" + _VALUE + r")", re.I)


_HISTORICAL = re.compile(
    r"\b(from\s+[\d.]+\s*%?\s+to\b|initial(?:ly)?|before|earlier|"
    r"previous(?:ly)?|started|starting|first round|preliminary|"
    r"improved|dropped|fell|rose|reduced)\b", re.I)


# The range in which a number can be an R factor at all. This is a parsing
# guard and not a judgement about a refinement: it decides whether the text
# being read is an R factor, not whether an R factor is acceptable. An
# r.m.s.d. of 0.005, a sigma level or a probability captured next to the
# label falls outside it, and a stated R factor does not.
_PLAUSIBLE = {"R-work": (0.05, 0.65), "R-free": (0.05, 0.65)}


def _plausible(label: str, v: float) -> bool:
    lo, hi = _PLAUSIBLE[label]
    return lo <= v <= hi


# The labels the from-to form applies to, stated rather than derived from
# the label text, since "wavelength" and "resolution" carry no hyphen to
# split on. The form is anchored on `R(work|free)` and applies to exactly
# these two quantities.
_FROM_TO_LABEL = {"R-work": "work", "R-free": "free"}


def _half_width(raw: str) -> float:
    """The interval a written value denotes, as a half-width.

    "0.25" is not 0.2500. It denotes [0.245, 0.255), and a header of 0.2473
    lies inside it. The comparison therefore runs at whichever is wider,
    the quantity's tolerance or the precision the text was written to, so
    that the number of digits written does not produce a disagreement.
    """
    txt = raw.strip()
    pct = txt.endswith("%")
    digits = txt.rstrip("%").strip()
    dp = len(digits.split(".", 1)[1]) if "." in digits else 0
    hw = 0.5 * (10.0 ** -dp)
    return hw / 100.0 if pct else hw


@check("consistency.numbers_across_files", requires=("cif", "notes"))
def numbers_across_files(ctx: Context) -> list[Finding]:
    """A quantity stated in the notes must match the model header."""
    if ctx.cif is None or not ctx.notes_text:
        return []
    out = []
    # What was compared is counted. Text that carries none of these
    # quantities satisfies the requirement to have text and yields no
    # finding, so the counts are what distinguish a comparison that agreed
    # from one that did not take place.
    compared = 0
    labels_in_model = 0
    scan_text = ctx.notes_text
    for label, (pat, tol, cat, item) in NUMERIC.items():
        vals = ctx.cif.column(cat, item)
        model_v = None
        for v in vals:
            try:
                model_v = float(v)
                break
            except (TypeError, ValueError):
                continue
        if model_v is None:
            continue
        # {value: the literal it was written as}. The literal is kept
        # because the precision it was written to decides how close two
        # statements of the quantity have to be before they disagree.
        found: dict[float, str] = {}
        where: dict = {}   # value -> the sentence that stated it
        # Read sentence by sentence, because whether a number states the
        # final value is a property of its sentence and not of the file.
        uncompared = []
        # A run of dots is not a sentence end. Tables are written with dotted
        # leaders, as in "R-free ........ 0.4200", and a split there would
        # separate the label from its value. The boundary therefore requires
        # a non-dot character before the stop.
        for sent in re.split(r"(?<=[^.;\s][.;])\s+", scan_text):
            # (position, value, literal), kept in text order. The rule for a
            # sentence reporting a change is "the value it ends on is the
            # current one", and that rule needs the order a reader sees
            # rather than the order in which the patterns run.
            seen, from_to = [], False
            s = sent
            # The paired form is read inside the sentence, like every other
            # form, because a pair carries no indication of when it was
            # measured: "Initially R-work / R-free were 0.3000 / 0.3500" is
            # history and "Final R-work / R-free were 0.2000 / 0.2500" is
            # the deposited model. The sentence supplies that distinction.
            pairs = [m for m in _PAIR.finditer(s)
                     if m.group(1).lower() != m.group(2).lower()]
            if label in ("R-work", "R-free"):
                want = label.split("-")[1]
                for m in pairs:
                    raw = (m.group(3) if m.group(1).lower() == want
                           else m.group(4))
                    v = _as_fraction(raw)
                    if v is None or not _plausible(label, v):
                        continue
                    seen.append((m.start(), v, raw))
            # The pair's span is blanked whichever label is being read, so
            # that the single-label pattern cannot skip the dots and
            # capture the other half of the pair.
            for m in reversed(pairs):
                s = s[:m.start()] + " " * (m.end() - m.start()) + s[m.end():]
            # The explicit from-to form next, with its span removed.
            want = _FROM_TO_LABEL.get(label)
            if want is not None:
                for m in _LABEL_FROM_TO.finditer(s):
                    if m.group(1).lower() != want:
                        continue
                    v = _as_fraction(m.group(3))
                    if v is None or (label in _PLAUSIBLE
                                     and not _plausible(label, v)):
                        continue
                    seen.append((m.start(), v, m.group(3)))
                    from_to = True
                    s = s[:m.start()] + " " * (m.end() - m.start()) \
                        + s[m.end():]
            for m in re.finditer(pat, s, re.I):
                # A pattern may offer the value in more than one group, one
                # per word order it accepts. The one that matched is the one
                # that is not None.
                raw = next((g for g in m.groups() if g is not None), None)
                if raw is None:
                    continue
                v = _as_fraction(raw)
                if v is None:
                    continue
                between = s[max(0, m.end(0) - len(raw) - 20):
                            m.end(0) - len(raw)]
                if _is_a_change(between):
                    continue
                if label in _PLAUSIBLE and not _plausible(label, v):
                    continue
                seen.append((m.start(), v, raw))
            if not seen:
                continue
            seen.sort(key=lambda t: t[0])
            vals = [(v, raw) for _, v, raw in seen]
            if from_to:
                # The final value was named by the form itself.
                found.update(dict(vals))
                for _v, _raw in vals:
                    where.setdefault(_v, sent.strip()[:200])
            elif _HISTORICAL.search(sent):
                # The last value is the one the sentence ends on, the state
                # it is reporting. The earlier ones are its history and are
                # not statements about the deposited model.
                if len(vals) > 1:
                    found[vals[-1][0]] = vals[-1][1]
                    where.setdefault(vals[-1][0], sent.strip()[:200])
                else:
                    # One value and a marker that something changed. It could
                    # be the final value or the one it changed from, and
                    # nothing here decides which, so it is not compared.
                    uncompared.append(sent.strip()[:160])
            else:
                found.update(dict(vals))
                for _v, _raw in vals:
                    where.setdefault(_v, sent.strip()[:200])
        labels_in_model += 1
        compared += len(found)
        # The comparison runs at whichever tolerance is wider, the
        # quantity's or the one the text was written to. A header of
        # 0.2473 does not contradict a text saying 0.25.
        #
        # A contradiction requires that the header's value is stated
        # nowhere in the text. A Methods section describing more than one
        # structure states several values, and one of them may be this
        # model's. Where it is, the text and the header agree about this
        # model and the other values describe something else.
        #
        # The test is definitional and matches no cue phrase such as
        # "reference complex", so it does not depend on how the other
        # structure is described.
        def _agrees(v, raw):
            return abs(v - model_v) <= max(tol, _half_width(raw))

        agreeing = sorted(v for v, raw in found.items() if _agrees(v, raw))
        conflicting = sorted(v for v, raw in found.items()
                             if not _agrees(v, raw))

        if conflicting and agreeing:
            _quoted = " ".join(
                'For %s: "%s"' % (v, where.get(v, ""))
                for v in (agreeing + conflicting) if where.get(v))
            out.append(Finding(
                "consistency.numbers_across_files", INFO,
                f"{label} agrees with the model, and the text states "
                f"another value that may belong to a different structure",
                evidence=(
                    f"model header {model_v}; the text states "
                    f"{', '.join(str(a) for a in agreeing)}, which agrees, "
                    f"and also {', '.join(str(c) for c in conflicting)}. "
                    + _quoted),
                fix=("Nothing here needs correcting if the other value "
                     "belongs to a different structure. Where a Methods "
                     "section describes more than one, say which structure "
                     "each value belongs to in the sentence that states it, "
                     "so a reader and a checker can both tell."),
                where=ctx.model_path))
            conflicting = []
        if conflicting:
            out.append(Finding(
                "consistency.numbers_across_files", WARNING,
                f"{label} differs between the model and the accompanying text",
                evidence=f"model header {model_v}; text also states "
                         f"{', '.join(str(c) for c in conflicting)}",
                fix="A disagreement does not say which file is wrong. "
                    "Establish the value from the primary record (image "
                    "headers, processing and refinement logs, not notes), "
                    "then correct whichever file disagrees with it and "
                    "regenerate Table 1 from the value you establish.",
                where=ctx.model_path))
        elif uncompared:
            # Neither a pass nor a conflict. One value in a sentence that
            # describes a change could be the final value or an earlier one,
            # and nothing here decides which.
            out.append(Finding(
                "consistency.numbers_across_files", INFO,
                f"a statement of {label} could not be compared with the "
                f"model header",
                evidence=f"model header {model_v}; the text describes a "
                         f"change and states one value: "
                         f"{'; '.join(uncompared[:3])}",
                fix=f"Say which model the value belongs to. A sentence "
                    f"reporting a change states the final value last, as in "
                    f"\"{label} improved from 0.31 to {model_v}\", and that "
                    f"form is compared with the header.",
                where=ctx.model_path))

    # Nothing compared is not agreement. Where the model header states
    # none of these quantities, or where the text supplied yields no value
    # of a quantity the header states, the comparison did not take place
    # and the result is UNCHECKED, which the verdict counts as missing
    # coverage. The two cases are reported separately because they are
    # resolved differently: one by completing the header, the other by
    # supplying the right document.
    if not labels_in_model:
        out.append(Finding(
            "consistency.numbers_across_files", UNCHECKED,
            "did not run: the model header states none of the quantities "
            "this compares",
            evidence=f"none of {', '.join(sorted(NUMERIC))} carries a "
                     f"numeric value in this header, so the "
                     f"{len(ctx.notes_text.split())} word(s) of text "
                     f"supplied had nothing to be compared against",
            fix="Complete the refinement statistics in the coordinate "
                "file. Until the header states them, agreement between "
                "the model and the text cannot be established for any of "
                "these quantities, and this check reports that rather "
                "than agreeing.",
            where=ctx.model_path))
    elif not compared:
        out.append(Finding(
            "consistency.numbers_across_files", UNCHECKED,
            "did not run: the text supplied states none of the quantities "
            "this compares",
            evidence=f"the model header carries {labels_in_model} of "
                     f"{len(NUMERIC)} comparable quantities "
                     f"({', '.join(sorted(NUMERIC))}), and the "
                     f"{len(ctx.notes_text.split())} word(s) of text "
                     f"supplied state none of them",
            fix="Supply the document that states them, usually the methods "
                "draft or the deposition remarks. A document that mentions "
                "none of these quantities cannot be compared against the "
                "header, and this check reports that rather than agreeing.",
            where=ctx.model_path))
    return out


# Words that describe where a chemical component came from. If the model and the
# prose attribute the same component to different stages, one of them is stale.
_SOURCE_TERMS = {
    "purification": ["purification", "purified", "ni-nta", "talon", "imidazole",
                     "affinity", "carry-over", "carryover"],
    "crystallisation": ["crystalli", "reservoir", "drop", "additive", "screen",
                        "well solution", "mother liquor"],
    "cryoprotection": ["cryo", "cryoprotect", "freezing"],
    "soaking": ["soak", "soaked", "soaking"],
}


# Clauses this check does not read as an attribution. A match excludes
# the clause from the stage set rather than reversing it, because
# "contained no sulfate" says where the component was not and does not
# state where it was.
_NEGATED = re.compile(
    r"\b(no|not|none|never|without|free of|devoid of|absent|lacked|"
    r"lacking|excluded|omitted|did not|does not|was not|were not|"
    r"contained no|contains no)\b")


@check("consistency.ligand_provenance", requires=("cif", "notes"))
def ligand_provenance(ctx: Context) -> list[Finding]:
    """The model and the prose must agree on where a modelled species came from."""
    if ctx.cif is None or ctx.st is None or not ctx.notes_text:
        return []
    het = {r.name for ch in ctx.st[0] for r in ch
           if r.het_flag == "H" and r.name != "HOH"}
    if not het:
        return []
    cif_text = " ".join(ctx.cif.column("_exptl_crystal_grow", "pdbx_details"))
    if not cif_text:
        return []

    NAMES = {"SO4": ["sulfate", "sulphate"], "PO4": ["phosphate"],
             "ZN": ["zinc"], "CA": ["calcium"], "MG": ["magnesium"],
             "CL": ["chloride"], "GOL": ["glycerol"], "EDO": ["ethylene glycol"]}
    out = []
    # The components the text speaks about are counted: a component
    # counts when a clause of the text names it together with a stage,
    # negated or not. Text naming none of the modelled components
    # satisfies the requirement to have text and yields no finding, so
    # the count is what distinguishes a comparison that agreed from one
    # that did not take place.
    spoke_about = 0
    for comp in sorted(het):
        # A component is named by a token, not by a run of letters, so
        # that a modelled NA is not found inside "native" in the sentence
        # "The native protein was purified".
        #
        # The common names are prose and are read without regard to case.
        # The component code is read as a code, in the capitals a
        # coordinate file writes it in, because several codes are also
        # ordinary English words (ACT, CIT and NA among them) and a
        # case-blind token match would read those words as the component.
        aliases = NAMES.get(comp, [])
        pats = [re.compile(r"\b" + re.escape(w) + r"\b", re.I)
                for w in aliases]
        pats.append(re.compile(r"\b" + re.escape(comp) + r"\b"))
        # The clauses in each source that mention this component.
        #
        # A negated clause is not an attribution. "The purification
        # buffers contained no sulfate" names the component and the
        # stage, and read as an attribution it would overlap with a model
        # that attributes the sulfate to purification and report
        # agreement on a contradiction. Such a clause is excluded from
        # the stage set and counted, so that the check reports that it
        # could not compare.
        def as_prose(text: str) -> str:
            """Line markers out, wrapped lines joined into sentences.

            A document is wrapped and may be quoted. Markdown carries a
            blockquote as `> ` at the start of every wrapped line, so a
            sentence read without stripping it contains the marker in
            its middle, as in `which > lie on the outer surface`. List
            bullets and the `>` of an email quote behave the same.

            The markers are removed per line and the lines are then
            joined with a space, so a sentence wrapped across several
            lines is one sentence here.
            """
            lines = []
            for ln in (text or "").splitlines():
                ln = re.sub(r"^\s*(?:>\s*)+", "", ln)
                ln = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", ln)
                lines.append(ln.strip())
            return " ".join(x for x in lines if x)

        def stage_of(text: str) -> tuple:
            stages, skipped = set(), []
            # Sentences first, then clauses within each.
            #
            # An attribution is a clause-level statement. One sentence can
            # say that the modelled sulfate derives from a named additive
            # and that the base reservoir contains neither sulfate nor
            # phosphate, and there the second clause corroborates the
            # first by excluding the other candidate source.
            #
            # Each clause is therefore judged on its own. A clause that
            # names the component and a stage positively contributes that
            # stage. A negated clause is skipped and counted, and does not
            # cancel a positive clause beside it.
            prose = as_prose(text)
            for sent in re.split(r"(?<=[.!?])\s+", prose):
                if not any(p.search(sent) for p in pats):
                    continue
                # A coordinating conjunction separates clauses too.
                # "The sulfate came from the additive, and the protein
                # was co-crystallised with a duplex that is not
                # modelled" is one sentence carrying a positive
                # attribution and an unrelated negation, and the
                # comma-and boundary keeps the two in separate clauses.
                for clause in re.split(r"\s*[;:]\s*"
                                       r"|,\s+(?:and|or)\s+"
                                       r"|\s+(?:but|although|whereas|"
                                       r"while)\s+", sent):
                    # The clause must name the component, not merely sit in
                    # a sentence that does. A wrapped document puts several
                    # statements in one sentence, and a clause about an
                    # unmodelled DNA duplex is not evidence about where a
                    # sulfate came from.
                    if not any(p.search(clause) for p in pats):
                        continue
                    low = clause.lower()
                    named = {stage for stage, terms in _SOURCE_TERMS.items()
                             if any(t in low for t in terms)}
                    if not named:
                        continue
                    if _NEGATED.search(low):
                        skipped.append(clause.strip())
                        continue
                    stages |= named
            return stages, skipped

        in_cif, skip_cif = stage_of(cif_text)
        in_notes, skip_notes = stage_of(ctx.notes_text)
        if in_notes or skip_notes:
            spoke_about += 1
        skipped = skip_cif + skip_notes
        # A clause that could not be read does not cancel one that was.
        # The disagreement is tested first and reported in its own right,
        # and a negated clause is reported as well, so that a negation
        # elsewhere in the text cannot suppress a contradiction. The
        # negation finding guards against a false agreement.
        disagree = bool(in_cif and in_notes and not (in_cif & in_notes))
        if disagree:
            out.append(Finding(
                "consistency.ligand_provenance", WARNING,
                f"{comp}: the model and the accompanying text attribute it to "
                f"different stages of the experiment",
                evidence=f"model says {'/'.join(sorted(in_cif))}; "
                         f"text says {'/'.join(sorted(in_notes))}",
                fix="A disagreement does not say which file is wrong. "
                    "Establish where the component came from from the "
                    "primary experimental record, the purification and "
                    "crystallisation notes written at the bench, then "
                    "correct whichever file disagrees with it. The "
                    "coordinate file is the one that reaches the archive "
                    "and the one least often re-read after a fact is "
                    "revised, so it is the likelier of the two to be stale "
                    "and it is not established to be the wrong one here.",
                where=ctx.model_path))
        if skipped and not (in_cif and in_notes and in_cif & in_notes):
            # Something about this component is stated and could not be
            # read. It is reported, because silence would read as a
            # comparison that took place and found nothing.
            out.append(Finding(
                "consistency.ligand_provenance", WARNING,
                f"{comp}: a statement about its origin could not be "
                f"compared, because it is negated",
                evidence="; ".join(s_[:110] for s_ in skipped[:2]),
                fix="Read the statement and confirm the coordinate file "
                    "and the text agree. This check does not interpret "
                    "negation, so it reports that it could not compare "
                    "rather than that the sources agree.",
                where=ctx.model_path))
        if disagree or (skipped and not (in_cif and in_notes
                                         and in_cif & in_notes)):
            continue
        if in_cif & in_notes:
            # An overlap is not an agreement. A shared stage establishes
            # a shared stage and nothing more. Where one source also names
            # a stage the other does not, the two have not said the same
            # thing, so "provenance agrees" is reported only for equal
            # sets of stages.
            shared = in_cif & in_notes
            only_cif = in_cif - in_notes
            only_notes = in_notes - in_cif
            if not only_cif and not only_notes:
                agreed = Finding(
                    "consistency.ligand_provenance", INFO,
                    f"{comp}: provenance agrees across files "
                    f"({'/'.join(sorted(shared))})",
                    where=ctx.model_path)
            elif not (only_cif and only_notes):
                # One source names everything the other does and more, so
                # the two are consistent and one is less complete.
                fuller = "the text" if only_notes else "the model"
                extra = only_notes or only_cif
                agreed = Finding(
                    "consistency.ligand_provenance", INFO,
                    f"{comp}: the sources agree on "
                    f"{'/'.join(sorted(shared))}, and {fuller} names "
                    f"{'/'.join(sorted(extra))} as well",
                    evidence=f"model says {'/'.join(sorted(in_cif))}; "
                             f"text says {'/'.join(sorted(in_notes))}",
                    fix="If the component entered at more than one stage, "
                        "say so in both files. This is reported because "
                        "the two statements are not the same statement, "
                        "not because either is established to be wrong.",
                    where=ctx.model_path)
            else:
                # Each names a stage the other does not. The shared stage
                # does not settle that.
                agreed = Finding(
                    "consistency.ligand_provenance", WARNING,
                    f"{comp}: the model and the accompanying text agree on "
                    f"{'/'.join(sorted(shared))} and each names a stage "
                    f"the other does not",
                    evidence=f"model says {'/'.join(sorted(in_cif))}; "
                             f"text says {'/'.join(sorted(in_notes))}",
                    fix="A shared stage does not make the two statements "
                        "the same. Establish where the component came "
                        "from from the bench record, then make both files "
                        "say it.",
                    where=ctx.model_path)
            out.append(agreed)
            if skipped:
                # A negated clause beside an agreement does not weaken
                # the agreement, so it is reported at INFO beside the
                # agreement and does not replace it. A clause such as
                # "the base reservoir contains neither sulfate nor
                # phosphate", in the same sentence as an attribution to
                # a named additive, corroborates the attribution by
                # excluding the other candidate source.
                #
                # Where the stages disagree, or where only one source
                # speaks, a negated clause is reported as a WARNING by
                # the branches above. This branch runs only when the two
                # sources overlap, so the comparison has taken place.
                out.append(Finding(
                    "consistency.ligand_provenance", INFO,
                    f"{comp}: a further statement about its origin is "
                    f"negated and was not interpreted",
                    evidence="; ".join(s_[:110] for s_ in skipped[:2]),
                    fix="No action follows from this on its own. The "
                        "sources already agree on the stage above. This "
                        "check does not interpret negation, so it names "
                        "the clause rather than folding it into the "
                        "comparison.",
                    where=ctx.model_path))

    # Nothing compared is not agreement. A document that names none of
    # the modelled components yields UNCHECKED, which the verdict counts
    # as missing coverage, so that supplying such a document does not move
    # the answer towards ready.
    if het and not spoke_about:
        out.append(Finding(
            "consistency.ligand_provenance", UNCHECKED,
            "did not run: the text supplied names none of the modelled "
            "components",
            evidence=f"modelled: {', '.join(sorted(het))}; the "
                     f"{len(ctx.notes_text.split())} word(s) of text "
                     f"supplied name none of them, under the component "
                     f"codes or the common names this check reads",
            fix="Supply the document describing the experiment, usually "
                "the methods draft or the deposition remarks. A document "
                "that names none of the modelled components cannot be "
                "compared against the coordinate file, and this check "
                "reports that rather than agreeing.",
            where=ctx.model_path))
    return out
