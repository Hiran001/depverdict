# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Agreement between the model and the experimental data."""
from __future__ import annotations

import math

import gemmi
from .registry import (check, Finding, Context, BLOCKER, WARNING, INFO,
                       UNCHECKED, UPSTREAM)


@check("data.structure_factors_supplied")
def structure_factors_supplied(ctx: Context) -> list[Finding]:
    """X-ray depositions require experimental data, so its absence is a
    finding in its own right and not merely missing coverage.

    wwPDB Policies and Processing Procedures, Section A, March 2025 v5.5,
    section 1: "structure factor or intensity data are required for X-ray
    submissions", and mandatory X-ray structure factor deposition began on
    1 February 2008.

    Reported separately from the UNCHECKED entries of the data checks
    that require a reflection file. Those say the checks could not run.
    This says the deposition lacks something the archive requires, and it
    is the statement that changes the verdict.
    """
    if ctx.mtz is not None:
        return []
    # Only for X-ray. An electron-microscopy or NMR entry is not short of
    # structure factors, and a BLOCKER there would be false.
    from .metadata import is_xray
    if ctx.cif is not None and not is_xray(ctx):
        return []
    return [Finding(
        "data.structure_factors_supplied", BLOCKER,
        "no reflection file was supplied, and an X-ray deposition requires "
        "experimental data",
        evidence="wwPDB Policies and Processing Procedures, Section A, "
                 "March 2025 v5.5, section 1. This run cannot distinguish "
                 "a file you did not pass to it from one you do not have.",
        fix="Re-run with the structure factors if you have them. Three "
            "checks that compare the model against the data were skipped "
            "and are listed as not run.",
        where=ctx.model_path)]


@check("data.cell_and_symmetry", requires=("mtz",))
def cell_and_symmetry(ctx: Context) -> list[Finding]:
    if ctx.st is None or ctx.mtz is None:
        return []
    out = []
    # The space group is compared, not the spelling of its name. "H 3 2"
    # and "R 3 2" are the same group, number 155, and differ only in which
    # convention wrote the file. The canonical key is the extended
    # Hermann-Mauguin symbol, which equates genuine aliases and keeps
    # genuine settings apart: C 1 2 1 and I 1 2 1 are both number 5 and
    # remain distinct under it.
    m_raw = ctx.st.spacegroup_hm or ""
    d_raw = ctx.mtz.spacegroup.hm if ctx.mtz.spacegroup else ""
    m_sg = gemmi.find_spacegroup_by_name(m_raw) if m_raw else None
    d_sg = gemmi.find_spacegroup_by_name(d_raw) if d_raw else None

    if m_raw and d_raw and (m_sg is None or d_sg is None):
        # An unresolvable name is not evidence of a mismatch. The finding
        # says which name could not be resolved.
        if m_raw.replace(" ", "") != d_raw.replace(" ", ""):
            out.append(Finding(
                "data.cell_and_symmetry", WARNING,
                "space group names differ and could not be resolved to "
                "compare them properly",
                evidence=f"model {m_raw!r} vs data {d_raw!r}; "
                         f"{'model' if m_sg is None else 'data'} name is not "
                         f"in the space-group table",
                fix="Check the names by hand. A difference in spelling is "
                    "not necessarily a difference in symmetry."))
    elif m_sg and d_sg and m_sg.xhm() != d_sg.xhm():
        same_number = m_sg.number == d_sg.number
        out.append(Finding(
            "data.cell_and_symmetry",
            WARNING if same_number else BLOCKER,
            ("model and data use different SETTINGS of the same space group"
             if same_number else
             "space group differs between model and reflection file"),
            evidence=(f"model {m_raw} ({m_sg.xhm()}) vs data {d_raw} "
                      f"({d_sg.xhm()})"
                      + (f"; both are number {m_sg.number}" if same_number
                         else f"; numbers {m_sg.number} and {d_sg.number}")),
            fix=("Different settings imply different cell choices. Confirm "
                 "the cell below agrees before depositing."
                 if same_number else
                 "These must agree. Establish which is right before "
                 "depositing.")))
    elif m_sg and d_sg and m_raw.replace(" ", "") != d_raw.replace(" ", ""):
        out.append(Finding(
            "data.cell_and_symmetry", INFO,
            "model and data name the same space group differently",
            evidence=f"model {m_raw}, data {d_raw}, both {m_sg.xhm()} "
                     f"(number {m_sg.number})"))
    mc, dc = ctx.st.cell, ctx.mtz.cell
    diffs = [(n, a, b) for n, a, b in
             (("a", mc.a, dc.a), ("b", mc.b, dc.b), ("c", mc.c, dc.c),
              ("alpha", mc.alpha, dc.alpha), ("beta", mc.beta, dc.beta),
              ("gamma", mc.gamma, dc.gamma))
             if abs(a - b) > max(0.05, 0.002 * max(abs(a), abs(b)))]
    if diffs:
        out.append(Finding(
            "data.cell_and_symmetry", WARNING,
            "unit cell differs between model and reflection file",
            evidence="; ".join(f"{n}: model {a:.3f} vs data {b:.3f}" for n, a, b in diffs),
            fix="Small differences can come from reprocessing; confirm the "
                "reflection file is the one this model was refined against."))
    if not out and not m_raw:
        # Nothing was compared, so agreement is not reported. Every
        # symmetry branch above is guarded on both names being present,
        # and a CIF null in `_symmetry.space_group_name_H-M` leaves
        # `Structure.spacegroup_hm` an empty string. A bare `?` and a bare
        # `.` both produce it, and only a quoted `'?'` reaches the
        # unresolvable-name branch. No other check in the report names
        # the absence.
        out.append(Finding(
            "data.cell_and_symmetry", WARNING,
            "the model states no space group, so the symmetry was NOT "
            "compared with the reflection file",
            measured=False,
            evidence=f"`_symmetry.space_group_name_H-M` is absent or null "
                     f"in the model; the reflection file states "
                     f"{(ctx.mtz.spacegroup.hm if ctx.mtz.spacegroup else None)!r}. "
                     f"The cell was compared and agrees: "
                     f"{mc.a:.2f} {mc.b:.2f} {mc.c:.2f}.",
            fix="State the space group in the model header. The archive "
                "requires it and no symmetry comparison is possible "
                "without it."))
    elif not out:
        out.append(Finding("data.cell_and_symmetry", INFO,
                           f"model and data agree: {ctx.st.spacegroup_hm}, "
                           f"cell {mc.a:.2f} {mc.b:.2f} {mc.c:.2f}"))
    return out


# mmCIF `_refln.status` codes that are not observations. A row carrying
# one of these has no intensity to withhold, so it legitimately has no
# free-R flag and is not a reflection whose flag was lost.
#
#   x  systematically absent
#   <  unobserved
#   -  unreliable, excluded
#   h  flagged for exclusion
#   l  unreliable
#
# `o` (observed, working) and `f` (observed, in the free set) are the
# observations.
_NON_OBSERVATION_STATUS = frozenset({"x", "<", "-", "h", "l"})


def _non_observations(sf_path) -> int | None:
    """How many rows the source marks as non-observations.

    `None` where the source is not an mmCIF or carries no
    `_refln.status`, which is a different answer from zero and is
    reported as such: without the column nothing can be subtracted and
    the unflagged count stays an upper bound.
    """
    if not sf_path:
        return None
    try:
        import gemmi
        if not str(sf_path).lower().endswith((".cif", ".ent", ".txt")):
            return None
        block = gemmi.cif.read(str(sf_path)).sole_block()
        rows = block.find(["_refln.status"])
        if not len(rows):
            return None
        return sum(1 for r in rows
                   if r.str(0).strip().lower() in _NON_OBSERVATION_STATUS)
    except Exception:                                         # noqa: BLE001
        return None


@check("data.free_set", requires=("mtz",))
def free_set(ctx: Context) -> list[Finding]:
    """A test set must be present, of sensible size, and never regenerated.

    Regenerating the free set after refinement leaks the test data into the
    working set and makes R-free meaningless while looking better.
    """
    if ctx.mtz is None:
        return []
    labels = [c.label for c in ctx.mtz.columns]
    # The package's own list of test-set labels, `FREE_LABELS`, is
    # matched first. It holds labels that a substring test on "free"
    # would miss, such as `TEST`, which common refinement pipelines
    # write. The substring test is the fallback when no listed label is
    # present, so a label outside the list that contains "free" is still
    # found.
    from ..data.reflections import FREE_LABELS
    _known = {x.lower() for x in FREE_LABELS}
    cand = [c for c in ctx.mtz.columns if c.label.lower() in _known]
    if not cand:
        cand = [c for c in ctx.mtz.columns if "free" in c.label.lower()]
    if not cand:
        return [Finding(
            "data.free_set", BLOCKER,
            "no free-R flag column in the reflection file",
            evidence=f"columns present: {', '.join(labels)}",
            fix="Deposit the reflection file containing the SAME test set used "
                "for refinement. A regenerated set invalidates R-free.")]
    # Each Column is iterated directly, because gemmi.Mtz is not iterable
    # and the numpy .array export is optional.
    #
    # The name-matching columns are counted in turn, and the first that
    # carries a value for at least one reflection is the one reported on. A
    # label match alone does not make a column usable, and a file whose
    # flags sit in a second column of the same name family is not blocked
    # on the first.
    import collections

    def _count(col):
        """Flag values in one column, or None if it holds something that is
        not a flag.

        The conversion is guarded. A column whose name matches the family
        may hold anything, and a non-finite value raises on conversion to an
        integer. None is returned for such a column, so that one unusable
        column does not stop the check when another column of the same
        family holds the test set.
        """
        vc = collections.Counter()
        for v in col:
            if v != v:            # NaN: no flag for this reflection
                continue
            try:
                iv = int(v)
            except (ValueError, OverflowError):
                return None       # not a flag column, whatever its name
            if iv != v:           # a fractional value is not a flag either
                return None
            vc[iv] += 1
        return vc

    counted = []
    usable = []
    unreadable = []
    for c in cand:
        vc = _count(c)
        if vc is None:
            unreadable.append(c.label)
            counted.append((c.label, collections.Counter()))
            continue
        counted.append((c.label, vc))
        if vc:
            usable.append((c.label, vc))
            # The loop stops at the first usable column. The rest are not
            # needed to answer the question, and reading them could only
            # add a way to fail on a file that has a test set.
            break
    names = ", ".join(lab for lab, _ in counted)
    n_rows = ctx.mtz.nreflections

    if not usable and not n_rows:
        # No reflections is not a statement about the test set. A file
        # carrying no reflections carries no flag value for that reason
        # alone, which establishes nothing about whether reflections were
        # withheld. It is reported as missing coverage, so that the verdict
        # is INCOMPLETE rather than READY, and is kept apart from the
        # condition below, which is a fact about the flags themselves.
        return [Finding(
            "data.free_set", UNCHECKED,
            "did not run: the reflection file contains no reflections, so "
            "the test set was not examined",
            evidence=f"0 reflections in the file; column(s) {names} match the "
                     f"free-R flag name and are therefore empty for an "
                     f"arithmetic reason. No conclusion about the test set "
                     f"follows from the absence of a finding here.",
            fix="Check the reflection file is the one refinement used. A file "
                "with no reflections supports no comparison against the "
                "model.",
            where=ctx.model_path)]

    if not usable:
        # A column holding no value for any reflection withheld nothing.
        # The condition is named here, because in the arithmetic below an
        # empty count would yield no finding at all. The neighbouring
        # conditions, no column of this name and one value for every
        # reflection, are BLOCKERs on the same ground, and this state is no
        # weaker than either: the deposited data identifies no test set.
        return [Finding(
            "data.free_set", BLOCKER,
            f"the free-R flag column{'s' if len(counted) > 1 else ''} "
            f"{names} hold{'' if len(counted) > 1 else 's'} no value for any "
            f"reflection, so the file identifies no test set",
            evidence=f"0 of {n_rows} reflections carry a flag value in "
                     f"{names}. Two conditions produce this identical state "
                     f"and a reflection file cannot separate them: flags lost "
                     f"in a merge or format conversion, and a file written "
                     f"without a test set. What is reported is the state "
                     f"itself, that the data carries no test flags, which "
                     f"holds under either reading and leaves an R-free "
                     f"computed elsewhere unreproducible from this file.",
            fix="Deposit the reflection file containing the SAME test set "
                "used for refinement. wwPDB Policies and Processing "
                "Procedures, Section A, March 2025 v5.5, 'Structure factors': "
                "the structure factor file should include h, k, l, F, SigmaF "
                "(and/or I and SigmaI) and test flags. If the flags were lost "
                "in conversion, recover the original file rather than "
                "regenerating them.",
            where=ctx.model_path)]

    label, vals = usable[0]
    total = sum(vals.values())

    # A free-R flag is not necessarily binary. CCP4 commonly writes 20 bins
    # (0-19) where value 0 is the test set and the rest are working. Taking
    # the least-populated value as "the test set" would pick an arbitrary
    # bin, so the convention is handled explicitly.
    #
    # A column carrying one value withheld nothing. The least-populated
    # value would then be the whole column, a "test set" of 100%, so the
    # condition is named and reported before any fraction is computed.
    if len(vals) == 1:
        only = next(iter(vals))
        # "No reflections were withheld" is a claim about the refinement,
        # and this column is evidence about the file. Where the model
        # header carries an R-free, a test set existed and the flags are
        # missing from this copy. That is the same BLOCKER with a
        # different message, one that directs the depositor to recover
        # the file rather than to re-refine.
        #
        # The R-free is read from `st.meta.refinement`, where gemmi
        # parses the refinement block. `st.info` carries no refinement
        # statistics: on a released entry its keys are `_entry.id`,
        # `_exptl.method`, `_struct.title` and the like. An absent R-free
        # arrives as `nan` rather than as a missing key, so the value is
        # tested for being finite.
        _rfree = None
        try:
            for _rec in (ctx.st.meta.refinement if ctx.st is not None
                         else []):
                _v = getattr(_rec, "r_free", None)
                if _v is not None and _v == _v and 0.0 < float(_v) < 1.0:
                    _rfree = float(_v)
                    break
        except Exception:                                     # noqa: BLE001
            _rfree = None
        _had_a_test_set = _rfree is not None
        if _had_a_test_set:
            return [Finding(
                "data.free_set", BLOCKER,
                f"the free-R flag column '{label}' carries a single value "
                f"({only}), so THIS FILE identifies no test set, while the "
                f"model header reports an R-free of {_rfree:.3f}",
                evidence=f"{total} of {total} flagged reflections have flag "
                         f"{only}. An R-free in the header means a test set "
                         f"existed at refinement, so the flags are absent "
                         f"from this copy rather than never having been "
                         f"assigned.",
                fix="Recover the reflection file carrying the ORIGINAL "
                    "flags. Regenerating them leaks the test data into the "
                    "working set and makes the deposited R-free "
                    "unreproducible. Do not re-refine against a new test "
                    "set to make this check pass.")]
        return [Finding(
            "data.free_set", BLOCKER,
            f"the free-R flag column '{label}' carries a single value "
            f"({only}) for every reflection, so no reflections were withheld",
            evidence=f"{total} of {total} flagged reflections have flag "
                     f"{only}. A test set that contains everything, or "
                     f"nothing, cannot produce a meaningful R-free.",
            fix="Deposit the reflection file containing the SAME test set "
                "used for refinement. If the flags were lost in conversion, "
                "recover the original file rather than regenerating them.")]

    if len(vals) <= 2:
        flag, n = min(vals.items(), key=lambda kv: kv[1])
        scheme = f"binary flag, test = {flag}"
    else:
        flag = 0 if 0 in vals else min(vals)
        n = vals[flag]
        scheme = f"{len(vals)} bins (CCP4 style), test = {flag}"
    frac = n / total

    # The denominator is stated. `total` counts reflections that carry a
    # flag, which is not the number of reflections in the file, because a
    # missing value is dropped by the counter above. The rows with no flag
    # are reported beside the fraction.
    n_unflagged = max(0, n_rows - total)
    _nonobs_here = _non_observations(getattr(ctx, "sf_path", None))
    if n_unflagged and _nonobs_here is not None:
        _n_no = min(_nonobs_here, n_unflagged)
        _tail = (f"; {n_unflagged} of {n_rows} rows carry no flag value, "
                 f"{_n_no} of them marked as non-observations by "
                 f"`_refln.status` and so carrying nothing to withhold")
    elif n_unflagged:
        _tail = (f"; {n_unflagged} of {n_rows} rows carry no flag value "
                 f"and are not counted in that fraction. The source "
                 f"carries no `_refln.status`, so how many were "
                 f"non-observations is unknown")
    else:
        _tail = ""
    denom = (f"{n} of {total} flagged reflections ({frac*100:.1f}%)" + _tail)
    out = [Finding("data.free_set", INFO,
                   f"free set '{label}': {scheme}; {denom}")]
    # The fraction is bounded both ways. Taking the least-populated value
    # of a column that does not use the convention assumed here picks an
    # arbitrary bin, and the symptom is a fraction far from the 5 to 10
    # per cent a test set carries. A fraction above 50 per cent is
    # therefore a WARNING, and one above 25 per cent is noted at INFO.
    # The lower bound, 2 per cent, is tested at the end of the function.
    if frac > 0.50:
        out.append(Finding(
            "data.free_set", WARNING,
            f"the apparent test set is {frac*100:.1f}% of the flagged "
            f"reflections, which is not a test set",
            evidence=f"{scheme}. Either the flag convention in this file "
                     f"is not the one read here, or the working and test "
                     f"sets are the wrong way round. A test set is "
                     f"normally 5 to 10 per cent.",
            fix="Check which flag value marks the test set in this file. "
                "If the convention is inverted, the R-free reported "
                "against it was computed on the working data."))
    elif frac > 0.25:
        out.append(Finding(
            "data.free_set", INFO,
            f"the test set is {frac*100:.1f}% of the flagged reflections, "
            f"which is larger than the usual 5 to 10 per cent",
            evidence=f"{scheme}. Large test sets are legitimate at low "
                     f"resolution and waste observations otherwise. This "
                     f"check does not refuse one.",
            fix="Nothing to do if this was deliberate."))
    # A row the source marks as a non-observation has no flag to lose,
    # so such rows are subtracted from the unflagged count. Measured on a
    # released entry: the converted MTZ carries 2035 rows with no flag
    # value, and `_refln.status` marks 2023 as systematically absent and
    # 12 as excluded. 2023 + 12 = 2035, so every unflagged row there is a
    # non-observation.
    _nonobs = _non_observations(getattr(ctx, "sf_path", None))
    _lost = n_unflagged
    _nonobs_note = ""
    if _nonobs is not None:
        _lost = max(0, n_unflagged - _nonobs)
        _nonobs_note = (f" {min(_nonobs, n_unflagged)} of them are marked "
                        f"as non-observations by `_refln.status` and have "
                        f"no flag to carry.")
    else:
        _nonobs_note = (" The source carries no `_refln.status`, so this "
                        "count is an UPPER BOUND: a systematically absent "
                        "or excluded row cannot be told from a lost flag.")
    if _lost:
        out.append(Finding(
            "data.free_set", WARNING,
            f"{_lost} of {n_rows} reflections carry no free-R flag",
            evidence="Those reflections are in neither the working set nor "
                     "the test set as the flag column describes them."
                     + _nonobs_note,
            fix="Check the reflection file is the one refinement used, and "
                "that no merge or conversion dropped the flags."))
    if frac < 0.02:
        out.append(Finding(
            "data.free_set", WARNING,
            f"test set is only {frac*100:.1f}% of reflections",
            evidence=f"{n} reflections",
            fix="Below about 2% (or ~1000 reflections) R-free becomes noisy. "
                "This is not fixable now: never regenerate the set post hoc."))
    return out


#: The number of shells for the signal measurement, fixed before any
#: structure was examined. The shells are of equal volume in reciprocal
#: space, so that each holds a comparable number of reflections and the
#: trend across them is readable.
_SIGNAL_SHELLS = 10
#: The conventional limit of useful signal. A shell whose mean I/sigma
#: is below this carries little information, and refining against it adds
#: noise to the model while inflating every agreement statistic. The value
#: is a convention. The measurement is the finding, and a reader who
#: prefers 1.5 or 3.0 can read the table and apply it.
_SIGNAL_FLOOR = 2.0
#: The working limit on CC-half, the criterion most datasets are cut on.
#: A shell whose CC-half is above this carries information even where its
#: mean I/sigma is far below 2. `0.3` is a convention in general use. The
#: check reports the measured value beside it and does not settle a
#: particular case, which is the role of paired refinement.
_CC_HALF_FLOOR = 0.3
#: Reflections a shell needs before its mean is read as a trend rather
#: than reported as a count. Equal-volume shells do not hold equal
#: populations where completeness falls, the cost of fixing the edges
#: geometrically, and a mean over a handful of reflections describes
#: those reflections only.
_SHELL_MIN_N = 20


def _cc_half_shells(ctx) -> list | None:
    """Per-shell CC-half from `_reflns_shell`, or None if not supplied.

    Returns None rather than an empty list when the category is absent,
    so that a caller can tell "the depositor stated no shells" from "every
    shell lacks a CC-half". A category that exists and carries no CC-half
    value is the second case and comes back as an empty list.
    """
    if ctx.cif is None:
        return None
    rows = ctx.cif.table("_reflns_shell",
                         ["d_res_high", "d_res_low", "pdbx_CC_half",
                          "meanI_over_sigI_obs", "number_unique_all",
                          "percent_possible_all"])
    if not rows:
        return None
    out = []
    for r in rows:
        try:
            cc = float(r.get("pdbx_CC_half", ""))
        except (TypeError, ValueError):
            continue
        try:
            hi = float(r.get("d_res_high", ""))
        except (TypeError, ValueError):
            continue
        row = {"d_high": hi, "cc_half": cc}
        for key, name in (("d_res_low", "d_low"),
                          ("meanI_over_sigI_obs", "mean_i_over_sigma"),
                          ("number_unique_all", "n_unique"),
                          ("percent_possible_all", "completeness")):
            try:
                row[name] = float(r.get(key, ""))
            except (TypeError, ValueError):
                row[name] = None
        out.append(row)
    # Highest resolution last, so that `[-1]` is the outermost shell
    # whatever order the depositor wrote the rows in. Without the sort, a
    # file listing shells from high to low would have its innermost
    # shell read as the cut.
    out.sort(key=lambda r: -r["d_high"])
    return out


def _intensity_columns(mtz):
    """(I, sigma) column labels, or None. Amplitudes are not used.

    A signal-to-noise trend is measured on intensities because that is what
    was observed. Amplitudes are derived, and the conversion is non-linear
    at low signal, the regime this check concerns.
    """
    labels = {c.label: c for c in mtz.columns}
    for i, sig in (("IMEAN", "SIGIMEAN"), ("I", "SIGI"),
                   ("IOBS", "SIGIOBS"), ("I-obs", "SIGI-obs")):
        if i in labels and sig in labels:
            return i, sig
    return None


def _amplitude_columns(mtz):
    """(F, sigma) column labels, or None.

    Kept separate from `_intensity_columns`. That function serves a
    signal trend, which must be measured on intensities because that is
    what was observed and because the conversion is non-linear at low
    signal. This one serves a coverage count, where the archive follows
    the amplitudes whenever a file carries them.
    """
    labels = {c.label for c in mtz.columns}
    for f, sig in (("F", "SIGF"), ("FP", "SIGFP"),
                   ("F-obs", "SIGF-obs"), ("FOBS", "SIGFOBS"),
                   ("F_meas_au", "F_meas_sigma_au")):
        if f in labels and sig in labels:
            return f, sig
    return None


def _completeness_columns(mtz):
    """The numerator column for a completeness count, and which it is.

    The archive follows the amplitudes when a file carries them, so the
    amplitudes are taken first. A selector that took the intensities
    whenever they are present would report a different quantity from the
    one a depositor is judged by.

    Measured over the 17 entries of `bench/cohort_files` whose structure
    factors carry both, against each entry's own `DataCompleteness` in
    the wwPDB validation report. Five are non-discriminating, giving the
    same count either way. Over the 13 that discriminate, the amplitude
    count matches the report for 12 and the intensity count for none.
    `4XS2` matches neither, its report reading 86.25 against 87.78 and
    95.51. Mean absolute error over all 17: 0.803 on amplitudes, 3.736
    on intensities, 2.769 on every row.

    For an intensity-only deposit the positive-intensity rule applies,
    confirmed separately to a mean error of 0.036 over 18 archive
    entries.

    Returns `(label, sigma_label, kind)` where kind is "amplitude" or
    "intensity", so that a caller can state which was used.
    """
    amp = _amplitude_columns(mtz)
    if amp is not None:
        return amp[0], amp[1], "amplitude"
    inten = _intensity_columns(mtz)
    if inten is not None:
        return inten[0], inten[1], "intensity"
    return None


def cc_star(cc_half) -> float | None:
    """CC*, the statistic Karplus & Diederichs 2012 recommend.

    `CC* = sqrt(2 CC_half / (1 + CC_half))`, equation 3 of Karplus &
    Diederichs 2012. It estimates the correlation of the merged data with
    the true signal, where CC-half is the correlation of two noisy
    half-datasets with each other, so CC-half systematically understates
    the information present. The paper's criterion is a comparison of a
    refined model's CC-free against CC*, not a threshold on CC-half.

    The square root is part of the expression. Equation 3 derives from
    the Spearman-Brown prophecy formula, which predicts the reliability
    of the doubled measurement, and a correlation with the true signal is
    the square root of a reliability. The archive publishes the quantity
    itself as `_reflns_shell.pdbx_CC_star`: over the 24 shell rows of
    `bench/cohort_files` that state both items, this form reproduces the
    depositor's own stated value to a mean absolute error of 0.0002 and a
    form without the root to 0.0242, worst row 0.2088 on `7Q1R`, whose
    CC-half of 0.330 is stated beside a CC* of 0.705 against 0.496. The
    same expression is what `iotbx.merging_statistics` computes, the code
    that writes `pdbx_CC_half`.

    Returned alongside CC-half rather than in place of it, because the
    threshold this check applies is on CC-half and a reader comparing
    against a published table needs the quantity that table reports.

    None for a CC-half at or below -1, where the expression is undefined,
    rather than a clipped value that would read as a measurement. The
    sign is carried and the magnitude is taken under the root, as the
    reference implementation does, so a negative CC-half does not take
    the root of a negative number. A CC-half below -1/3 then gives a
    magnitude above 1, which no correlation can take: it indicates a
    shell with no signal and is not a value to read.
    """
    if cc_half is None:
        return None
    d = 1.0 + float(cc_half)
    if d <= 0:
        return None
    sign = 1.0 if float(cc_half) >= 0 else -1.0
    return sign * math.sqrt(2.0 * abs(float(cc_half)) / d)


def _from_cc_half(shells: list, src: str | None = None) -> list[Finding]:
    """The verdict from the depositor's own per-shell CC-half.

    Both branches report. A supported cut is reported at INFO with the
    number, so that a depositor who sees a weak I/sigma in the validation
    report can see that the cut was examined. A table with any shell
    below the working limit is reported at UPSTREAM, and the finding
    recommends no number. A table whose values lie outside [-1, 1] is not
    read, and that is reported as a WARNING.
    """
    # A CC-half is a correlation, so a value outside [-1, 1] is on
    # another scale and the floor cannot be applied to it. A percentage
    # clears a floor of 0.3 by construction: 12.000 reads as supported
    # where the same shell stated as 0.120 falls below the floor.
    # Rescaling here would be a guess about the depositor's units, so the
    # table is reported as not read. Such a value typically comes from
    # an XDS CORRECT log, which prints the quantity as a percentage.
    _off_scale = [sh for sh in shells if not -1.0 <= sh["cc_half"] <= 1.0]
    if _off_scale:
        return [Finding(
            "data.resolution_supported", WARNING,
            f"the stated CC-half values were NOT read: "
            f"{len(_off_scale)} of {len(shells)} are outside [-1, 1], "
            f"so they are not correlations",
            measured=False,
            evidence=(f"read from {src or 'the stated shell table'}. "
                      f"Values include "
                      + ", ".join("%.3f" % sh["cc_half"]
                                  for sh in _off_scale[:4])
                      + ". A CC-half stated as a percentage clears any "
                        "floor on a fraction by construction, so no "
                        "verdict is read from this table rather than "
                        "rescaling it on an assumption about its units."),
            fix="State `_reflns_shell.pdbx_CC_half` as a fraction between "
                "-1 and 1. An XDS CORRECT log prints CC(1/2) as a "
                "percentage and an AIMLESS table prints it as a "
                "fraction.",
            where="data collection statistics")]
    # A CC-half is a correlation, so a value outside [-1, 1] is on
    # another scale and the floor cannot be applied to it. A percentage
    # clears a floor of 0.3 by construction: 12.000 reads as supported
    # where the same shell stated as 0.120 falls below the floor.
    # Rescaling here would be a guess about the depositor's units, so the
    # table is reported as not read. Such a value typically comes from
    # an XDS CORRECT log, which prints the quantity as a percentage.
    _off_scale = [sh for sh in shells if not -1.0 <= sh["cc_half"] <= 1.0]
    if _off_scale:
        return [Finding(
            "data.resolution_supported", WARNING,
            f"the stated CC-half values were NOT read: "
            f"{len(_off_scale)} of {len(shells)} are outside [-1, 1], "
            f"so they are not correlations",
            measured=False,
            evidence=(f"read from {src or 'the stated shell table'}. "
                      f"Values include "
                      + ", ".join("%.3f" % sh["cc_half"]
                                  for sh in _off_scale[:4])
                      + ". A CC-half stated as a percentage clears any "
                        "floor on a fraction by construction, so no "
                        "verdict is read from this table rather than "
                        "rescaling it on an assumption about its units."),
            fix="State `_reflns_shell.pdbx_CC_half` as a fraction between "
                "-1 and 1. An XDS CORRECT log prints CC(1/2) as a "
                "percentage and an AIMLESS table prints it as a "
                "fraction.",
            where="data collection statistics")]
    outer = shells[-1]
    weak = [sh for sh in shells if sh["cc_half"] < _CC_HALF_FLOOR]
    # CC* is printed beside every CC-half, because it is the statistic
    # the paper recommends and a closed-form transform of a number
    # already read. A shell at CC-half 0.24 is at CC* 0.62, the
    # difference between "below the convention" and "carries detectable
    # signal".
    #
    # The count behind each value is printed where the table states one,
    # as the I/sigma trend in `resolution_supported` prints `(n=...)`
    # with every mean, so that a three-reflection shell can be told from
    # a four-thousand-reflection one. The count is not used as a
    # population floor here: only 3 of the 54 models in
    # `bench/cohort_files` that state a per-shell CC-half also state
    # `number_unique_all`, so a floor would go unapplied on 94 per cent of
    # them.
    def _n_of(sh):
        n = sh.get("n_unique")
        if n is None:
            n = sh.get("n")
        return None if n is None else int(n)

    table = "; ".join(
        f"{sh['d_high']:.2f} A: CC-half {sh['cc_half']:.3f}"
        + (f" (CC* {cc_star(sh['cc_half']):.3f})"
           if cc_star(sh["cc_half"]) is not None else "")
        + (f", I/sigma {sh['mean_i_over_sigma']:.1f}"
           if sh.get("mean_i_over_sigma") is not None else "")
        + (f", n={_n_of(sh)}" if _n_of(sh) is not None
           else ", n not stated")
        for sh in shells[-4:])
    # The caller states the source. The default names the depositor's own
    # table, `_reflns_shell.pdbx_CC_half`, and a caller that computes the
    # shells from the reflection file passes its own description, so that
    # a derived figure is not reported as one the depositor stated.
    if src is None:
        src = ("the depositor's own data-collection statistics, "
               "_reflns_shell.pdbx_CC_half")
    if not weak:
        return [Finding(
            "data.resolution_supported", INFO,
            f"the resolution cutoff is supported by CC-half: the "
            f"outermost shell, at {outer['d_high']:.2f} A, has CC-half "
            f"{outer['cc_half']:.3f}",
            evidence=(
                f"read from {src}, {len(shells)} shell(s). {table}. "
                f"A shell carries information however low its mean "
                f"I/sigma is, provided its CC-half is above the noise, "
                f"which is the point of the statistic (Karplus & "
                f"Diederichs, 2012). **The working limit of about "
                f"{_CC_HALF_FLOOR} used here is a CONVENTION and the "
                f"citation above does not support it.** That paper's only "
                f"CC criterion of {_CC_HALF_FLOOR} is for the correlation "
                f"between independent measurements of ANOMALOUS signals, "
                f"used to choose the data for locating anomalous "
                f"scatterers (Schneider & Sheldrick, 2002), which is a "
                f"different quantity for a different purpose. Its own "
                f"highest-resolution bin has CC-half 0.09, significantly "
                f"non-zero over about 2100 reflection pairs, and it "
                f"argues that such data improve a model. Its recommended "
                f"statistic is CC*, not CC-half: CC* = 2 CC-half / "
                f"(1 + CC-half), compared against a refined model's "
                f"CC-free. So a shell below {_CC_HALF_FLOOR} here is a "
                f"reason to ask and is NOT evidence the data are "
                f"unusable. "
                f"THIS DOES NOT ESTABLISH that the limit is optimal, "
                f"only that the outermost shell is not empty."),
            fix="",
            where="data collection statistics")]
    return [Finding(
        "data.resolution_supported", UPSTREAM,
        f"CC-half falls below {_CC_HALF_FLOOR} in {len(weak)} of "
        f"{len(shells)} shell(s) and is {outer['cc_half']:.3f} in the "
        f"outermost, at {outer['d_high']:.2f} A",
        evidence=(
            f"read from {src}. {table}. CC-half is the criterion most "
            f"datasets are cut on, and about {_CC_HALF_FLOOR} is the "
            f"working limit in general use. **That figure is a "
            f"CONVENTION. The paired-refinement reference this check "
            f"points to does not support it: its only CC criterion of "
            f"{_CC_HALF_FLOOR} is for anomalous-signal correlation used "
            f"to locate anomalous scatterers, and its own data argue "
            f"that shells well below {_CC_HALF_FLOOR} still improve a "
            f"model.** So this is a prompt and not a verdict. A shell "
            f"below it contributes "
            f"little beyond noise, which inflates R and R-free and makes "
            f"a per-residue real-space statistic, normalised against "
            f"entries at the CLAIMED resolution, read the model as "
            f"fitting worse than its peers."),
        fix=(
            f"This is a reason to ask, not a verdict. Paired refinement "
            f"settles the particular case: refine at two limits and "
            f"compare the fit over the reflections common to both. This "
            f"check recommends no number, because whether a weak shell is "
            f"worth keeping depends on what the model is for."),
        where="data collection statistics")]


@check("data.resolution_supported", requires=("mtz",))
def resolution_supported(ctx: Context) -> list[Finding]:
    """Does the data support the resolution limit it is cut at?

    `data.resolution` compares the model header against the reflection
    file and reports them consistent when they agree, which is a statement
    about two numbers and not about the measurements behind them. This
    check reads the reflection file as a signal profile, which a depositor
    deciding what to do about a poor agreement statistic needs. On one
    measured structure the outermost shell holds a small fraction of the
    reflections of each inner shell at a mean I/sigma below 1, and the
    same structure has a high R-free and many residues flagged as
    real-space outliers. Whether the first explains the second is a
    hypothesis this check does not test.

    What it measures, in order. CC-half per shell where the file states
    it, in `_reflns_shell.pdbx_CC_half`, because that is the criterion
    most datasets are cut on. Where none is stated and the reflection
    file's Friedel mates allow it, the correlation of I(+) with I(-),
    reported as a Friedel-mate intensity correlation. It is not a CC-half
    and takes no part in the resolution decision. Otherwise, mean I/sigma
    in shells of equal reciprocal-space volume, with the shell where it
    falls below the conventional floor. The finding says which was used.

    CC-half comes first because a cut well past the point where I/sigma
    reaches 2 is what a CC-half cut looks like, so I/sigma alone cannot
    tell a sound cutoff from a careless one. A worked entry with a mean
    I/sigma below 1 in its outermost shell and a CC-half above 0.5 there
    shows the second answering the question.

    Not established, in either branch: where the cutoff should be.
    CC-half above the working limit says the shell carries information,
    not that the limit is optimal. CC-half below it, and a weak I/sigma
    trend with no CC-half supplied, are reasons to ask rather than
    verdicts. Paired refinement settles a particular case and is the
    depositor's judgement, because it depends on what the model is for.
    This check recommends no number.

    On a file with no intensities: NO VERDICT. Amplitudes are derived and
    the conversion is non-linear at low signal, so the trend is not
    measured from them and the finding says so.
    """
    if ctx.mtz is None:
        return []

    # CC-half first, from the depositor's own data-collection statistics.
    # Where it is stated, it settles what I/sigma cannot.
    cc = _cc_half_shells(ctx)
    if cc:
        out = _from_cc_half(cc)
        # "Supported" is a statement about the stated cutoff, so the
        # table it is read from has to reach that cutoff. A table that
        # stops more than 0.05 A short of the header's limit is reported
        # in a WARNING beside the verdict, which then describes the
        # outermost tabulated shell only.
        #
        # The comparison is against the header, not the file. The archive
        # asks for all measured data, so a reflection file routinely
        # reaches past the refinement limit. Measured over the 54 entries
        # of `bench/cohort_files` stating a per-shell CC-half, comparing
        # against the finer of header and file fires on 6, of which 5 are
        # files extending beyond a header the table matches exactly,
        # while comparing against the header fires on 1, `7XIO`, whose
        # table stops at 2.75 A against a stated 2.64 A. SILENT where the
        # header states no limit: there is then no stated cutoff for a
        # table to fall short of, and `data.resolution` reports the
        # absent header itself.
        _limit = (float(ctx.st.resolution)
                  if ctx.st is not None and ctx.st.resolution else None)
        if _limit and cc[-1]["d_high"] > _limit + 0.05:
            out.append(Finding(
                "data.resolution_supported", WARNING,
                f"the stated CC-half table stops at "
                f"{cc[-1]['d_high']:.2f} A and does not reach the "
                f"{_limit:.2f} A limit it was read against",
                evidence=(f"`_reflns_shell` carries {len(cc)} shell(s), "
                          f"the highest-resolution of them at "
                          f"{cc[-1]['d_high']:.2f} A. The verdict above "
                          f"therefore describes the outermost TABULATED "
                          f"shell and says nothing about the "
                          f"{cc[-1]['d_high'] - _limit:.2f} A between "
                          f"there and the limit in use."),
                fix="State the shell table to the resolution limit the "
                    "refinement used, so the outermost shell is the one "
                    "the cutoff was decided at."))
        return out

    # No stated CC-half. Before the I/sigma trend, a half-set
    # correlation is measured from the reflection file's own Friedel
    # mates where the file carries them.
    #
    # A depositor who supplies only a merged file leaves CC-half
    # unmeasurable by the usual route, and the structure then carries no
    # data-quality statistic at all. `I(+)` and `I(-)` are each merged
    # from their own observations, so they form two half-sets whenever
    # the anomalous signal is negligible, which is tested rather than
    # assumed.
    #
    # The result is not a CC-half and not a bound on one. On constructed
    # observations with error correlated between mates, this route gives
    # 0.9998 where 50 random half splits of the same data give 0.167 to
    # 0.214, so it can exceed a random-halves CC-half. It is therefore
    # reported as a Friedel-mate intensity correlation and is not passed
    # to the resolution decision, which is calibrated on a random-halves
    # quantity.
    if getattr(ctx, "sf_path", ""):
        from ..data.unmerged import cc_half_from_friedel
        fr = cc_half_from_friedel(ctx.sf_path)
        if fr.get("state") == "MEASURED" and fr.get("shells"):
            # `_from_cc_half` is not used here: it applies the CC-half
            # threshold and the CC* conversion, both calibrated on a
            # random-halves quantity, which this is not.
            out = []
            flagged = fr.get("n_shells_with_anomalous_signal") or 0
            out.append(Finding(
                "data.resolution_supported", INFO,
                f"No CC-half was stated. A FRIEDEL-MATE INTENSITY "
                f"CORRELATION was computed instead, I(+) against I(-): "
                f"overall {fr['overall_cc_half']} over "
                f"{len(fr['shells'])} shell(s). **This is not a "
                f"CC-half** and the resolution decision does not use "
                f"it.",
                evidence=(
                    f"{fr['what_this_is']} It is reported so the file "
                    f"carries some data-quality figure, and it is NOT a "
                    f"bound on a random-halves CC-half in either "
                    f"direction: {fr.get('bound_retracted', '')}"),
                fix=("Supply the unmerged observations or the scaling "
                     "log for a true split-half correlation, or state "
                     "`_reflns_shell.pdbx_CC_half` from the value the "
                     "processing produced."),
                where=ctx.model_path))
            if flagged:
                out.append(Finding(
                    "data.resolution_supported", INFO,
                    f"{flagged} of {len(fr['shells'])} shell(s) carry an "
                    f"anomalous difference above the "
                    f"{fr['noise_expectation_dI_over_sigma']} expected "
                    f"from error alone",
                    evidence=("In those shells the correlation is "
                              "depressed by real signal rather than by "
                              "data quality, so the figure understates "
                              "them by more than elsewhere."),
                    where=ctx.model_path))
            return out

    cols = _intensity_columns(ctx.mtz)
    if cols is None:
        return [Finding(
            "data.resolution_supported", INFO,
            "the signal-to-noise trend was NOT measured: this file carries "
            "no intensity columns",
            measured=False,
            evidence=f"columns are {[c.label for c in ctx.mtz.columns]}. "
                     f"Amplitudes are derived and the conversion is "
                     f"non-linear at low signal, which is the regime this "
                     f"check is about, so they are not used.",
            fix="Supply the merged intensities if the resolution cutoff is "
                "to be checked against the measurements.")]
    try:
        import numpy as np
        d = ctx.mtz.make_d_array()
        ic, sc = cols
        inten = ctx.mtz.column_with_label(ic).array
        sigma = ctx.mtz.column_with_label(sc).array
        ok = np.isfinite(inten) & np.isfinite(sigma) & (sigma > 0)
        if ok.sum() < 200:
            return [Finding(
                "data.resolution_supported", INFO,
                f"the signal-to-noise trend was NOT measured: only "
                f"{int(ok.sum())} reflection(s) carry a usable intensity "
                f"and sigma",
                measured=False,
                evidence="a shell-by-shell trend over fewer than 200 "
                         "usable reflections would describe the shells "
                         "rather than the data.",
                fix="")]
        ratio = inten[ok] / sigma[ok]
        dd = d[ok]
        # Shells of equal volume in reciprocal space, which means edges
        # equally spaced in 1/d**3 across the measured range, so that
        # each shell holds a comparable count and the trend is not an
        # artefact of binning. Equal-population shells, which quantiles
        # of the same quantity would give, place their edges where the
        # reflections are, so a shell's resolution range would depend on
        # completeness and the boundary this finding names would move
        # with it.
        inv3 = 1.0 / dd ** 3
        edges = np.linspace(inv3.min(), inv3.max(), _SIGNAL_SHELLS + 1)
        shells = []
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            # Half-open, except the last, so a reflection on an interior
            # edge is counted once rather than in both neighbours.
            sel = ((inv3 >= lo) & (inv3 < hi) if i < _SIGNAL_SHELLS - 1
                   else (inv3 >= lo) & (inv3 <= hi))
            if sel.sum() == 0:
                continue
            shells.append({
                "d_high": round(float(dd[sel].min()), 3),
                "d_low": round(float(dd[sel].max()), 3),
                # The shell's own limits, from the bin edges rather than
                # from the extremes of what landed in it. With a sparse
                # shell the two differ, and the observed extremes would
                # understate the range the mean is read over.
                "d_edge_low": round(float(lo ** (-1.0 / 3.0)), 3),
                "d_edge_high": round(float(hi ** (-1.0 / 3.0)), 3),
                "n": int(sel.sum()),
                "mean_i_over_sigma": round(float(ratio[sel].mean()), 2),
                "fraction_below_2": round(
                    float((ratio[sel] < 2).mean()), 3)})
    except Exception as e:                                  # noqa: BLE001
        return [Finding(
            "data.resolution_supported", INFO,
            "the signal-to-noise trend could not be measured",
            measured=False,
            evidence=f"{type(e).__name__}: {e}"[:200],
            fix="")]

    if not shells:
        return [Finding(
            "data.resolution_supported", INFO,
            "the signal-to-noise trend was NOT measured: no shell of the "
            "measured range held a reflection",
            measured=False,
            evidence="this is not a clean result. Nothing was compared, so "
                     "nothing was established about the resolution limit.",
            fix="")]
    outer = shells[-1]
    weak = [sh for sh in shells
            if sh["mean_i_over_sigma"] < _SIGNAL_FLOOR]
    # The count is printed with the mean. An equal-volume shell holds
    # whatever completeness left in it, so a mean over a handful of
    # reflections is shown as such.
    table = "; ".join(
        f"{sh['d_low']:.2f}-{sh['d_high']:.2f} A: I/sigma "
        f"{sh['mean_i_over_sigma']} (n={sh['n']})" for sh in shells[-4:])
    #: A shell thinner than this is reported as a count and not read as a
    #: trend: with equal-volume binning the outermost shell is the one
    #: completeness empties first.
    sparse = [sh for sh in shells if sh["n"] < _SHELL_MIN_N]

    if not weak:
        return [Finding(
            "data.resolution_supported", INFO,
            f"every shell carries signal: the outermost, "
            f"{outer['d_low']:.2f}-{outer['d_high']:.2f} A, has mean "
            f"I/sigma {outer['mean_i_over_sigma']}",
            evidence=f"{len(shells)} shells of equal reciprocal-space "
                     f"volume. Outer shells: {table}."
                     + (f" {len(sparse)} shell(s) hold fewer than "
                        f"{_SHELL_MIN_N} reflections and their means "
                        f"describe those reflections rather than a trend."
                        if sparse else ""),
            fix="")]

    first_weak = weak[0]
    return [Finding(
        "data.resolution_supported", UPSTREAM,
        f"mean I/sigma falls below "
        f"{_SIGNAL_FLOOR} at about {first_weak['d_low']:.2f} A and is "
        f"{outer['mean_i_over_sigma']} in the outermost shell, which is cut "
        f"at {outer['d_high']:.2f} A",
        evidence=(
            f"{len(weak)} of {len(shells)} shells of equal "
            f"reciprocal-space volume have mean I/sigma below "
            f"{_SIGNAL_FLOOR}, and {outer['fraction_below_2']:.0%} of "
            f"reflections in the outermost shell are individually below it. "
            f"Outer shells: {table}. Refining against shells with no signal "
            f"inflates R and R-free, and a per-residue real-space statistic "
            f"normalised against entries at the CLAIMED resolution reads "
            f"the model as fitting worse than its peers. "
            f"WHAT THIS DOES NOT ESTABLISH: that the cutoff is wrong. A "
            f"dataset cut where I/sigma is well below {_SIGNAL_FLOOR} is "
            f"ordinary when the limit was decided on CC-half, which is a "
            f"property of the unmerged observations and is not in this "
            f"file, and no `_reflns_shell.pdbx_CC_half` was supplied "
            f"with this model either. Read this as the trend, not as a "
            f"verdict."
            + (f" {len(sparse)} shell(s) hold fewer than "
               f"{_SHELL_MIN_N} reflections, so their means describe "
               f"those reflections rather than a trend."
               if sparse else "")),
        fix=(
            f"SUPPLY CC-half. It is the criterion most datasets are cut "
            f"on, it answers this directly, and `_reflns.pdbx_CC_half` "
            f"with a `_reflns_shell` table is deposition annotation the "
            f"archive asks for in any case. It is in the scaling log: "
            f"CC(1/2) in an AIMLESS table, CC1/2 in an XDS CORRECT.LP. "
            f"If the limit was decided on CC-half, this trend is expected "
            f"and no action follows from it. Failing that, paired "
            f"refinement settles the particular case: refine at two "
            f"limits and compare the fit over the reflections common to "
            f"both. This check recommends no number, because whether a "
            f"weak shell is worth keeping depends on what the model is "
            f"for, and because I/sigma is not the criterion most datasets "
            f"are cut on."),
        where="reflection file")]


@check("data.resolution", requires=("mtz",))
def resolution(ctx: Context) -> list[Finding]:
    if ctx.st is None or ctx.mtz is None:
        return []
    d_res = ctx.mtz.resolution_high()
    m_res = ctx.st.resolution
    # A non-finite resolution is not a resolution, so it is reported as
    # not compared and never as consistent.
    if d_res is None or not math.isfinite(d_res):
        return [Finding(
            "data.resolution", WARNING,
            "the reflection file's high-resolution limit could not be "
            "determined, so it was NOT compared with the model header",
            evidence=f"resolution_high() returned {d_res!r}",
            fix="Check the reflection file has usable cell and index data.")]
    # The two directions are different facts and only one is a defect,
    # so they are tested separately and not as
    # `abs(m_res - d_res) > 0.05`. Measured over the 174 paired entries
    # in the released cohort, all 18 differences beyond 0.05 A are in the
    # same direction: the reflection file extends beyond the refinement
    # limit, and 0 stop short. Examples: 1L7N header 1.80 against data
    # 1.69, 1XDL 3.00 against 2.50, 1BO5 3.20 against 3.00.
    #
    # A file that carries all measured data while refinement used a
    # subset is what the archive asks for, and there the header is
    # correct, so that direction is INFO.
    #
    # A file that stops short of the limit the header claims is a real
    # inconsistency: the refinement cannot have used data the
    # deposition does not contain.
    if m_res and d_res > m_res + 0.05:
        return [Finding(
            "data.resolution", WARNING,
            "the reflection file does not reach the resolution the model "
            "header claims was used",
            evidence=f"model header {m_res:.2f} A, the deposited data "
                     f"reaches only {d_res:.2f} A",
            fix="Deposit the reflection file the refinement actually used, "
                "or correct the header and Table 1 to the limit the data "
                "supports. A refinement cannot have used data the "
                "deposition does not carry.")]
    if m_res and d_res < m_res - 0.05:
        return [Finding(
            "data.resolution", INFO,
            "the reflection file extends beyond the refinement limit, "
            "which is what the archive asks for",
            evidence=f"model header {m_res:.2f} A, data to {d_res:.2f} A. "
                     f"The header reflects the data used in refinement and "
                     f"the file carries all measured data.",
            fix="Nothing to do, unless the header is wrong about what the "
                "refinement used. Depositing the full measured range is "
                "correct.")]
    if not m_res:
        # Nothing was compared, so "consistent" is not reported. The
        # finding gives what the data says, and that the model header
        # states no resolution to compare it against.
        return [Finding(
            "data.resolution", INFO,
            f"data resolution {d_res:.2f} A; the model header states no "
            f"resolution, so the two were NOT compared",
            evidence="_refine.ls_d_res_high is absent or zero in the model.",
            fix="State the resolution in the model header so it can be "
                "checked against the data and against Table 1.")]
    return [Finding("data.resolution", INFO,
                    f"resolution {d_res:.2f} A, consistent between model and data")]


# ------------------------------------------------------------ completeness

#: This package's own target for completeness, overall and in the
#: outermost shell. A caller overrides it with
#: `Context.standards["completeness_target_percent"]`, and the finding
#: states the figure it applied, so that a reader can tell which standard
#: produced a verdict.
#:
#: It is a target and not a BLOCKER. Measured over 200 archive entries, a
#: 99 per cent floor is above the stated overall completeness for
#: 50.0 per cent of the 182 that state one, and above the stated
#: outermost-shell figure for 58.1 per cent of the 148 that state one,
#: because 99 is the archive's median. The check therefore reports at
#: UPSTREAM, which by design does not enter the file verdict, and its
#: output is the resolution limit at which the target is met.
COMPLETENESS_TARGET_PCT = 99.0

#: The journal figures, a different claim from the target above. They are
#: reported alongside it and are not merged with it.
#:
#: Source: the footnote on Acta Crystallographica Section F's Evaluation
#: criteria page, under Table 3, which reads: "If completeness <93% or
#: completeness in outer shell <70%, please provide an explanation [as a
#: footnote here]." It is not in Notes for Authors, which carries no
#: Table 3 and no completeness figure, and it asks for an explanation
#: rather than requiring one.
#:
#: The footnote applies to the processing figure. Table 3 is the "Data
#: collection and processing" table, so its Completeness column is the
#: depositor's own processing statistic, which is what
#: `_reflns.percent_possible_obs` carries. It is not the figure computed
#: here from the reflections under the archive's convention, and the two
#: differ: on one worked example the processing figure is 100.0 (100.0)
#: where the archive-convention count reads 99.9, and on a file carrying
#: only intensities they can differ by more than ten points.
#:
#: Measured over `bench/cohort_files`, the condition fires on the stated
#: overall figure for 13 of 157 released entries, 8.3 per cent, a rate
#: consistent with a disclosure requirement. Applied to the computed
#: figure it would fire far more often and would report a different
#: quantity from the one the journal asks about.
#:
#: Acta Section D, Notes for Authors, gives the same two as achievable
#: for the highest resolution shell with synchrotron data.
ACTA_OVERALL_TRIGGER_PCT = 93.0
ACTA_OUTER_SHELL_TRIGGER_PCT = 70.0

#: Shells of equal reciprocal-space volume, as `resolution_supported`
#: uses, so a statement about resolution does not depend on where the
#: reflections happen to be.
COMPLETENESS_SHELLS = 10


#: The archive counts a reflection as measured only where its intensity
#: is positive, and generates its expected set from infinity rather than
#: from the file's own low-resolution limit. The two rules reproduce
#: `DataCompleteness` exactly, to its printed precision, on two reports
#: of one structure at two stated limits, with no fitted parameter.
#:
#: The rule acts on the numerator and not on the denominator: the archive
#: validated one crystal at one stated limit twice, as amplitudes and as
#: intensities, giving two different DataCompleteness figures over an
#: identical denominator.
#:
#: On that structure's amplitude deposit no row is non-positive, and the
#: archive-compatible numerator is every usable row, which reproduces
#: the amplitude figure exactly. `_completeness_shells` applies the
#: positive filter to
#: whichever numerator column is selected, and records which it was.
ARCHIVE_COUNTS_POSITIVE_INTENSITIES_ONLY = True


def _completeness_shells(mtz, n_shells: int, archive_rule: bool = True,
                         d_min: float | None = None):
    """Observed against predicted unique reflections, per shell.

    The expected count is generated from the cell and space group rather
    than estimated from the inner shells, because such an estimate assumes
    the inner shells are complete, which is the quantity being measured.

    `archive_rule` selects the numerator. With it, a value must be
    positive to count, which is what the wwPDB's `DataCompleteness`
    does. Without it, every usable row counts, which is the figure a
    depositor's own processing usually quotes. The caller reports both,
    because both definitions are legitimate.
    """
    cell, sg = mtz.cell, mtz.spacegroup
    if cell is None or sg is None:
        return None
    # The numerator follows the archive's choice. `_completeness_columns`
    # prefers amplitudes where a file carries them, which is what the
    # archive's own `DataCompleteness` tracks, and falls back to
    # intensities for an intensity-only deposit, where the
    # positive-intensity rule applies.
    sel = _completeness_columns(mtz)
    cols = (sel[0], sel[1]) if sel else None
    numerator_kind = sel[2] if sel else None
    try:
        # The stated limit, not the file's highest reflection. The
        # archive computes against the limit the deposition declares. On
        # a worked entry the stated limit and the reflection file's
        # highest index differ in the fourth decimal place, and the
        # second misses the report's figure by 0.02. The difference is a
        # few reflections, and they decide whether the archive's figure
        # is reproduced.
        d_high = (float(d_min) if d_min is not None
                  else mtz.resolution_high())
        d_low = mtz.resolution_low()
        hkl = [tuple(int(x) for x in r) for r in mtz.make_miller_array()]
        # From infinity, not from the file's own low-resolution limit.
        # The archive's denominator includes the lowest-resolution
        # indices, which are routinely unmeasured behind the beamstop.
        # On the worked entry that is 5 reflections, and it is part of
        # the definition.
        full = [tuple(int(x) for x in r)
                for r in gemmi.make_miller_array(cell, sg, d_high, 0.0)]
    except Exception:                                      # noqa: BLE001
        return None
    if not hkl or not full:
        return None

    # The selector returns labels, not column objects, so the columns
    # are fetched by label.
    #
    # "Every usable row" applies a usability test: a row counts when its
    # value and its sigma are finite and the sigma is positive, so a row
    # carrying no value is not an observation. Measured over the 173
    # paired entries of `bench/cohort_files` whose predicted set can be
    # generated: 85 carry non-finite values in the numerator column,
    # 240246 rows in total, and on `2ASN` a count without the test reads
    # 99.80 per cent against the depositor's own stated 73.2 and the
    # archive-rule count's 73.89. On `7ZFV` it reads 100.21 per cent,
    # which no completeness can be. Over those 85 entries the mean
    # distance from the depositor's own stated processing figure is 1.179
    # points for the archive rule and 2.706 for the count without the
    # test.
    keep = [True] * len(hkl)
    if cols is not None:
        try:
            _val = list(mtz.column_with_label(cols[0]).array)
            _sig = list(mtz.column_with_label(cols[1]).array)
            keep = [math.isfinite(v) and math.isfinite(s) and s > 0
                    for v, s in zip(_val, _sig)]
        except Exception:                                  # noqa: BLE001
            keep = [True] * len(hkl)
    # The kind is the one the selector states, not inferred from a
    # column having been found.
    is_intensity = numerator_kind == "intensity"
    # The positive filter applies to either numerator, because a
    # non-positive or non-finite value is not an observation whichever
    # quantity it is written as.
    #
    # An amplitude deposit can carry non-positive rows. Over the 17
    # entries of `bench/cohort_files` carrying both quantities, the
    # positive-amplitude count matches each entry's own
    # `DataCompleteness` for 13 and every-usable-row for 4, at a mean
    # absolute error of 0.803 against 2.769. On `1ZZM` the two read
    # 99.23 and 100.00 against a report of 99.16.
    if archive_rule and cols is not None:
        try:
            val = list(mtz.column_with_label(cols[0]).array)
            sig = list(mtz.column_with_label(cols[1]).array)
            keep = [math.isfinite(v) and math.isfinite(sg_)
                    and sg_ > 0 and v > 0
                    for v, sg_ in zip(val, sig)]
        except Exception:                                  # noqa: BLE001
            keep = [True] * len(hkl)
            is_intensity = False

    d_obs = [cell.calculate_d(h) for h in hkl]
    d_exp = [cell.calculate_d(h) for h in full]
    lo3, hi3 = d_low ** -3, d_high ** -3
    edges = [((lo3 + (hi3 - lo3) * i / n_shells) ** (-1 / 3))
             for i in range(n_shells + 1)]

    rows = []
    for i in range(n_shells):
        lo, hi = edges[i], edges[i + 1]
        n_obs = sum(1 for d, k in zip(d_obs, keep) if k and hi < d <= lo)
        n_exp = sum(1 for d in d_exp if hi < d <= lo)
        rows.append({"shell": i + 1, "d_low": round(lo, 3),
                     "d_high": round(hi, 3),
                     "observed": n_obs, "expected": n_exp,
                     "percent": (round(100 * n_obs / n_exp, 1)
                                 if n_exp else None)})
    # The totals are not the sum over shells. The shells span d_low to
    # d_high and the expected set is generated from infinity, so every
    # index between infinity and d_low falls outside every shell:
    # measured on one fixture, the shell sum is 23325 against 23362
    # generated. The totals are therefore counted over the whole range,
    # and the shells serve to report the trend.
    total_exp = len(d_exp)
    total_obs = sum(1 for d, k in zip(d_obs, keep) if k and d >= d_high)
    return {"shells": rows,
            "total_observed": total_obs,
            "total_expected": total_exp,
            "overall_percent": (round(100 * total_obs / total_exp, 2)
                                if total_exp else None),
            "archive_rule_applied": bool(archive_rule and cols is not None),
            "data_is_intensity": is_intensity,
            # Which numerator was used.
            "numerator_kind": numerator_kind,
            "numerator_column": cols[0] if cols else None,
            # Whether the other quantity was also present, so that the
            # report can say a choice was made between two.
            "has_intensities": _intensity_columns(mtz) is not None,
            "has_amplitudes": _amplitude_columns(mtz) is not None,
            "rows_dropped_as_non_positive":
                sum(1 for k in keep if not k)}


def _limit_reaching(rows, target_pct: float):
    """The highest-resolution shell edge at which both figures reach
    `target_pct`, or None.

    The question is how little has to be given up, so the shells are
    walked inwards from the stated limit. The first edge is returned at
    which the completeness of all shells out to it, and of the shell
    that ends at it, both meet the target.
    """
    for i in range(len(rows) - 1, -1, -1):
        keep = rows[: i + 1]
        e = sum(r["expected"] for r in keep)
        o = sum(r["observed"] for r in keep)
        if not e or rows[i]["percent"] is None:
            continue
        overall = 100 * o / e
        if overall >= target_pct and rows[i]["percent"] >= target_pct:
            return {"limit_A": rows[i]["d_high"],
                    "overall_percent": round(overall, 1),
                    "outer_shell_percent": rows[i]["percent"],
                    "reflections_kept": o}
    return None


@check("data.completeness", requires=("mtz",))
def completeness(ctx: Context) -> list[Finding]:
    """Is the data complete to the limit the deposition states?

    `data.resolution_supported` reads the reflection file as a signal
    profile and asks whether the outer shells carry information. This
    check asks whether they carry reflections. The two come apart: a
    shell can have respectable mean I/sigma over a tenth of the
    reflections it should contain, and a limit stated there describes
    where a few hundred measurements sit rather than how far the data
    extends.

    Completeness is the form of the resolution question that a deposited
    file can answer. Mean I/sigma below the conventional floor in an
    outer shell is ordinary and defensible, and the literature argues
    against cutting on it. CC-half is the statistic the field is written
    around and it needs unmerged observations, which a deposition does
    not contain. Completeness is computable from the deposited file
    alone, and its remedy is to restate a limit rather than to reprocess.

    What it reports. Overall and outermost-shell completeness against the
    count the cell and space group predict, the target it applied, and
    where either figure is below that target, the resolution at which
    both reach it. The depositor adopts that limit or declines it. The
    journal explanation triggers are reported in the same finding as a
    separate and weaker claim, because they are what a journal referee
    will cite and they are not this package's own target.

    Not established: that the limit should be moved. Whether a model is
    better refined against more data or less is settled by paired
    refinement on the case in hand, which depends on what the model is
    for and is the depositor's judgement. Nor is a figure stated
    elsewhere in the file confirmed: this one is computed from the
    reflections, not read from `_reflns.percent_possible_obs`.

    At or above the target: INFO, with the figures, so that a reader can
    see the check ran and what it found.
    """
    if ctx.mtz is None:
        return []

    target = float(ctx.standards.get("completeness_target_percent",
                                     COMPLETENESS_TARGET_PCT))
    overridden = ("completeness_target_percent" in ctx.standards
                  and target != COMPLETENESS_TARGET_PCT)

    # The limit the deposition states, where the model is available.
    stated = None
    if ctx.cif is not None:
        for item in ("_refine.ls_d_res_high",
                     "_reflns.d_resolution_high"):
            try:
                v = ctx.cif.value(item)
            except Exception:                              # noqa: BLE001
                v = None
            if v:
                try:
                    stated = float(v)
                    break
                except (TypeError, ValueError):
                    pass
    arch = _completeness_shells(ctx.mtz, COMPLETENESS_SHELLS,
                                archive_rule=True, d_min=stated)
    own = _completeness_shells(ctx.mtz, COMPLETENESS_SHELLS,
                               archive_rule=False, d_min=stated)
    rows = (arch or {}).get("shells")
    if not rows and stated is not None and not (stated > 0):
        # The cause is the stated limit, not the reflection file.
        # `gemmi.make_miller_array` returns an empty array for a d_min at
        # or below zero rather than raising, with the cell and space
        # group both present and usable. This case is reported apart
        # from the cell-and-symmetry case below, and its fix names the
        # model header.
        return [Finding(
            "data.completeness", INFO,
            f"completeness was NOT measured: the model states a "
            f"resolution limit of {stated}, which no reflection can "
            f"satisfy",
            measured=False,
            evidence=(f"the predicted set is generated from the cell and "
                      f"space group out to the stated limit, and both "
                      f"are present here: cell "
                      f"{'present' if ctx.mtz.cell is not None else 'absent'}"
                      f", space group "
                      f"{(ctx.mtz.spacegroup.hm if ctx.mtz.spacegroup else None)!r}"
                      f". A limit at or below zero generates no indices, "
                      f"so nothing could be counted against them."),
            fix="Correct `_refine.ls_d_res_high` in the model header to "
                "the resolution the refinement used.")]
    if not rows:
        return [Finding(
            "data.completeness", INFO,
            "completeness was NOT measured: the predicted reflection set "
            "could not be generated from this file",
            measured=False,
            evidence=("the expected count per shell is generated from the "
                      "unit cell and space group, and one of them is "
                      "absent or unusable here. An observed count alone "
                      "is not a completeness, so none is reported rather "
                      "than estimating the expectation from the inner "
                      "shells, which would assume what is being "
                      "measured."),
            fix="supply a reflection file carrying its cell and symmetry")]

    total_o = arch["total_observed"]
    total_e = arch["total_expected"]
    outer = rows[-1]
    if not total_e or outer["percent"] is None:
        return [Finding(
            "data.completeness", INFO,
            "completeness was NOT measured: no reflection was predicted "
            "in the stated resolution range",
            measured=False,
            evidence=f"{total_o} observed, {total_e} predicted over "
                     f"{COMPLETENESS_SHELLS} shells")]

    overall = round(100 * total_o / total_e, 1)
    # The other legitimate definition is reported beside it. A
    # depositor's own processing usually quotes every usable row, and
    # the archive counts only positive values. With both stated, a
    # reader does not compare two figures that are different quantities.
    own_rows = (own or {}).get("shells") or []
    own_overall = (own or {}).get("overall_percent")
    own_overall = round(own_overall, 1) if own_overall is not None else None
    dropped = arch.get("rows_dropped_as_non_positive", 0)
    limit_note = (
        f"computed to the limit the deposition states, {stated} A"
        if stated is not None else
        f"computed to this reflection file's own highest index, "
        f"{ctx.mtz.resolution_high():.4f} A, because no stated limit "
        f"was available. The archive uses the DECLARED limit, and the "
        f"two differ by a few reflections")
    # The sentence names the numerator that was used. A file carrying
    # both quantities is counted on its amplitudes, so a fixed word
    # "intensity" would misdescribe the measurement.
    _kind = arch.get("numerator_kind") or "intensity"
    _col = arch.get("numerator_column")
    _which = (f"its {_kind} is POSITIVE"
              + (f" (column {_col})" if _col else ""))
    _both = ("This file carries both intensities and amplitudes, and the "
             "archive follows the amplitudes: measured over the 17 entries "
             "of the benchmark cohort carrying both, the positive-amplitude "
             "count matches each entry's own DataCompleteness for 13 and "
             "every usable row for 4. "
             if _kind == "amplitude" and arch.get("has_intensities") else "")
    definition = (
        f"COUNTED THE ARCHIVE'S WAY: a reflection counts where "
        f"{_which}, and the expected set is generated from "
        f"infinity to the stated limit. {_both}This reproduces the wwPDB's "
        f"DataCompleteness. {dropped} row(s) were dropped as "
        f"non-positive. Counting every usable row instead gives "
        f"{own_overall} per cent overall, which is the figure a "
        f"depositor's own processing usually quotes. The two are "
        f"different quantities and the archive's carries the verdict. "
        f"It is {limit_note}."
        if arch.get("archive_rule_applied") else
        f"THE ARCHIVE'S RULE WAS NOT APPLIED and the figures above are "
        f"an UPPER BOUND: no observation column was recognised in this "
        f"file, so every predicted index that appears counts whatever it "
        f"carries. The columns are "
        f"{sorted(c.label for c in ctx.mtz.columns)}. Reached by 4 of the "
        f"173 paired entries of the benchmark cohort, all of them files "
        f"whose only observations are anomalous pairs or an amplitude "
        f"with no sigma: on `6DLS` 1065 of 11043 rows carry no usable "
        f"positive intensity and the count still reads 100.0 per cent, "
        f"and on `9QOL` 2876 of 43248 do. It is {limit_note}.")
    applied = (f"the target applied is {target} per cent"
               + (" (supplied by the caller, overriding the package "
                  f"default of {COMPLETENESS_TARGET_PCT})" if overridden
                  else " (the package default)"))
    acta = []
    if overall < ACTA_OVERALL_TRIGGER_PCT:
        acta.append(f"overall completeness is below the "
                    f"{ACTA_OVERALL_TRIGGER_PCT} per cent figure")
    if outer["percent"] < ACTA_OUTER_SHELL_TRIGGER_PCT:
        acta.append(f"outermost-shell completeness is below the "
                    f"{ACTA_OUTER_SHELL_TRIGGER_PCT} per cent figure")
    acta_note = (
        "Acta Crystallographica Section F, Evaluation criteria, the "
        "footnote to Table 3, asks for a written explanation in the data "
        f"table where overall completeness is below "
        f"{ACTA_OVERALL_TRIGGER_PCT} per cent or outermost-shell "
        f"completeness is below {ACTA_OUTER_SHELL_TRIGGER_PCT} per cent. "
        + ("Measured against the figures computed here: "
           + "; and ".join(acta) + "." if acta
           else "Neither applies to the figures computed here.")
        + " TWO CAVEATS ON THAT READING. Table 3 is the data collection "
          "and processing table, so the figure its footnote applies to is "
          "the processing completeness the depositor states, usually "
          "`_reflns.percent_possible_obs`, and not the figure computed "
          "here from the reflections; the two can differ by more than ten "
          "points. And it asks for an explanation rather than requiring "
          "one. Read this as a pointer to check the stated figure against "
          "the journal's threshold, not as a verdict on either.")
    shells = "; ".join(
        f"{r['d_low']:.2f}-{r['d_high']:.2f} A: {r['observed']} of "
        f"{r['expected']} ({r['percent']}%)" for r in rows[-4:])

    if overall >= target and outer["percent"] >= target:
        return [Finding(
            "data.completeness", INFO,
            f"completeness is {overall} per cent overall and "
            f"{outer['percent']} per cent in the outermost shell, both at "
            f"or above the target",
            evidence=f"{applied}. {definition} Outer shells: "
                     f"{shells}. {acta_note}",
            basis=(f"observed against the unique reflections the cell and "
                   f"space group predict, in {COMPLETENESS_SHELLS} shells "
                   f"of equal reciprocal-space volume"))]

    reach = _limit_reaching(rows, target)
    if reach:
        given_up = total_o - reach["reflections_kept"]
        fix = (f"restating the limit at about {reach['limit_A']:.2f} A "
               f"would give {reach['overall_percent']} per cent overall "
               f"and {reach['outer_shell_percent']} per cent in the "
               f"outermost shell, giving up {given_up} of {total_o} "
               f"reflections, most of which are the ones that were not "
               f"measured. Whether to do so is the depositor's decision: "
               f"settle it by paired refinement on this model rather "
               f"than on either figure alone.")
    else:
        fix = (f"no limit within the data reaches {target} per cent in "
               f"both figures, so the target cannot be met by restating "
               f"the limit and the shortfall is in the collection rather "
               f"than in the cut. The shell table above is what a data "
               f"table should report.")

    return [Finding(
        "data.completeness", UPSTREAM,
        f"completeness is {overall} per cent overall and "
        f"{outer['percent']} per cent in the outermost shell "
        f"({outer['observed']} of {outer['expected']} reflections), below "
        f"the {target} per cent target",
        evidence=f"{applied}. {definition} Outer shells: {shells}. "
                 f"{acta_note} "
                 f"WHAT THIS DOES NOT ESTABLISH: that the limit should be "
                 f"moved. It is computed from the reflections and not "
                 f"read from any completeness the file states.",
        fix=fix,
        basis=(f"observed against the unique reflections the cell and "
               f"space group predict, in {COMPLETENESS_SHELLS} shells of "
               f"equal reciprocal-space volume"))]
