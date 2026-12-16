#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Paired refinement: does the outer data carry information, or noise?

`data.resolution_supported` reports whether the outer shells of a dataset
carry signal and recommends no cutoff: CC-half above the working limit
supports the cut, while CC-half below it, or a weak I/sigma trend with no
CC-half supplied, is a reason to ask. Paired refinement settles a
particular case and turns that question into a decision.

The protocol (Karplus & Diederichs, 2012, Science 336, 1030-1033,
doi:10.1126/science.1218231): refine the same starting model twice, once
against data truncated at a lower limit and once against the full extent,
then score both refined models over the reflections common to the two
runs.

The criterion has two arms, in the source's words: "Improvement is
indicated by drops in Rfree OR increases in Rwork at the same Rfree
(meaning the model is less overfit)." Both are evaluated. The second
arm's quantity is the gap R-free minus R-work, which depends on both
sets, so both are resampled. The arms can differ: on a measured pair,
extending 2.00 to 1.64 Angstrom left R-free at +0.0002 and raised R-work
by +0.0026, narrowing the gap by 0.0021, which the first arm reads as no
change.

R-free at each arm's own limit is not compared. The two values would be
computed over different reflections, the higher-resolution one over
weaker ones, so the arm refined further would always look worse and the
comparison would measure the reflections rather than the models. Both
models are scored over the common set.

The free set is carried through unchanged. A free set regenerated per arm
would put reflections used in one arm into the other arm's test set, and
the R-free values compared would then carry no meaning. The supplied file
is truncated, no flag column is regenerated, and both arms are asserted
to have been scored over the same number of reflections before anything
is reported.

Scope: the comparison covers the two limits given, for one model under
one protocol. It does not say where to cut.
"""
from __future__ import annotations

import pathlib
import re

import gemmi

from . import refmac

#: The precision REFMAC prints. A difference smaller than this is not
#: observable in the reported figures. It is not the precision of the
#: measurement and it does not decide the verdict: see `free_set_interval`.
PRINT_PRECISION = 0.0001

#: Recorded for reference and never used for the verdict. A fixed bar on a
#: difference in R-free compares the difference against the precision
#: REFMAC prints rather than against the precision of the measurement. On
#: a measured pair the 95 per cent interval on the free set was
#: [-0.0013, +0.0050], width 0.0063, around a point estimate of +0.0018,
#: and the spread across calculated-amplitude definitions (0.00075 to
#: 0.00183) contained 0.001, so the side of the bar a result lands on can
#: depend on the choice of column. The verdict is taken from the interval.
RFREE_BAR = 0.001

#: Calculated-amplitude columns to try, in preference order.
#: `free_set_interval` uses the one that reproduces the R-free REFMAC
#: printed, because that is the quantity being reported, and
#: `overfit_gap_interval` uses the first one present in both arms. `FC`
#: alone carries no bulk-solvent contribution, so its R factor corresponds
#: to no reported quantity. It is a candidate so that its discrepancy is
#: recorded.
FC_CANDIDATES = ("FC_ALL_LS", "FC_ALL", "FC")

#: How closely a definition must reproduce REFMAC's own printed R-free to
#: be usable as the basis of an interval. A definition further off than
#: this is computing a different quantity.
REPRODUCES_WITHIN = 0.002

#: Resamples of the free set, and the seed, so the interval is
#: reproducible from the record.
RESAMPLES = 10000
RESAMPLE_SEED = 20261111

#: How REFMAC states the free-flag value. It prints the value it was told
#: twice, in the summary of its keywords and in the summary of the
#: reflection file. Where the class with that value holds more than half of
#: the reflections it switches to the value 1 and prints the switch. The
#: value it used is the switched one where it switched, and the told one
#: otherwise.
FREE_TOLD_PATTERNS = (
    re.compile(r"Free R exclusion - flag equals:\s*(-?\d+)"),
    re.compile(r"^FreeR flag\s+(-?\d+)\s*$", re.M))
FREE_SWITCH_PATTERN = re.compile(r"Switching to free flag\s*=\s*(-?\d+)")

#: The log `refine.refmac.run` writes beside the map coefficients it
#: writes, in the same directory.
REFMAC_LOG_NAME = "refmac.log"


class FreeFlagUnread(RuntimeError):
    """Which reflections the refinement program held out could not be
    established from its log, so no interval over them is computed."""


def free_flag_used(log) -> dict:
    """The free-flag value REFMAC used, read from its log.

    Returns `value` (the value used), `told` (the value it was told),
    `switched_to` (None where it did not switch) and the lines' source.
    Raises `FreeFlagUnread` where the log is absent, names no value, names
    two different told values, or switches twice to different values.
    """
    p = pathlib.Path(str(log))
    if not p.is_file():
        raise FreeFlagUnread(
            f"no refinement log at {p}, so the free-flag value the program "
            f"used is not known and no reflection can be called free")
    text = p.read_text(errors="replace")
    told = sorted({int(v) for pat in FREE_TOLD_PATTERNS
                   for v in pat.findall(text)})
    switched = sorted({int(v) for v in FREE_SWITCH_PATTERN.findall(text)})
    if len(told) != 1:
        raise FreeFlagUnread(
            f"{p} states {len(told)} free-flag value(s) {told} where one "
            f"is expected (\"Free R exclusion - flag equals\", \"FreeR "
            f"flag\"), so the free set is not established")
    if len(switched) > 1:
        raise FreeFlagUnread(
            f"{p} switches the free flag to {switched}, more than one "
            f"value, so the free set is not established")
    return {"value": switched[0] if switched else told[0],
            "told": told[0],
            "switched_to": switched[0] if switched else None,
            "log": str(p),
            "read_as": ("the value REFMAC switched to" if switched else
                        "the value REFMAC was told and kept")}


def _free_value_of(path, free_flag=None, log=None) -> dict:
    """The free-flag value for one arm: the caller's, or the one the
    refinement that wrote `path` used, read from its log (`log`, or the
    log beside `path`)."""
    if free_flag is not None:
        return {"value": int(free_flag), "read_as": "given by the caller"}
    lg = log if log else pathlib.Path(str(path)).parent / REFMAC_LOG_NAME
    return free_flag_used(lg)


def _free_class_size(path, value: int) -> tuple:
    """(n in the class `value`, n carrying a flag)."""
    import numpy as np

    mtz = gemmi.read_mtz_file(str(path))
    fl_label = _role_label(mtz, path, "FREE", "I")
    fl = np.asarray(mtz.column_with_label(fl_label).array, dtype=float)
    ok = np.isfinite(fl)
    return int((ok & (fl == value)).sum()), int(ok.sum())


def free_flags_of_the_pair(coarse_mtz, fine_mtz, *, free_flag=None,
                           logs=None) -> dict:
    """The one free-flag value both arms were refined with, and the size of
    the class it selects in each.

    Raises `FreeFlagUnread` where either arm's value cannot be read, where
    the two arms name different values, or where the selected class holds
    half of the flagged reflections or more in either arm: a free set is the
    minority by construction, and a class holding most of the data is the
    working set.
    """
    logs = logs or (None, None)
    per = {}
    for name, path, lg in (("coarse", coarse_mtz, logs[0]),
                           ("fine", fine_mtz, logs[1])):
        per[name] = _free_value_of(path, free_flag, lg)
    if per["coarse"]["value"] != per["fine"]["value"]:
        raise FreeFlagUnread(
            f"the two arms were refined with different free-flag values, "
            f"{per['coarse']['value']} and {per['fine']['value']}, so they "
            f"do not share a free set")
    value = per["coarse"]["value"]
    for name, path in (("coarse", coarse_mtz), ("fine", fine_mtz)):
        n_free, n_all = _free_class_size(path, value)
        per[name].update(n_in_class=n_free, n_with_a_flag=n_all)
        if n_all == 0 or 2 * n_free >= n_all:
            raise FreeFlagUnread(
                f"the class with free-flag value {value} holds {n_free} of "
                f"the {n_all} flagged reflections in {path}, which is not a "
                f"minority, so it is not a free set")
    return {"value": value, "coarse": per["coarse"], "fine": per["fine"]}


def _role_label(mtz, path, role: str, mtz_type: str) -> str:
    """The label of one column role in a file REFMAC wrote.

    REFMAC carries the observed amplitude and the free flag through under
    the labels it was given, so a file from the archive's reflection
    mmCIF names the amplitude `FP` and one from a depositor's own MTZ may
    name it `F`. The labels are those `refine.refmac` recognises for the
    role, in its preference order, with the column type required to
    agree. Raises `KeyError` naming the file's columns where none is
    present.
    """
    have = {c.label: c.type for c in mtz.columns}
    for lab in refmac._WANTED[role]:
        if have.get(lab) == mtz_type:
            return lab
    raise KeyError(
        f"{path} carries no {role} column (looked for "
        f"{', '.join(refmac._WANTED[role])} of type {mtz_type}), so an "
        f"R-free cannot be recomputed from it. Columns: {sorted(have)}")


def _free_arrays(path: str, fc_label: str, free_value: int) -> dict:
    """{hkl: (Fo, Fc)} over the free reflections of one scored arm.

    Free reflections are those whose flag has `free_value`, the value the
    refinement program used (`free_flags_of_the_pair`). The observed
    amplitude and the flag are read by role (`_role_label`).
    """
    import numpy as np

    mtz = gemmi.read_mtz_file(str(path))
    have = {c.label for c in mtz.columns}
    fo_label = _role_label(mtz, path, "FP", "F")
    fl_label = _role_label(mtz, path, "FREE", "I")
    if fc_label not in have:
        raise KeyError(
            f"{path} carries no {fc_label} column, so an R-free cannot be "
            f"recomputed from it. Columns: {sorted(have)}")
    h = np.asarray(mtz.make_miller_array(), dtype=int)
    fo = np.asarray(mtz.column_with_label(fo_label).array, dtype=float)
    fc = np.asarray(mtz.column_with_label(fc_label).array, dtype=float)
    fl = np.asarray(mtz.column_with_label(fl_label).array, dtype=float)
    ok = (np.isfinite(fo) & np.isfinite(fc) & np.isfinite(fl)
          & (fl == free_value))
    return {tuple(int(x) for x in h[i]): (float(fo[i]), float(fc[i]))
            for i in np.nonzero(ok)[0]}


def _rfree(fo, fc) -> float:
    """Sum|Fo - Fc| / Sum|Fo| over the reflections given, unscaled."""
    import numpy as np

    denom = float(np.abs(fo).sum())
    if denom == 0.0:
        raise ZeroDivisionError(
            "the free reflections sum to zero amplitude, so no R factor "
            "is defined over them")
    return float(np.abs(fo - fc).sum()) / denom


def overfit_gap_interval(coarse_mtz: str, fine_mtz: str,
                        resamples: int = RESAMPLES,
                        seed: int = RESAMPLE_SEED, *,
                        free_flag: int | None = None,
                        logs: tuple | None = None) -> dict:
    """The second arm of the criterion: is the finer model less overfit?

    The source's words are "increases in Rwork at the same Rfree (meaning
    the model is less overfit)", and the quantity that states that in one
    number is the gap `R_free - R_work`. A narrower gap at unchanged
    R-free is a less overfit model.

    Both sets are resampled, because the gap depends on both: the free
    reflections for R-free and the working reflections for R-work,
    independently because the two sets are disjoint, and with the same
    resampled indices in both arms because the two refinements are paired
    on reflection.

    The calculated amplitudes are the first column of `FC_CANDIDATES`
    present in both arms. When none is present, or the arms share no free
    or no working reflection, no interval is returned and the record
    states the reason.

    The free set is the class with the free-flag value the refinement
    used, read from its log (`free_flags_of_the_pair`), or `free_flag`
    where the caller gives it.
    """
    import numpy as np

    out = {"quantity": "gap = R_free - R_work; reported is "
                       "gap(fine) - gap(coarse)",
           "criterion": (
               "the second arm of Karplus & Diederichs 2012: 'increases "
               "in Rwork at the same Rfree (meaning the model is less "
               "overfit)'. A NARROWER gap is the improvement."),
           "what_is_resampled": (
               "the free reflections and the working reflections, each "
               "with replacement, independently, both arms on the same "
               "resampled indices. The models, the data and the flags "
               "are fixed.")}

    flags = free_flags_of_the_pair(coarse_mtz, fine_mtz,
                                   free_flag=free_flag, logs=logs)
    out["free_flag"] = flags
    chosen = None
    unread = {}
    for lab in FC_CANDIDATES:
        try:
            a = _all_arrays(coarse_mtz, lab, flags["value"])
            b = _all_arrays(fine_mtz, lab, flags["value"])
        except KeyError as exc:
            unread[lab] = str(exc.args[0] if exc.args else exc)
            continue
        chosen = (lab, a, b)
        break
    if chosen is None:
        out["interval"] = None
        out["not_read"] = unread
        out["undecided_because"] = (
            f"no calculated-amplitude column of {FC_CANDIDATES} could be "
            f"read with an observed amplitude and a free flag in both "
            f"arms, so no R factor could be recomputed; the reason for "
            f"each is in not_read. NOT A RESULT.")
        return out

    lab, a, b = chosen
    shared = sorted(set(a) & set(b))
    free = [k for k in shared if a[k][2] and b[k][2]]
    work = [k for k in shared if not a[k][2] and not b[k][2]]
    out.update({"definition_used": lab, "n_free": len(free),
                "n_work": len(work)})
    if not free or not work:
        out["interval"] = None
        out["undecided_because"] = (
            f"{len(free)} free and {len(work)} working reflection(s) are "
            f"shared, so the gap is not defined. NOT A RESULT.")
        return out

    def cols(keys, src):
        return (np.array([src[k][0] for k in keys]),
                np.array([src[k][1] for k in keys]))

    fo_fa, fc_fa = cols(free, a)
    fo_fb, fc_fb = cols(free, b)
    fo_wa, fc_wa = cols(work, a)
    fo_wb, fc_wb = cols(work, b)
    gap_a = _rfree(fo_fa, fc_fa) - _rfree(fo_wa, fc_wa)
    gap_b = _rfree(fo_fb, fc_fb) - _rfree(fo_wb, fc_wb)

    rng = np.random.default_rng(seed)
    nf, nw = len(free), len(work)
    d = np.empty(resamples)
    for i in range(resamples):
        fi = rng.integers(0, nf, nf)
        wi = rng.integers(0, nw, nw)
        d[i] = ((_rfree(fo_fb[fi], fc_fb[fi]) - _rfree(fo_wb[wi], fc_wb[wi]))
                - (_rfree(fo_fa[fi], fc_fa[fi])
                   - _rfree(fo_wa[wi], fc_wa[wi])))
    lo, hi = (float(x) for x in np.percentile(d, [2.5, 97.5]))
    out.update({
        "gap_coarse": round(gap_a, 5), "gap_fine": round(gap_b, 5),
        "delta_gap_point": round(gap_b - gap_a, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci95_width": round(hi - lo, 5),
        "fraction_of_resamples_below_zero": round(float((d < 0).mean()), 4),
        "narrows_and_excludes_zero": bool(hi < 0),
        "widens_and_excludes_zero": bool(lo > 0),
        "interval": [round(lo, 5), round(hi, 5)],
        "resamples": resamples, "seed": seed})
    return out


def _all_arrays(path: str, fc_label: str, free_value: int) -> dict:
    """{hkl: (Fo, Fc, is_free)} over every usable reflection of one arm.

    The second criterion arm needs the working set as well as the free
    set, so this returns both, where `_free_arrays` returns the free set.
    A reflection is free where its flag has `free_value`.
    """
    import numpy as np

    mtz = gemmi.read_mtz_file(str(path))
    have = {c.label for c in mtz.columns}
    fo_label = _role_label(mtz, path, "FP", "F")
    fl_label = _role_label(mtz, path, "FREE", "I")
    if fc_label not in have:
        raise KeyError(
            f"{path} carries no {fc_label} column. Columns: {sorted(have)}")
    h = np.asarray(mtz.make_miller_array(), dtype=int)
    fo = np.asarray(mtz.column_with_label(fo_label).array, dtype=float)
    fc = np.asarray(mtz.column_with_label(fc_label).array, dtype=float)
    fl = np.asarray(mtz.column_with_label(fl_label).array, dtype=float)
    ok = np.isfinite(fo) & np.isfinite(fc) & np.isfinite(fl)
    return {tuple(int(x) for x in h[i]):
            (float(fo[i]), float(fc[i]), bool(fl[i] == free_value))
            for i in np.nonzero(ok)[0]}


def free_set_interval(coarse_mtz: str, fine_mtz: str,
                      printed_coarse_rfree: float,
                      printed_fine_rfree: float,
                      resamples: int = RESAMPLES,
                      seed: int = RESAMPLE_SEED, *,
                      free_flag: int | None = None,
                      logs: tuple | None = None) -> dict:
    """How precisely is the difference in R-free known?

    Whether a difference is real depends on the difference and on its
    precision, and a fixed threshold states only the first. A free set of
    a few thousand reflections gives the difference a sampling interval
    several times wider than a print-precision bar, so the verdict is
    taken from the interval.

    Only the choice of free reflections is resampled, with replacement,
    and both arms use the same resampled indices so that the pairing the
    protocol rests on is preserved. The models, the data and the flags are
    fixed. The interval therefore bounds the precision of one comparison
    and is not a confidence interval on which limit is right.

    The calculated-amplitude definition is chosen by reproduction and not
    by name. Each candidate column's R-free is compared against the value
    REFMAC printed, and the closest one within `REPRODUCES_WITHIN` is
    used. The discrepancy for every candidate is recorded, because the
    spread across them is itself a limit on the comparison: on a measured
    pair it ran 0.00075 to 0.00183.

    When no definition reproduces the printed value, no interval is
    returned, because an interval computed from such a definition would
    be an interval around a different quantity. The record states which
    definitions were tried and how far each was from the printed value.

    The free reflections are those with the free-flag value the refinement
    program used, read from the log beside each file (`logs` names the
    logs where they are elsewhere, `free_flag` gives the value). REFMAC
    switches from 0 to 1 where the class 0 holds most reflections, so the
    value is read and not assumed. Where it cannot be read, the two arms
    disagree, or the class is not a minority, `FreeFlagUnread` is raised
    and nothing is computed.
    """
    import numpy as np

    flags = free_flags_of_the_pair(coarse_mtz, fine_mtz,
                                   free_flag=free_flag, logs=logs)
    by_defn, usable = {}, []
    for lab in FC_CANDIDATES:
        try:
            a = _free_arrays(coarse_mtz, lab, flags["value"])
            b = _free_arrays(fine_mtz, lab, flags["value"])
        except KeyError as exc:
            # Recorded, not skipped: a definition that could not be read
            # was not compared, and an empty record would read as one
            # that was compared and failed to reproduce.
            by_defn[lab] = {"compared": False, "why": str(
                exc.args[0] if exc.args else exc)}
            continue
        shared = sorted(set(a) & set(b))
        if not shared:
            by_defn[lab] = {"n_shared_free": 0, "why": (
                "the two arms share no free reflection under this "
                "definition, so nothing was compared")}
            continue
        fo_a = np.array([a[k][0] for k in shared])
        fc_a = np.array([a[k][1] for k in shared])
        fo_b = np.array([b[k][0] for k in shared])
        fc_b = np.array([b[k][1] for k in shared])
        rc, rf = _rfree(fo_a, fc_a), _rfree(fo_b, fc_b)
        d_c = rc - float(printed_coarse_rfree)
        d_f = rf - float(printed_fine_rfree)
        by_defn[lab] = {
            "n_shared_free": len(shared),
            "rfree_coarse": round(rc, 5), "rfree_fine": round(rf, 5),
            "delta_rfree": round(rf - rc, 5),
            "discrepancy_against_printed_coarse": round(d_c, 5),
            "discrepancy_against_printed_fine": round(d_f, 5),
            "reproduces_the_printed_value": bool(
                max(abs(d_c), abs(d_f)) <= REPRODUCES_WITHIN),
        }
        if by_defn[lab]["reproduces_the_printed_value"]:
            usable.append((max(abs(d_c), abs(d_f)), lab, shared,
                           fo_a, fc_a, fo_b, fc_b))

    out = {"by_definition": by_defn,
           "free_flag": flags,
           "reproduces_within": REPRODUCES_WITHIN,
           "what_is_resampled": (
               "the choice of free reflections, with replacement, both "
               "arms on the same resampled indices. The models, the data "
               "and the flags are fixed.")}
    if not usable:
        out["interval"] = None
        if not any(v.get("n_shared_free") for v in by_defn.values()):
            out["undecided_because"] = (
                "no calculated-amplitude definition could be compared with "
                "the R-free REFMAC printed: none was read with an observed "
                "amplitude, a free flag and free reflections shared by the "
                "two models. The reason for each is in by_definition. NOT "
                "A RESULT.")
        else:
            out["undecided_because"] = (
                "no calculated-amplitude definition reproduced the R-free "
                "REFMAC printed to within "
                f"{REPRODUCES_WITHIN}, so an interval computed from any of "
                "them would be an interval around a different quantity. "
                "The discrepancy for each is in by_definition. NOT A "
                "RESULT.")
        return out

    usable.sort()
    _d, lab, shared, fo_a, fc_a, fo_b, fc_b = usable[0]
    rng = np.random.default_rng(seed)
    n = len(shared)
    deltas = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, n)
        deltas[i] = (_rfree(fo_b[idx], fc_b[idx])
                     - _rfree(fo_a[idx], fc_a[idx]))
    lo, hi = (float(x) for x in np.percentile(deltas, [2.5, 97.5]))
    point = by_defn[lab]["delta_rfree"]
    spread = [v["delta_rfree"] for v in by_defn.values()
              if v.get("reproduces_the_printed_value")]
    out.update({
        "definition_used": lab,
        "why_this_definition": (
            f"of the candidates present in both arms, {lab} reproduces the "
            f"R-free REFMAC printed most closely, to "
            f"{by_defn[lab]['discrepancy_against_printed_coarse']:+.5f} on "
            f"the coarse arm. REFMAC's printed value is the quantity being "
            f"reported, so the definition that reproduces it is the one "
            f"this interval is about."),
        "n_free_reflections": n,
        "resamples": resamples, "seed": seed,
        "delta_rfree_point": point,
        "delta_rfree_mean": round(float(deltas.mean()), 5),
        "delta_rfree_sd": round(float(deltas.std(ddof=1)), 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci95_width": round(hi - lo, 5),
        "fraction_of_resamples_above_zero": round(
            float((deltas > 0).mean()), 4),
        "definitional_spread_of_delta_rfree": (
            [min(spread), max(spread)] if len(spread) > 1 else None),
        "interval": [round(lo, 5), round(hi, 5)],
    })
    return out


def truncate(src: str, d_min: float, out: str) -> dict:
    """Write `src` cut at `d_min`, every column carried through.

    The free-R flag travels with the reflections it belongs to, which is
    the property the comparison rests on.
    """
    dst = pathlib.Path(out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # An MTZ or the archive's structure-factor mmCIF, read through the
    # conversion `refine.refmac` uses, with the deposited test set carried
    # in the convention REFMAC reads. The cut file is written as MTZ.
    mtz, _fmt, _errors, _test_set = refmac.reflections_for_refinement(src)
    if mtz is None:
        raise ValueError(
            f"{src} is neither an MTZ nor a readable structure-factor "
            f"mmCIF, so there is nothing to truncate: "
            + " | ".join(_errors))
    before = mtz.nreflections
    mtz.set_data(mtz.array[mtz.make_d_array() >= d_min])
    mtz.update_reso()
    if mtz.nreflections == 0:
        raise ValueError(
            f"no reflection in {src} reaches {d_min} A, so the arm would "
            f"refine against nothing")
    mtz.write_to_file(str(dst))
    return {"path": str(dst), "d_min_requested": d_min,
            "test_set": _test_set,
            "reflections_before": before,
            "reflections_after": mtz.nreflections,
            "d_high": round(mtz.resolution_high(), 3)}


def _score(model: str, mtz: str, d_min: float, out: pathlib.Path,
           **kw) -> dict:
    """R and R-free for a model over reflections to `d_min`.

    Zero cycles, so no coordinate moves and the numbers describe the model
    as it stands. This is what makes the two arms comparable.
    """
    # The truncated file goes in its own subdirectory. REFMAC's
    # input-overwrite guard refuses an output directory that sits inside
    # a tree holding one of its inputs, so the cut file is kept in a
    # sibling of the run directories and never in a parent of them.
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    cut = truncate(mtz, d_min, str(data / f"common_{d_min:.2f}.mtz"))
    # A zero-cycle score is a measurement and moves nothing, so it may run
    # on a model the refinement arm would refuse to refine. A value the
    # caller passed takes precedence.
    _score_kw = dict(kw)
    _score_kw.setdefault("b_model_mismatch_is_accepted", True)
    res = refmac.run(model, cut["path"], str(out / f"score_{d_min:.2f}"),
                     ncyc=0, require_ligands_preserved=False, **_score_kw)
    r = res.get("r_final", res.get("r_initial"))
    rf = res.get("rfree_final", res.get("rfree_initial"))
    if r is None or rf is None:
        raise RuntimeError(
            f"no R factors were parsed from the zero-cycle run in "
            f"{out}; see {res.get('log')}")
    return {"d_min": d_min, "r": r, "rfree": rf,
            "reflections": cut["reflections_after"], "log": res.get("log")}


def run(model: str, mtz: str, out_dir: str, coarse: float, fine: float,
        ncyc: int = 20, **kw) -> dict:
    """Both arms, both scored over the common reflections, with a reading.

    `coarse` is the lower-resolution limit and must be the larger number.
    """
    if not coarse > fine:
        raise ValueError(
            f"the coarse limit must be the lower resolution of the two: "
            f"got coarse={coarse} and fine={fine}")
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"model": model, "mtz": mtz, "limits": {"coarse": coarse,
                                                  "fine": fine},
           "ncyc": ncyc,
           "print_precision": PRINT_PRECISION,
           "retired_rfree_bar": RFREE_BAR,
           "protocol": ("both arms refined from the same starting model "
                        "with the same free set, then both scored at zero "
                        "cycles over the reflections common to the two, "
                        "which are those to the coarser limit")}
    arms = {}
    for name, d in (("coarse", coarse), ("fine", fine)):
        # In its own subdirectory, for the reason given in `_score`.
        data = out / "data"
        data.mkdir(parents=True, exist_ok=True)
        cut = truncate(mtz, d, str(data / f"data_{d:.2f}.mtz"))
        res = refmac.run(model, cut["path"], str(out / f"refine_{name}"),
                         ncyc=ncyc, require_ligands_preserved=False, **kw)
        arms[name] = {"data": cut, "refine": res}
    rec["arms"] = arms

    scored = {name: _score(arms[name]["refine"]["xyzout"], mtz, coarse,
                           out / f"common_{name}", **kw)
              for name in ("coarse", "fine")}
    rec["scored_over_common"] = scored
    if scored["coarse"]["reflections"] != scored["fine"]["reflections"]:
        raise RuntimeError(
            f"the arms were scored over {scored['coarse']['reflections']} "
            f"and {scored['fine']['reflections']} reflections, so the "
            f"comparison is not over a common set")

    delta = scored["fine"]["rfree"] - scored["coarse"]["rfree"]
    rec["delta_rfree_fine_minus_coarse"] = round(delta, 5)

    # The verdict rests on the interval and not on a fixed bar. Comparing
    # a difference against the precision REFMAC prints shows whether it is
    # printable. Whether it is real depends on the difference and on its
    # precision.
    try:
        iv = free_set_interval(
            str(pathlib.Path(scored["coarse"]["log"]).parent / "refined.mtz")
            if scored["coarse"].get("log") else "",
            str(pathlib.Path(scored["fine"]["log"]).parent / "refined.mtz")
            if scored["fine"].get("log") else "",
            scored["coarse"]["rfree"], scored["fine"]["rfree"],
            logs=(scored["coarse"].get("log"), scored["fine"].get("log")))
    except Exception as exc:
        iv = {"interval": None,
              "undecided_because": (
                  f"the interval could not be computed: "
                  f"{type(exc).__name__}: {exc}. NOT A RESULT: the "
                  f"difference below is a point estimate with no stated "
                  f"precision.")}
    rec["free_set_interval"] = iv

    # The second criterion arm, computed from the same two scored files.
    # It is reported whatever the first arm says, because the source gives
    # the two as alternatives ("drops in Rfree OR increases in Rwork at the
    # same Rfree").
    try:
        gap = overfit_gap_interval(
            str(pathlib.Path(scored["coarse"]["log"]).parent / "refined.mtz")
            if scored["coarse"].get("log") else "",
            str(pathlib.Path(scored["fine"]["log"]).parent / "refined.mtz")
            if scored["fine"].get("log") else "",
            logs=(scored["coarse"].get("log"), scored["fine"].get("log")))
    except Exception as exc:
        gap = {"interval": None,
               "undecided_because": (
                   f"the overfitting gap could not be computed: "
                   f"{type(exc).__name__}: {exc}. NOT A RESULT.")}
    rec["overfit_gap_interval"] = gap

    lo, hi = (iv.get("interval") or (None, None))
    if lo is None:
        # No interval, so the verdict is "undecided". Nothing is
        # established about precision, and the point estimate alone does
        # not decide.
        rec["verdict"] = "undecided"
        rec["reading"] = (
            f"the difference in R-free over the common reflections is "
            f"{delta:+.4f}, and its precision was NOT established: "
            f"{iv.get('undecided_because')} A difference without an "
            f"interval does not say which limit the data prefer.")
    elif hi < 0:
        rec["verdict"] = "the finer limit is supported"
        rec["reading"] = (
            f"the model refined to {fine} A fits the common reflections "
            f"better, by {-iv['delta_rfree_point']:.4f} in R-free with a "
            f"95 per cent interval of [{-hi:+.4f}, {-lo:+.4f}] over "
            f"{iv['n_free_reflections']} free reflections. The interval "
            f"excludes zero, so the outer shells carried information and "
            f"the limit stands.")
    elif lo > 0:
        rec["verdict"] = "the coarser limit is preferred"
        rec["reading"] = (
            f"the model refined to {fine} A fits the common reflections "
            f"worse, by {iv['delta_rfree_point']:+.4f} in R-free with a "
            f"95 per cent interval of [{lo:+.4f}, {hi:+.4f}] over "
            f"{iv['n_free_reflections']} free reflections. The interval "
            f"excludes zero, so the outer shells added noise and the limit "
            f"should come in toward {coarse} A.")
    else:
        rec["verdict"] = "not resolved"
        rec["reading"] = (
            f"the difference is {iv['delta_rfree_point']:+.4f} in R-free "
            f"with a 95 per cent interval of [{lo:+.4f}, {hi:+.4f}] over "
            f"{iv['n_free_reflections']} free reflections. **The interval "
            f"spans zero, so this pair does not resolve the question**: "
            f"the free set is too small to exclude no difference. That is "
            f"not the same as the two limits being equivalent, and a "
            f"larger free set or a larger difference would decide it.")
    # The second arm is reported beside the first, so that a reading of
    # no change in R-free is accompanied by the change in the gap.
    if gap.get("interval") is None:
        rec["second_criterion_arm"] = (
            f"NOT MEASURED: {gap.get('undecided_because')}")
    elif gap.get("narrows_and_excludes_zero"):
        rec["second_criterion_arm"] = (
            f"the overfitting gap R-free minus R-work NARROWS by "
            f"{-gap['delta_gap_point']:.5f} with a 95 per cent interval "
            f"of [{-gap['ci95'][1]:+.5f}, {-gap['ci95'][0]:+.5f}] over "
            f"{gap['n_free']} free and {gap['n_work']} working "
            f"reflections. The interval excludes zero, so by the source's "
            f"second arm the finer model is LESS OVERFIT, which is an "
            f"improvement even where R-free itself does not fall.")
    elif gap.get("widens_and_excludes_zero"):
        rec["second_criterion_arm"] = (
            f"the overfitting gap WIDENS by "
            f"{gap['delta_gap_point']:+.5f}, 95 per cent interval "
            f"[{gap['ci95'][0]:+.5f}, {gap['ci95'][1]:+.5f}], which "
            f"excludes zero. The finer model is MORE overfit.")
    else:
        rec["second_criterion_arm"] = (
            f"the overfitting gap changes by "
            f"{gap['delta_gap_point']:+.5f} with a 95 per cent interval "
            f"of [{gap['ci95'][0]:+.5f}, {gap['ci95'][1]:+.5f}] over "
            f"{gap['n_free']} free and {gap['n_work']} working "
            f"reflections, so this arm does not resolve the question "
            f"either. The free set is the limiting quantity.")
    rec["criterion"] = (
        "Karplus & Diederichs 2012 state TWO arms: 'Improvement is "
        "indicated by drops in Rfree OR increases in Rwork at the same "
        "Rfree (meaning the model is less overfit).' `verdict` and "
        "`reading` above are the FIRST arm. `second_criterion_arm` is the "
        "second. Where they disagree, both are reported and neither is "
        "suppressed.")
    rec["verdict_rests_on"] = (
        "the 95 per cent sampling interval on the free set, not on a fixed "
        "threshold. A fixed bar compares the difference with the "
        "precision REFMAC prints: on a measured pair the interval was "
        "6.3 times wider than the bar, and the bar fell inside the spread "
        "across calculated-amplitude definitions, so the side a result "
        "lands on can depend on the choice of column.")
    rec["what_this_does_not_establish"] = (
        "where to cut. It compares the two limits given and says nothing "
        "about a third, and it is one model under one protocol at "
        f"{ncyc} cycles.")
    return rec
