#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the signal-to-noise check report the trend that is actually there?

The check decides whether a reflection file supports the resolution it is
cut at. That decision cannot be verified against a real file, because for a
real file the answer is not known independently of a measurement like this
one. The truth is therefore an input here: the intensities are generated
with a chosen signal profile, and the check is asked to recover it.

Two arms, one profile each:

  STRONG    mean I/sigma well above the floor in every shell, including the
            outermost. The check does not object.
  DYING     signal falling with resolution and crossing the floor inside a
            known shell. The check objects, and the crossover it names is
            the one that was planted.

A single arm would not separate "detects a dying profile" from "objects to
everything".

Further arms cover the cases in which the trend is declared not measured,
the binning, and the CC-half route, which is taken first where the model
states CC-half per shell.

Not established: that 2.0 is the right floor, or that a crossover means the
cutoff is wrong. The floor is a convention and the check reports the
measurement, as its own docstring says.

Usage: ./.venv/bin/python -m pytest tests/test_resolution_supported.py
"""
from __future__ import annotations

import gemmi
import numpy as np
import pytest

from depverdict.checks import data as D
from depverdict.checks.registry import INFO, UPSTREAM, Context

CELL = (80.0, 80.0, 120.0, 90.0, 90.0, 120.0)
CHECK = "data.resolution_supported"


def _mtz(profile, labels=("IMEAN", "SIGIMEAN"), n_index=26):
    """An MTZ whose I/sigma follows `profile(d)`, d in Angstroms.

    The indices are a real reciprocal-lattice grid rather than random
    triples, so that d spans a continuous range and the shell edges the
    check computes are meaningful. sigma is held at 1.0 and the intensity
    carries the profile, which makes the planted ratio exactly readable.
    """
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    for lab in labels:
        mtz.add_column(lab, "J" if lab == labels[0] else "Q")
    cell = gemmi.UnitCell(*CELL)
    rows = []
    for h in range(n_index):
        for k in range(n_index):
            for l in range(n_index):
                if h == k == l == 0:
                    continue
                d = cell.calculate_d([h, k, l])
                if not np.isfinite(d) or d < 2.0 or d > 20.0:
                    continue
                rows.append((h, k, l, profile(d), 1.0))
    assert len(rows) > 400, f"only {len(rows)} reflections in the grid"
    arr = np.array(rows, dtype="float32")
    mtz.set_data(arr)
    mtz.update_reso()
    return mtz


def _ctx(mtz):
    return Context(model_path="t.cif", mtz=mtz)


def _run(mtz):
    return D.resolution_supported(_ctx(mtz))


# ---------------------------------------------------------- the two arms

def test_strong_data_to_the_edge_draws_no_objection():
    """A file whose outermost shell still carries signal must not be
    reported as unsupported. Without this arm a check that objected to
    every file would pass the dying-data arm."""
    out = _run(_mtz(lambda d: 30.0))
    assert len(out) == 1, out
    f = out[0]
    assert f.severity == INFO, f
    assert f.measured is not False, f
    assert "every shell carries signal" in f.summary, f.summary


def test_dying_data_is_objected_to_at_upstream():
    """Signal crossing the floor must produce an UPSTREAM finding: the
    file is valid and the model's resolution limit is the question."""
    out = _run(_mtz(lambda d: 40.0 * (d / 20.0) ** 3))
    assert len(out) == 1, out
    f = out[0]
    assert f.severity == UPSTREAM, f
    assert "falls below" in f.summary, f.summary


def test_the_crossover_named_is_the_crossover_planted():
    """The quantity, not just the verdict.

    What is bounded is the named shell boundary, not the pointwise
    crossover. The check reports the first shell whose mean falls below
    the floor, and a shell mean is not the pointwise ratio at its edge.
    With a profile falling monotonically with resolution, two things
    follow from the definition alone and neither needs the mean
    recomputed here:

      * every shell lying entirely beyond the pointwise crossover has
        every reflection below the floor, so its mean is below it. The
        shell after the one containing the crossover is therefore weak,
        which bounds the named boundary from below.
      * no shell lying entirely inside the crossover can have a mean
        below the floor, which bounds it from above.

    So the named boundary is the crossover shell's own low-resolution
    edge or the next shell's, and a check naming a boundary two shells
    away from the planted crossover fails here. The edges are computed
    from the definition of the binning, not from the check.
    """
    import numpy as _np
    import re
    floor = D._SIGNAL_FLOOR
    # ratio(d) = 40 (d/20)^3, so ratio = floor at d = 20 (floor/40)^(1/3)
    planted = 20.0 * (floor / 40.0) ** (1.0 / 3.0)
    mtz = _mtz(lambda d: 40.0 * (d / 20.0) ** 3)

    # The shell edges, from the stated definition: equal volume in
    # reciprocal space is equal spacing in 1/d**3 across the measured
    # range. `edge_d[i]` is shell i's low-resolution (largest d) edge.
    dd = mtz.make_d_array()
    inv3 = 1.0 / dd ** 3
    edges = _np.linspace(inv3.min(), inv3.max(), D._SIGNAL_SHELLS + 1)
    edge_d = edges ** (-1.0 / 3.0)
    j = int(_np.searchsorted(edges, 1.0 / planted ** 3) - 1)
    assert 0 <= j < D._SIGNAL_SHELLS - 2, (
        f"the planted crossover falls in shell {j}, which leaves no shell "
        f"beyond it for this bound to be two-sided")

    f = _run(mtz)[0]
    m = re.search(r"falls below [\d.]+ at about ([\d.]+) A", f.summary)
    assert m, f.summary
    named = float(m.group(1))
    lo, hi = edge_d[j + 2], edge_d[j]
    assert lo < named <= hi, (
        f"the check names {named} A. The profile crosses {floor} at "
        f"{planted:.3f} A, which falls in shell {j}, so the first weak "
        f"shell is shell {j} or {j + 1} and its low-resolution edge lies "
        f"in ({lo:.3f}, {hi:.3f}] A")


def test_a_dying_profile_reports_the_weak_shells_as_weak():
    """The table in the evidence supports the verdict: the shell ratios
    fall with resolution and the last is below the floor."""
    f = _run(_mtz(lambda d: 40.0 * (d / 20.0) ** 3))[0]
    assert "I/sigma" in f.evidence, f.evidence
    ratios = [float(x) for x in
              __import__("re").findall(r"I/sigma ([\d.]+)", f.evidence)]
    assert ratios, f.evidence
    assert ratios == sorted(ratios, reverse=True), ratios
    assert ratios[-1] < D._SIGNAL_FLOOR, ratios


# -------------------------------------------------- the declining arms

def test_amplitudes_alone_are_declared_unmeasured_and_not_passed():
    """A file with no intensities says the trend was not measured, and the
    finding carries `measured` False, so an absent measurement does not
    count as a clean result."""
    out = _run(_mtz(lambda d: 30.0, labels=("F", "SIGF")))
    assert len(out) == 1, out
    f = out[0]
    assert f.severity == INFO, f
    assert f.measured is False, f
    assert "NOT measured" in f.summary, f.summary
    assert "no intensity columns" in f.summary, f.summary


def test_too_few_usable_reflections_is_declared_unmeasured():
    """With too few usable reflections the trend is declared not measured
    rather than omitted. Here every sigma is non-positive, so none is
    usable."""
    mtz = _mtz(lambda d: 30.0)
    import numpy as _np
    arr = _np.array(mtz, copy=True)
    arr[:, 4] = -1.0           # every sigma non-positive, so none usable
    mtz.set_data(arr)
    f = _run(mtz)[0]
    assert f.measured is False, f
    assert "NOT measured" in f.summary, f.summary


def test_an_unreadable_file_is_declared_unmeasured_not_silent():
    """The exception arm. A check that swallowed the error and returned
    nothing would read as a clean result."""
    class Broken:
        columns = [type("C", (), {"label": "IMEAN"})(),
                   type("C", (), {"label": "SIGIMEAN"})()]

        def make_d_array(self):
            raise RuntimeError("planted")

        def column_with_label(self, _):
            raise RuntimeError("planted")

    f = _run(Broken())[0]
    assert f.measured is False, f
    assert "could not be measured" in f.summary, f.summary


def test_no_mtz_at_all_emits_nothing_here():
    """The framework reports an absent required input as UNCHECKED. A
    second finding from inside the check would double-count it."""
    assert _run(None) == []


# ------------------------------------------------- the shells themselves

def test_the_shells_are_equal_in_reciprocal_space_volume():
    """The definitional check on the binning. Equal-volume shells in
    reciprocal space are equally spaced in 1/d**3. Shells equally spaced
    in d would put most reflections in the outermost one and make every
    trend an artefact of the binning.
    """
    f = _run(_mtz(lambda d: 40.0 * (d / 20.0) ** 3))[0]
    import re
    pairs = re.findall(r"([\d.]+)-([\d.]+) A: I/sigma", f.evidence)
    assert len(pairs) >= 3, f.evidence
    widths = [1.0 / float(hi) ** 3 - 1.0 / float(lo) ** 3
              for lo, hi in pairs]
    assert all(w > 0 for w in widths), widths
    spread = max(widths) / min(widths)
    # Equal volume is exact by construction, so the tolerance covers
    # rounding in the printed limits and is not a margin for a different
    # binning. The printed d values carry two decimals and the observed
    # extremes inside a shell sit inside its edges, so a sparse shell
    # prints narrower than it is. A ratio of 1.25 allows that and excludes
    # a quantile binning.
    assert spread < 1.25, (
        f"the shells differ in reciprocal-space volume by {spread:.2f}x, "
        f"so they are not the equal-volume shells the check claims: "
        f"{pairs}")


def test_the_shell_count_is_the_declared_one():
    """A quantile binning that silently collapsed shells would narrow the
    trend without saying so."""
    f = _run(_mtz(lambda d: 40.0 * (d / 20.0) ** 3))[0]
    import re
    m = re.search(r"(\d+) of (\d+) shells", f.evidence + f.summary)
    assert m, (f.summary, f.evidence)
    assert int(m.group(2)) == D._SIGNAL_SHELLS, m.group(0)


# -------------------------------------------- what the check does not do

def test_the_check_recommends_no_cutoff():
    """It reports the trend and names the shell. A recommended number
    would be a judgement the data does not settle, so the fix text is
    required to say that none is given and to contain none.
    """
    import re
    # Both branches, because each writes a fix and a recommendation could
    # appear in either.
    fixes = {
        "I/sigma": _run(_mtz(lambda d: 40.0 * (d / 20.0) ** 3))[0].fix,
        "CC-half": D._from_cc_half(
            [{"d_high": 3.0, "cc_half": 0.9, "mean_i_over_sigma": 8.0},
             {"d_high": 2.0, "cc_half": 0.1, "mean_i_over_sigma": 0.5}])[0].fix,
    }
    for which, fix in fixes.items():
        # The statement is accepted in more than one wording, so the
        # control binds what the fix says and not one spelling of it.
        assert re.search(r"recommends? (?:no|NO) number|does NOT recommend "
                         r"a number", fix), (which, fix)
        # No sentence of the form "cut at 2.4 A" or "truncate to 2.4".
        assert not re.search(
            r"(?:cut|truncat\w*|use)\s+(?:at|to)?\s*[\d.]+\s*A",
            fix, re.I), (which, fix)


def test_the_check_is_declared_model_aware():
    """A check that can emit UPSTREAM and is not in MODEL_AWARE_CHECKS
    would raise an objection the model verdict never counts as looking."""
    from depverdict import report
    assert CHECK in report.MODEL_AWARE_CHECKS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ------------------------------------------------- CC-half comes first

class _FakeCif:
    """A `_reflns_shell` table, as the depositor's file carries it.

    It behaves as the real reader does, including about an absent tag.
    A fake that returned an entry for every requested item could not
    express an absent tag, so no fixture built on it could exercise what
    the reader does when a requested tag is missing from the file.

    A key that no row carries is left out by `present_items` and filled
    with `''` by `table`, as for a file missing that tag. A key present
    with `None` is a CIF null: it is listed as present and reads as `''`.
    """

    def __init__(self, rows):
        self._rows = rows

    def present_items(self, category, items):
        if category.rstrip(".") != "_reflns_shell" or not self._rows:
            return []
        return [k for k in items if any(k in r for r in self._rows)]

    def table(self, category, items):
        if category.rstrip(".") != "_reflns_shell":
            return []
        present = self.present_items(category, items)
        if not present:
            return []
        out = []
        for r in self._rows:
            d = {k: "" for k in items}
            for k in present:
                v = r.get(k)
                d[k] = "" if v is None else str(v)
            out.append(d)
        return out


def _ctx_with_shells(rows, mtz=None):
    return Context(model_path="t.cif",
                   mtz=mtz if mtz is not None else _mtz(lambda d: 30.0),
                   cif=_FakeCif(rows))


SUPPORTED = [
    {"d_res_high": 2.96, "d_res_low": 3.20, "pdbx_CC_half": 0.95,
     "meanI_over_sigI_obs": 4.0, "number_unique_all": 4500,
     "percent_possible_all": 100.0},
    {"d_res_high": 2.83, "d_res_low": 2.96, "pdbx_CC_half": 0.57,
     "meanI_over_sigI_obs": 0.9, "number_unique_all": 4521,
     "percent_possible_all": 100.0},
]


def test_cc_half_supports_a_cut_whose_i_over_sigma_is_far_below_the_floor():
    """The case the ordering exists for.

    The stated shell table has mean I/sigma 0.9 in its outermost shell
    and CC-half 0.57 there, values of the kind a real entry carries. A floor on
    I/sigma would reject that shell. The check reads the stated CC-half
    first and reports the cut as supported.
    """
    out = D.resolution_supported(_ctx_with_shells(SUPPORTED))
    assert len(out) == 1, out
    f = out[0]
    assert f.severity == INFO, f
    assert "supported by CC-half" in f.summary, f.summary
    assert "0.57" in f.summary, f.summary
    assert f.measured is not False, f


def test_cc_half_below_the_working_limit_is_reported_at_upstream():
    """The other branch, so the first is not a check that cannot fail."""
    rows = [dict(SUPPORTED[0]),
            dict(SUPPORTED[1], pdbx_CC_half=0.08)]
    f = D.resolution_supported(_ctx_with_shells(rows))[0]
    assert f.severity == UPSTREAM, f
    assert "CC-half falls below" in f.summary, f.summary
    assert "0.080" in f.summary or "0.08" in f.summary, f.summary


def test_cc_half_is_preferred_over_a_dying_i_over_sigma_trend():
    """The order, asserted directly. The same reflection file that
    produces an UPSTREAM finding on its own produces the CC-half verdict
    when the model states CC-half."""
    dying = _mtz(lambda d: 40.0 * (d / 20.0) ** 3)
    alone = D.resolution_supported(Context(model_path="t.cif", mtz=dying))[0]
    assert alone.severity == UPSTREAM, alone
    with_cc = D.resolution_supported(
        _ctx_with_shells(SUPPORTED, mtz=dying))[0]
    assert with_cc.severity == INFO, with_cc
    assert "CC-half" in with_cc.evidence, with_cc.evidence


def test_the_outermost_shell_is_the_highest_resolution_one():
    """A file listing its shells from high resolution to low does not
    have its innermost shell read as the cut. That shell always looks
    healthy, so reading it would report every such file as supported."""
    f = D.resolution_supported(
        _ctx_with_shells(list(reversed(SUPPORTED))))[0]
    assert "2.83" in f.summary, f.summary


def test_an_absent_reflns_shell_falls_through_to_i_over_sigma():
    """None, not an empty list: a caller must not confuse 'no shells
    stated' with 'every shell has no CC-half'."""
    assert D._cc_half_shells(Context(model_path="t.cif")) is None
    assert D._cc_half_shells(_ctx_with_shells([])) is None
    f = D.resolution_supported(
        _ctx_with_shells([], mtz=_mtz(lambda d: 40.0 * (d / 20.0) ** 3)))[0]
    assert f.severity == UPSTREAM, f
    assert "falls below" in f.summary, f.summary


def test_a_shell_table_with_no_cc_half_values_falls_through():
    """The category exists and carries no CC-half. That is the second
    state, and it must not be read as a table of zeroes."""
    rows = [{"d_res_high": 2.83, "d_res_low": 2.96, "pdbx_CC_half": "?",
             "meanI_over_sigI_obs": 0.9}]
    assert D._cc_half_shells(_ctx_with_shells(rows)) == []
    f = D.resolution_supported(
        _ctx_with_shells(rows, mtz=_mtz(lambda d: 30.0)))[0]
    assert "every shell carries signal" in f.summary, f.summary


def test_the_i_over_sigma_branch_asks_for_cc_half():
    """Where CC-half decides the question and was not supplied, the fix
    asks for it and names where it is found: `CORRECT.LP`, AIMLESS and
    `_reflns_shell`."""
    f = D.resolution_supported(
        Context(model_path="t.cif",
                mtz=_mtz(lambda d: 40.0 * (d / 20.0) ** 3)))[0]
    assert "SUPPLY CC-half" in f.fix, f.fix
    assert "CORRECT.LP" in f.fix and "AIMLESS" in f.fix, f.fix
    assert "_reflns_shell" in f.fix, f.fix


def test_the_working_limit_is_read_from_the_module():
    """The limit is read from `D._CC_HALF_FLOOR` rather than written here,
    so the control follows the module's convention. A value 0.01 below it
    is UPSTREAM and a value 0.01 above it is INFO."""
    rows = [dict(SUPPORTED[1], pdbx_CC_half=D._CC_HALF_FLOOR - 0.01)]
    assert D.resolution_supported(
        _ctx_with_shells(rows))[0].severity == UPSTREAM
    rows = [dict(SUPPORTED[1], pdbx_CC_half=D._CC_HALF_FLOOR + 0.01)]
    assert D.resolution_supported(
        _ctx_with_shells(rows))[0].severity == INFO


def test_a_sparse_shell_is_named_rather_than_read_as_a_trend():
    """The branch `_SHELL_MIN_N` guards: a shell holding fewer reflections
    than the declared minimum is named in the evidence."""
    import numpy as _np
    mtz = _mtz(lambda d: 40.0 * (d / 20.0) ** 3)
    arr = _np.array(mtz, copy=True)
    # Leave only a handful of reflections in the outermost band, so an
    # equal-volume shell there holds fewer than the declared minimum.
    d = mtz.make_d_array()
    # Explicit indices. A mask such as `cumsum(d <= 2.6) <= 5` is also true
    # for every row before the first such reflection, so it would keep
    # almost the whole file.
    inner = _np.flatnonzero(d > 2.6)
    # The five highest-resolution reflections, not the first five found.
    # The bin edges span to the smallest d in the file, so five taken from
    # just past 2.6 A would leave the outermost bin as full as any other.
    # The gap is what makes a shell sparse.
    far = _np.flatnonzero(d <= 2.6)
    outer = far[_np.argsort(d[far])[:5]]
    keep = _np.sort(_np.concatenate([inner, outer]))
    mtz.set_data(arr[keep])
    mtz.update_reso()
    f = _run(mtz)[0]
    if f.measured is False:
        pytest.skip("too few usable reflections to bin at all")
    assert "fewer than" in f.evidence, f.evidence
    assert str(D._SHELL_MIN_N) in f.evidence, f.evidence
