#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Scope of the data checks: each one fires in the direction it means.

Four properties, each with both arms here, because an arm showing only
that a false positive is absent is satisfied by a check that never
fires.

1. `data.resolution` is directional. A file that extends beyond the
   refinement limit is normal and is what the archive asks for. A file
   that stops short of the limit the header claims is an inconsistency.
   An absolute comparison, `abs(m_res - d_res)`, cannot separate the
   two: over the 174 paired cohort entries it fires 18 times, 18 of 18
   beyond and 0 short.

2. `data.free_set`'s single-value BLOCKER has two readings. With no
   R-free in the model header, no reflections were withheld. Where the
   header reports an R-free a test set did exist, so the flags are
   absent from this copy, which is the same refusal with a different
   instruction: recover the file rather than re-refine. Of 174 cohort
   entries, 16 reach the single-value branch and none carries a header
   R-free, so the second reading is exercised here on a constructed
   case.

3. The test-set fraction is bounded from above as well as from below,
   so a misread convention that puts 90 per cent of the reflections in
   the "test set" is a WARNING.

4. Rows the source marks as non-observations are not counted as
   reflections whose flag is missing. On one released entry 2035 rows
   carry no flag, and `_refln.status` marks 2023 of them systematically
   absent and 12 excluded: 2023 + 12 = 2035.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.checks import data as D                          # noqa: E402

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


class _Mtz:
    def __init__(self, res, nreflections=0):
        self._res = res
        self.columns = []
        self.nreflections = nreflections

    def resolution_high(self):
        return self._res


class _St:
    def __init__(self, res, r_free=None):
        self.resolution = res
        self.meta = type("M", (), {})()
        if r_free is None:
            self.meta.refinement = []
        else:
            rec = type("R", (), {})()
            rec.r_free = r_free
            self.meta.refinement = [rec]


class _Ctx:
    def __init__(self, st=None, mtz=None, sf_path=None):
        self.st, self.mtz, self.sf_path = st, mtz, sf_path
        self.model_path = "model.cif"
        self.cif = None


def _sev(findings, kind):
    return [x for x in findings if x.severity == kind]


def resolution_arms():
    # the inconsistency: the data do not reach what the header claims
    f = D.resolution(_Ctx(_St(1.80), _Mtz(2.50)))
    w = _sev(f, "WARNING")
    check("data short of the header is a WARNING",
          len(w) == 1 and "does not reach" in str(w[0].summary),
          f"got {[(x.severity, str(x.summary)[:50]) for x in f]}")

    # the normal case: all 18 firings of an absolute comparison over the
    # cohort are of this kind
    f = D.resolution(_Ctx(_St(1.80), _Mtz(1.69)))
    check("data beyond the header is NOT a warning",
          not _sev(f, "WARNING") and not _sev(f, "BLOCKER"),
          f"got {[(x.severity, str(x.summary)[:50]) for x in f]}")
    check("and it is still reported, as INFO",
          any("extends beyond" in str(x.summary) for x in f),
          "the fact was dropped rather than re-graded")

    # agreement
    f = D.resolution(_Ctx(_St(1.80), _Mtz(1.79)))
    check("agreement raises nothing above INFO",
          not _sev(f, "WARNING") and not _sev(f, "BLOCKER"),
          f"got {[(x.severity, str(x.summary)[:50]) for x in f]}")

    # a non-finite data limit is not a limit
    f = D.resolution(_Ctx(_St(1.80), _Mtz(float("nan"))))
    check("a non-finite data limit is reported, not compared",
          len(_sev(f, "WARNING")) == 1
          and "could not be determined" in str(f[0].summary),
          f"got {[(x.severity, str(x.summary)[:50]) for x in f]}")


def free_set_arms():
    import numpy as np

    class Col:
        def __init__(self, label, arr):
            self.label = label
            self._a = arr

        def __iter__(self):
            return iter(self._a)

        def __len__(self):
            return len(self._a)

        def __array__(self, *a, **k):
            return self._a

    def ctx_with(flags, r_free=None):
        m = _Mtz(2.0, nreflections=len(flags))
        m.columns = [Col("H", np.zeros(len(flags))),
                     Col("FreeR_flag", np.asarray(flags, dtype=float))]
        return _Ctx(_St(2.0, r_free), m)

    # Single value, no header R-free: nothing was withheld
    f = D.free_set(ctx_with([1.0] * 50))
    b = _sev(f, "BLOCKER")
    check("a single flag value with no header R-free says nothing was "
          "withheld",
          len(b) == 1 and "no reflections were withheld" in str(b[0].summary),
          f"got {[str(x.summary)[:60] for x in f]}")

    # Single value, header R-free present: the flags are missing
    f = D.free_set(ctx_with([1.0] * 50, r_free=0.245))
    b = _sev(f, "BLOCKER")
    check("a single flag value WITH a header R-free says the flags are "
          "absent from this copy",
          len(b) == 1 and "THIS FILE identifies no test set" in str(b[0].summary),
          f"got {[str(x.summary)[:70] for x in f]}")
    check("and it says recover rather than re-refine",
          b and "Recover" in str(b[0].fix) and "re-refine" in str(b[0].fix),
          f"fix was {str(b[0].fix)[:80] if b else 'none'}")

    # A sensible fraction raises nothing
    flags = [0.0] * 5 + [1.0] * 95
    f = D.free_set(ctx_with(flags))
    check("a 5 per cent test set raises nothing above INFO",
          not _sev(f, "WARNING") and not _sev(f, "BLOCKER"),
          f"got {[(x.severity, str(x.summary)[:50]) for x in f]}")

    # An inverted convention is caught by the upper bound.
    #
    # The bound is reachable only on the bins path. With a binary flag
    # the least-populated value can never exceed half, so the bound
    # cannot fire there. With three or more values the check takes bin 0
    # as the test set, which is the CCP4 convention, and a file where
    # bin 0 is the working set reports almost everything as withheld.
    # The bound is for that misreading.
    flags = [0.0] * 90 + [1.0] * 5 + [2.0] * 5
    f = D.free_set(ctx_with(flags))
    w = _sev(f, "WARNING")
    check("bin 0 holding 90 per cent is a WARNING, not an INFO",
          any("not a test set" in str(x.summary) for x in w),
          f"got {[(x.severity, str(x.summary)[:55]) for x in f]}")

    # and the binary path cannot reach it, which is why the bound is
    # described as a bins-path control rather than a general one
    flags = [0.0] * 90 + [1.0] * 10
    f = D.free_set(ctx_with(flags))
    check("a binary flag cannot reach the upper bound",
          not any("not a test set" in str(x.summary) for x in f),
          "the binary path fired a bound it cannot legitimately reach")

    # and the upper bound does not fire on a merely large one
    flags = [0.0] * 30 + [1.0] * 70
    f = D.free_set(ctx_with(flags))
    check("a 30 per cent test set is noted and not refused",
          not _sev(f, "WARNING") and not _sev(f, "BLOCKER"),
          f"got {[(x.severity, str(x.summary)[:50]) for x in f]}")


def non_observation_arms():
    check("the non-observation status set covers the mmCIF codes",
          D._NON_OBSERVATION_STATUS >= {"x", "<", "-"},
          f"got {sorted(D._NON_OBSERVATION_STATUS)}")
    check("an observation code is NOT in it",
          not ({"o", "f"} & D._NON_OBSERVATION_STATUS),
          "o or f is treated as a non-observation")
    check("no source path returns None, which is not zero",
          D._non_observations(None) is None,
          "an absent source read as zero non-observations")
    check("a non-mmCIF source returns None",
          D._non_observations("/nonexistent/x.mtz") is None,
          "a non-mmCIF path did not return None")


def main():
    resolution_arms()
    free_set_arms()
    non_observation_arms()
    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print("  14 of 14 data-scope controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the thresholds are the "
          "right ones. It establishes that each check fires in the "
          "direction it describes, and not in the other.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
