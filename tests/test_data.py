#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.data.free_set and data.resolution.

The controls assert the values each check returns, so a check whose body
returned an empty list would fail here.

For `free_set`: a flag column holding a single value withholds nothing and
is a BLOCKER, not a test set of 100 per cent. The test-set fraction is
stated as a fraction of the reflections that carry a flag, and reflections
that carry none are counted and reported.

For `resolution`: a reflection file extending beyond the refinement limit
is reported at INFO, and one that stops short of the limit the header
states is a WARNING.

Run: ./.venv/bin/python -I tests/test_data.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402
import numpy as np  # noqa: E402

from depverdict.checks import data as D  # noqa: E402
from depverdict.checks.registry import (  # noqa: E402
    BLOCKER, INFO, UNCHECKED, WARNING, Context)

CELL = (80.0, 80.0, 120.0, 90.0, 90.0, 120.0)


def mtz_with(flags, resolution_cols=True):
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    mtz.add_column("FREE", "I")
    n = len(flags)
    arr = np.zeros((n, 4), dtype="float32")
    # Real, varied indices, so that resolution_high() is finite and the
    # resolution comparison is the branch exercised.
    rng = np.random.default_rng(20261103)
    arr[:, 0] = rng.integers(0, 20, n)
    arr[:, 1] = rng.integers(0, 20, n)
    arr[:, 2] = rng.integers(1, 20, n)
    arr[:, 3] = flags
    mtz.set_data(arr)
    # Without this the resolution limits stay unset and
    # resolution_high() is non-finite, which exercises a different
    # branch than the one these controls are for.
    mtz.update_reso()
    return mtz


def mtz_with_cols(named, n):
    """An MTZ carrying the named flag columns, each of length n.

    `named` is an ordered list of (label, values). A nan value is written as
    a missing number, which is the form a flag takes in a reflection file
    after a merge or format conversion has dropped it.
    """
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    for label, _ in named:
        mtz.add_column(label, "I")
    arr = np.zeros((n, 3 + len(named)), dtype="float32")
    rng = np.random.default_rng(20261104)
    arr[:, 0] = rng.integers(0, 20, n)
    arr[:, 1] = rng.integers(0, 20, n)
    arr[:, 2] = rng.integers(1, 20, n)
    for i, (_, values) in enumerate(named):
        arr[:, 3 + i] = values
    mtz.set_data(arr)
    mtz.update_reso()
    return mtz


def ctx_for(flags):
    return Context(model_path="t.cif", mtz=mtz_with(flags))


def ctx_cols(named, n):
    return Context(model_path="t.cif", mtz=mtz_with_cols(named, n))


def main() -> int:
    fails, checks = [], 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    # 1. A single-valued flag column withheld nothing, so it is a BLOCKER
    #    and not a test set of 100 per cent.
    out = D.free_set(ctx_for(np.zeros(200)))
    check("a flag column with one value is a BLOCKER, not a 100% pass",
          any(x.severity == BLOCKER and "single value" in x.summary
              for x in out),
          f"got {[(x.severity, x.summary[:50]) for x in out]}")

    # 2. The control must be able to pass: an ordinary 5% test set is fine.
    flags = np.ones(200)
    flags[:10] = 0
    out = D.free_set(ctx_for(flags))
    check("an ordinary 5% test set produces no BLOCKER and no WARNING",
          all(x.severity == INFO for x in out),
          f"got {[(x.severity, x.summary[:60]) for x in out]}")

    # 3. And it must state the denominator it used.
    check("the INFO line says the fraction is of FLAGGED reflections",
          any("flagged reflections" in x.summary for x in out))

    # 4. Unflagged reflections are counted and reported, not silently
    #    dropped from the denominator.
    flags = np.ones(200)
    flags[:10] = 0
    flags[100:] = np.nan
    out = D.free_set(ctx_for(flags))
    check("reflections with no flag value are reported, not dropped",
          any(x.severity == WARNING and "carry no free-R flag" in x.summary
              for x in out),
          f"got {[(x.severity, x.summary[:60]) for x in out]}")

    # 5. A missing flag column is a BLOCKER.
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
    mtz.add_dataset("d")
    arr = np.zeros((10, 3), dtype="float32")
    arr[:, 0] = np.arange(1, 11)
    mtz.set_data(arr)
    out = D.free_set(Context(model_path="t.cif", mtz=mtz))
    check("no free-R flag column at all is still a BLOCKER",
          any(x.severity == BLOCKER and "no free-R flag column" in x.summary
              for x in out),
          f"got {[(x.severity, x.summary[:50]) for x in out]}")

    # 6. A test set under 2% is warned about.
    flags = np.ones(2000)
    flags[:10] = 0          # 0.5%
    out = D.free_set(ctx_for(flags))
    check("a test set under 2% is still a WARNING",
          any(x.severity == WARNING and "test set is only" in x.summary
              for x in out),
          f"got {[(x.severity, x.summary[:50]) for x in out]}")

    # 7. A flag column that holds no value for any reflection withheld
    #    nothing, so the file identifies no test set. Silence here would
    #    read as a check that ran and found nothing, and the verdict would
    #    be READY over a file with no test flags.
    out = D.free_set(ctx_cols([("FREE", np.full(200, np.nan))], 200))
    check("a flag column holding no value for any reflection is a BLOCKER, "
          "not silence",
          any(x.severity == BLOCKER and "no value for any reflection"
              in x.summary for x in out),
          f"got {[(x.severity, x.summary[:70]) for x in out]}")

    # 8. Two conditions produce that identical state, and a reflection file
    #    cannot separate them. The finding names both readings and states
    #    its denominator.
    ev = " ".join(x.evidence for x in out)
    check("the BLOCKER states the denominator and keeps the two readings of "
          "an empty flag column apart",
          "0 of 200" in ev and "conversion" in ev
          and "without a test set" in ev,
          f"got evidence {ev[:160]!r}")

    # 9. A file with no reflections holds no flag values for that reason
    #    alone, which establishes nothing about a test set. UNCHECKED, so
    #    the verdict is INCOMPLETE: neither a claim about the test set nor
    #    silence.
    out = D.free_set(ctx_cols([("FREE", np.zeros(0))], 0))
    check("a reflection file with no reflections is UNCHECKED, not a test-set "
          "verdict and not silence",
          bool(out) and all(x.severity == UNCHECKED for x in out)
          and any("not examined" in x.summary for x in out),
          f"got {[(x.severity, x.summary[:70]) for x in out]}")

    # 10. Negative control for arms 7 and 8: a name-matching column with no
    #     values does not block a file whose flags sit in another column of
    #     the same name family. Blocking on the first match alone would
    #     raise a BLOCKER against a correct file.
    flags = np.ones(200)
    flags[:10] = 0
    out = D.free_set(ctx_cols([("FREE", np.full(200, np.nan)),
                               ("FreeR_flag", flags)], 200))
    check("flags in a second name-matching column are used rather than "
          "blocked on the empty first",
          not any(x.severity == BLOCKER for x in out)
          and any(x.severity == INFO and "FreeR_flag" in x.summary
                  for x in out),
          f"got {[(x.severity, x.summary[:70]) for x in out]}")

    # 11 onwards. data.resolution. These arms assert the values the
    #    function returns, because an assertion that it returns a list
    #    could not fail.
    def res_ctx(model_res):
        st = gemmi.Structure()
        st.cell = gemmi.UnitCell(*CELL)
        st.spacegroup_hm = "P 21 21 21"
        st.resolution = model_res
        return Context(model_path="t.cif", st=st, mtz=mtz_with(np.ones(50)))

    data_res = mtz_with(np.ones(50)).resolution_high()

    # The two directions are different facts and only one is a defect.
    # This fixture sets the header worse than the data, so the deposited
    # reflection file extends beyond the refinement limit. That is what
    # the archive asks a depositor to do, and the header is correct
    # there: measured over the 174 paired entries of the released
    # cohort, 18 of 18 firings of an absolute comparison are in this
    # direction and none in the other.
    #
    # The expectation is therefore INFO, and the arm below covers the
    # direction that is a defect: a file that does not reach the limit
    # the header claims was used.
    out = D.resolution(res_ctx(data_res + 0.5))
    check("data extending beyond the refinement limit is not warned",
          not any(x.severity in (WARNING, BLOCKER) for x in out)
          and any("extends beyond" in x.summary for x in out),
          f"got {[(x.severity, x.summary[:60]) for x in out]}")

    # A refinement cannot have used data the deposition does not carry.
    out = D.resolution(res_ctx(max(0.1, data_res - 0.5)))
    check("a file that does not reach the header's limit is a WARNING",
          any(x.severity == WARNING and "does not reach" in x.summary
              for x in out),
          f"got {[(x.severity, x.summary[:60]) for x in out]}")

    out = D.resolution(res_ctx(data_res))
    check("a model header agreeing with the data is not warned",
          all(x.severity == INFO for x in out)
          and any("consistent" in x.summary for x in out),
          f"got {[(x.severity, x.summary[:60]) for x in out]}")

    out = D.resolution(res_ctx(0.0))
    check("with no resolution in the model header it does NOT claim they "
          "are consistent",
          out and all("consistent" not in x.summary for x in out)
          and any("NOT compared" in x.summary for x in out),
          f"got {[(x.severity, x.summary[:70]) for x in out]}")

    print(f"\n  {checks - len(fails)} of {checks} data controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether the test set was genuinely "
          "withheld during refinement. Nothing in a reflection file can "
          "establish that; the flags can be regenerated after the fact and "
          "look identical.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
