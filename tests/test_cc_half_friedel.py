#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The Friedel-mate correlation: measured, named, and attributed.

A depositor who supplies only a merged reflection file leaves CC-half
unmeasurable by the usual route, and the structure then carries no
data-quality statistic. `I(+)` and `I(-)` are each merged from their
own observations, so they form two half-sets whenever the anomalous
signal is negligible.

Three properties are asserted.

  - The figure is not a bound on a random-halves CC-half, in either
    direction, and the record says so. On constructed observations with
    error correlated between mates the figure reads `0.9998` where 50
    random half splits of the same data give `0.167`-`0.214`, so it can
    exceed the quantity it might be taken to bound. The record names it
    a Friedel-mate correlation and not a CC-half.
  - The noise expectation for `mean |dI| / sigma` is `sqrt(2/pi)`,
    `0.798`, not `1.0`. A threshold at 1.0 under-calls real signal.
  - Provenance. A figure computed here is not attributed to
    `_reflns_shell.pdbx_CC_half`, which is the depositor's own table and
    which a merged file commonly does not carry. The source travels
    with the value, so a derived figure is not read as a stated one.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import gemmi                                             # noqa: E402
    from depverdict.data.unmerged import cc_half_from_friedel  # noqa: E402
    from depverdict.checks.data import _from_cc_half           # noqa: E402
except Exception as exc:                                     # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def write_mtz(path, *, anomalous=True, n=600, anom_frac=0.0, seed=7):
    """A merged MTZ, optionally with Friedel mates that disagree."""
    import random
    rnd = random.Random(seed)
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    m.set_cell_for_all(gemmi.UnitCell(60, 60, 60, 90, 90, 90))
    m.add_dataset("data")
    labels = ["IMEAN", "SIGIMEAN"]
    if anomalous:
        labels += ["I(+)", "SIGI(+)", "I(-)", "SIGI(-)"]
    types = {"IMEAN": "J", "SIGIMEAN": "Q", "I(+)": "K", "SIGI(+)": "M",
             "I(-)": "K", "SIGI(-)": "M"}
    for lab in labels:
        m.add_column(lab, types[lab])
    rows = []
    h = k = l = 1
    for i in range(n):
        h += 1
        if h > 12:
            h, k = 1, k + 1
        if k > 12:
            k, l = 1, l + 1
        base = 1000.0 * rnd.random() + 50.0
        sig = max(1.0, 0.05 * base)
        # The two mates differ by error, plus a controlled anomalous term.
        anom = anom_frac * base
        ip = base + rnd.gauss(0, sig) + anom / 2
        im = base + rnd.gauss(0, sig) - anom / 2
        row = [h, k, l, base, sig]
        if anomalous:
            row += [ip, sig, im, sig]
        rows.append(row)
    # gemmi wants a 2-D float32 array, one row per reflection.
    import numpy as np
    m.set_data(np.array(rows, dtype="float32"))
    m.write_to_file(str(path))
    return str(path)


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    td = pathlib.Path(tempfile.mkdtemp())

    # 1. MEASURED on a file carrying Friedel mates.
    p = write_mtz(td / "anom.mtz", anomalous=True)
    r = cc_half_from_friedel(p, shells=4, min_n=20)
    check("a merged file with Friedel mates is MEASURED",
          r.get("state") == "MEASURED", str(r.get("why") or r.get("state")))
    check("and it returns shells",
          bool(r.get("shells")), f"{len(r.get('shells') or [])} shell(s)")

    # 2. NOT MEASURED without them, which is not a pass.
    p2 = write_mtz(td / "plain.mtz", anomalous=False)
    r2 = cc_half_from_friedel(p2, shells=4, min_n=20)
    check("a file with no anomalous pairs is NOT MEASURED",
          r2.get("state") == "NOT MEASURED", str(r2.get("state")))
    check("and it says why rather than returning an empty pass",
          bool(r2.get("why")), str(r2))
    check("and it returns no shells to be mistaken for a result",
          not r2.get("shells"), str(r2.get("shells")))

    # 3. The record says the figure is not a bound, and the reason
    # travels with the figure.
    check("the figure is NOT declared a lower bound",
          r.get("is_lower_bound") is False, str(r.get("is_lower_bound")))
    check("and the record carries the reason it is not a bound",
          bool(r.get("bound_retracted")),
          str(r.get("bound_retracted"))[:80])
    check("and the text says it is not a CC-half",
          "NOT a CC-half" in (r.get("what_this_is") or "")
          or "not a CC-half" in (r.get("what_this_is") or ""),
          (r.get("what_this_is") or "")[:80])
    check("and the text does not claim a bound",
          "LOWER BOUND" not in (r.get("what_this_is") or "").upper(),
          (r.get("what_this_is") or "")[:80])

    # 4. The noise expectation is sqrt(2/pi), not 1.0.
    want = math.sqrt(2.0 / math.pi)
    check("the noise expectation is sqrt(2/pi), not 1.0",
          abs((r.get("noise_expectation_dI_over_sigma") or 0) - want) < 0.01,
          f"got {r.get('noise_expectation_dI_over_sigma')}, want {want:.3f}")

    # 5. A real anomalous signal is flagged.
    p3 = write_mtz(td / "strong.mtz", anomalous=True, anom_frac=0.6, seed=11)
    r3 = cc_half_from_friedel(p3, shells=4, min_n=20)
    check("a strong anomalous difference is flagged",
          (r3.get("n_shells_with_anomalous_signal") or 0) > 0,
          f"{r3.get('n_shells_with_anomalous_signal')} flagged")
    # The negative control: noise alone is not flagged, which
    # distinguishes the flag from one that fires on every file.
    check("and a file differing only by error is NOT flagged",
          (r.get("n_shells_with_anomalous_signal") or 0) == 0,
          f"{r.get('n_shells_with_anomalous_signal')} flagged on noise")

    # 6. The provenance travels with the value.
    shells = [{"d_high": 2.0, "cc_half": 0.9}]
    default = _from_cc_half(shells)
    stated = " ".join((f.evidence or "") for f in default)
    check("with no source given it names the depositor's table",
          "_reflns_shell.pdbx_CC_half" in stated, stated[:90])

    mine = _from_cc_half(shells, src="COMPUTED HERE from Friedel mates")
    text = " ".join((f.evidence or "") for f in mine)
    check("a caller-stated source REPLACES it",
          "COMPUTED HERE" in text, text[:90])
    check("and the depositor's table is NOT claimed for a computed figure",
          "the depositor's own data-collection statistics" not in text,
          text[:110])

    # 7. The caller as well as the function. The arms above pin
    #    `_from_cc_half`, and the attribution is set at the call, in
    #    the check. This arm runs the check on a merged file with no
    #    stated CC-half and asserts that the finding attributes the
    #    figure to this machine.
    try:
        from depverdict.checks.registry import Context
        from depverdict.checks import data as _D
        from depverdict.cif import Cif
        model = ROOT / "tests" / "synthetic" / "synthetic.cif"
        if not model.is_file():
            print("  NOT APPLICABLE  the caller arm: tests/synthetic is "
                  "absent, so the check could not be run end to end. "
                  "This is not a pass.")
        else:
            st = gemmi.read_structure(str(model))
            ctx = Context(model_path=str(model), st=st, cif=Cif(str(model)))
            ctx.sf_path = p            # the anomalous fixture from arm 1
            ctx.mtz = gemmi.read_mtz_file(p)
            fs = _D.resolution_supported(ctx)
            ev = " ".join((f.evidence or "") + " " + (f.summary or "")
                          for f in fs)
            check("the CHECK reports a computed figure as computed",
                  "COMPUTED HERE" in ev or "Friedel" in ev, ev[:110])
            check("and does not attribute it to the depositor's table",
                  "the depositor's own data-collection statistics"
                  not in ev, ev[:110])
    except Exception as exc:                                  # noqa: BLE001
        check("the caller arm ran", False,
              f"{type(exc).__name__}: {exc}")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the figure equals a "
          "random-halves CC-half. It establishes that it is measured "
          "where one can be formed, declared not to be a bound, reported as "
          "NOT MEASURED where it cannot, and attributed to whoever "
          "actually produced it.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
