#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Reflection columns are identified, and refused when they are not.

A match on column type alone has three outcomes that complete a
refinement and report nothing. Each is refused here:

* **An amplitude from one dataset paired with a sigma from another.** An MTZ
  may hold several datasets. Pairing across them weights every reflection by
  an uncertainty that does not belong to it.
* **A free set taken from an arbitrary integer column.** A batch number, an
  image number and a run index are all type `I`. Refining against one of
  them as the test set destroys the single statistic a depositor reads as
  held out.
* **A choice made where none was forced.** Two columns of the right type
  with nothing to tell them apart are not resolved by taking the first.

Both directions are asserted. An ordinary single-dataset file still resolves
without an argument, so the rule does not replace a wrong answer with no
answer.

Run: ./.venv/bin/python -I tests/test_reflection_columns.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                                  # noqa: E402
from depverdict.refine.refmac import (RefmacFailed,             # noqa: E402
                                    detect_columns)

results = []
SRC = HERE / "synthetic" / "synthetic.mtz"


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def built(path: pathlib.Path, spec) -> pathlib.Path:
    """An MTZ carrying the columns named in `spec`.

    spec: [(label, type, dataset_id, value_fn)] beyond H K L. Each
    value_fn is given the synthetic source file, so a column can carry
    that file's own reflection data.
    """
    src = gemmi.read_mtz_file(str(SRC))
    m = gemmi.Mtz(with_base=True)
    m.cell = src.cell
    m.spacegroup = src.spacegroup
    for i in {d for _l, _t, d, _f in spec}:
        m.add_dataset(f"d{i}")
    import numpy as np
    n = src.nreflections
    data = [src.column_with_label("H").array,
            src.column_with_label("K").array,
            src.column_with_label("L").array]
    for lab, typ, ds, fn in spec:
        m.add_column(lab, typ, dataset_id=ds)
        data.append(np.asarray(fn(src, n), dtype="float32"))
    m.set_data(np.vstack(data).T.astype("float32"))
    m.write_to_file(str(path))
    return path


def main() -> int:
    if not SRC.exists():
        print(f"{SRC} is absent. NOT A PASS: this control did not run.")
        return 2
    import numpy as np
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_cols_"))
    try:
        f = lambda s, n: s.column_with_label("F").array
        q = lambda s, n: s.column_with_label("SIGF").array
        flag = lambda s, n: s.column_with_label("FreeR_flag").array
        batch = lambda s, n: np.arange(1, n + 1)

        # 1. The ordinary file still resolves, with no argument.
        got = detect_columns(str(SRC))
        check("a single-dataset file resolves",
              got["FP"] == "F" and got["SIGFP"] == "SIGF"
              and got["FREE"] == "FreeR_flag",
              f"{ {k: v for k, v in got.items() if not k.startswith('_')} }")

        # 2. A sigma in another dataset is not paired with the amplitude.
        p = built(root / "crossed.mtz",
                  [("FP", "F", 2, f), ("SIGFP", "Q", 1, q),
                   ("FreeR_flag", "I", 2, flag)])
        try:
            got = detect_columns(str(p))
            check("a sigma from another dataset is not paired", False,
                  f"chose SIGFP {got.get('SIGFP')!r} from dataset "
                  f"{got['_datasets'].get(got.get('SIGFP'))}")
        except RefmacFailed as exc:
            check("a sigma from another dataset is not paired", True,
                  str(exc)[:58])

        # 3. An arbitrary integer column is not taken as the free set.
        p = built(root / "batch.mtz",
                  [("FP", "F", 1, f), ("SIGFP", "Q", 1, q),
                   ("BATCH_NUMBER", "I", 1, batch)])
        got = detect_columns(str(p))
        check("a counter is not taken as the free set",
              got.get("FREE") is None,
              f"chose {got.get('FREE')!r}")
        check("and the reason it was rejected is recorded",
              any("BATCH_NUMBER" in r
                  for r in got["_how"].get("FREE_rejected", [])),
              "; ".join(got["_how"].get("FREE_rejected", []))[:60])

        # 4. A real flag in the same position is taken, so the rule is not
        #    refusing every integer column.
        p = built(root / "goodflag.mtz",
                  [("FP", "F", 1, f), ("SIGFP", "Q", 1, q),
                   ("TEST_SET", "I", 1, flag)])
        got = detect_columns(str(p))
        check("a flag-shaped column IS taken as the free set",
              got.get("FREE") == "TEST_SET", f"chose {got.get('FREE')!r}")

        # 5. Two candidates with nothing to choose between them is a
        #    refusal.
        p = built(root / "ambiguous.mtz",
                  [("FOO", "F", 1, f), ("BAR", "F", 1, f),
                   ("SIGFP", "Q", 1, q)])
        try:
            got = detect_columns(str(p))
            check("an ambiguous amplitude is refused", False,
                  f"chose {got.get('FP')!r}")
        except RefmacFailed as exc:
            check("an ambiguous amplitude is refused",
                  "ambiguous" in str(exc) and "FOO" in str(exc)
                  and "BAR" in str(exc), str(exc)[:58])
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a resolved column holds the "
          "data it is labelled with. The checks are on dataset coherence "
          "and on the shape of a flag's values, not on whether the "
          "amplitudes are this crystal's.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
