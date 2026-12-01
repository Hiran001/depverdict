#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is any row the validation-report reader returns not a residue of the model?

The registered condition on outlier lists guards against a contaminated
line that satisfies the row pattern, occupies one of the declared slots, and
pushes a genuine outlier out of the returned list. That hazard concerns the
rows the reader keeps, not the surplus, and it is decidable directly: every
kept row names a chain and a residue number, and the model either carries
that residue or it does not.

A kept row naming a residue the model does not carry is contamination, or a
reading error, and either way the returned list is wrong. A kept list whose
every row is a residue of the model has not been displaced by a line that
only resembles a row. A displacing row drawn from another table of the same
report would also be a real residue, so the measurement bounds the hazard
and does not remove it.

One coordinate file is supplied, through `DEPVERDICT_WORKED_MODEL`, and every
report of the series is compared against it. The reports of a deposition
history do not all describe the same file, because the atom count moves, so
a mismatch can come from the model rather than from the row. A report the
reader refuses, which includes one whose lists do not reconcile with their
declared counts, or for which it returns no outlier lists, is counted as
unchecked rather than as agreeing.

Run: python3 -I bench/measure_declared_row_plausibility.py
Exit 0 measured, 1 a kept row is not in the model, 2 could not run or no
row was compared.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: The validation-report series is read from a `depverdict-paper` checkout,
#: looked for beside this repository and then in the home directory.
#: `DEPVERDICT_PAPER` overrides both. An absent record is reported as absent
#: and the run is NOT A PASS: the script measures a corpus, and whether the
#: corpus is present is a property of the checkout.
def _series_record() -> pathlib.Path:
    env = os.environ.get("DEPVERDICT_PAPER")
    roots = ([pathlib.Path(env).expanduser()] if env else []) + [
        ROOT.parent / "depverdict-paper",
        pathlib.Path("~/depverdict-paper").expanduser(),
    ]
    rel = pathlib.Path("artefacts") / "series" / "validation_series.json"
    for r in roots:
        if (r / rel).is_file():
            return r / rel
    return roots[0] / rel


SERIES = _series_record()


#: The coordinate file the reports describe belongs to an unreleased
#: structure and is not in this repository. The caller supplies it through
#: `DEPVERDICT_WORKED_MODEL`, and without it the script reports NOT A PASS.
#: There is no default, because a default would name a file and its
#: directory on one machine.
def _worked_model() -> pathlib.Path | None:
    env = os.environ.get("DEPVERDICT_WORKED_MODEL")
    return pathlib.Path(env).expanduser() if env else None


MODEL = _worked_model()
OUT = ROOT / "bench" / "declared_row_plausibility.json"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    try:
        import gemmi
        from depverdict.diagnose import valreport_pdf as vp
    except ImportError as exc:
        print(f"could not import: {exc}. NOT A PASS.")
        return 2
    if MODEL is None:
        print("DEPVERDICT_WORKED_MODEL is unset, so no coordinate file was "
              "offered and no row could be compared against a model. The "
              "file is not in this repository. NOT A PASS: nothing was "
              "checked.")
        return 2
    if not MODEL.exists():
        print(f"{MODEL} is absent, so no row could be compared against a "
              f"model. NOT A PASS: nothing was checked.")
        return 2
    if not SERIES.exists():
        print(f"{SERIES} is absent. NOT A PASS.")
        return 2
    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    present = {(ch.name, str(res.seqid.num)): res.name
               for mdl in st for ch in mdl for res in ch}
    print(f"  model {MODEL.name}: {len(present)} residue(s) over "
          f"{len({c for c, _ in present})} chain(s)")

    rows = json.loads(SERIES.read_text())["reports"]
    seen: dict = {}
    for r in rows:
        p = pathlib.Path(r["path"])
        if p.exists():
            seen.setdefault(hashlib.sha256(p.read_bytes())
                            .hexdigest()[:16], r)

    out, bad_total, checked_total = [], 0, 0
    for dg, r in sorted(seen.items(), key=lambda kv: kv[1]["label"]):
        try:
            res = vp.outliers(r["path"])
        except Exception as exc:                            # noqa: BLE001
            print(f"  {r['label']:28s} UNREADABLE, "
                  f"{type(exc).__name__}: not checked")
            out.append({"label": r["label"], "digest": dg,
                        "checked": False,
                        "why": f"{type(exc).__name__}: {exc}"[:160]})
            continue
        bad, checked = [], 0
        lists = res.get("outliers")
        if not isinstance(lists, dict):
            print(f"  {r['label']:28s} the reader returned no `outliers` "
                  f"mapping, so NOTHING was compared for it")
            out.append({"label": r["label"], "digest": dg, "checked": False,
                        "why": "the reader returned no `outliers` mapping"})
            continue
        for name, items in lists.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                ch, num = it.get("chain"), str(it.get("resnum") or "")
                if ch is None or not num:
                    continue
                checked += 1
                key = (ch, re.sub(r"[A-Za-z]$", "", num))
                have = present.get(key)
                if have is None:
                    bad.append({"list": name, "chain": ch, "resnum": num,
                                "resname": it.get("resname"),
                                "why": "no such residue in the model"})
                elif it.get("resname") and have != it.get("resname"):
                    bad.append({"list": name, "chain": ch, "resnum": num,
                                "resname": it.get("resname"),
                                "model_has": have,
                                "why": "the model carries a different "
                                       "component at this position"})
        bad_total += len(bad)
        checked_total += checked
        out.append({"label": r["label"], "digest": dg, "checked": True,
                    "rows_checked": checked, "rows_not_in_the_model": bad})
        print(f"  {r['label']:28s} {checked:4d} row(s) kept, "
              f"{len(bad):2d} not in the model"
              + (f"  <- {bad[:2]}" if bad else ""))

    payload = {"reports": out, "model": str(MODEL),
               # The model is recorded by digest as well as by path. The
               # path names a file on one machine and this artefact is not
               # tracked, so the digest is what lets another record state
               # which model a figure rests on without naming it.
               "model_sha256_16":
                   hashlib.sha256(MODEL.read_bytes()).hexdigest()[:16],
               "rows_checked": checked_total,
               "rows_not_in_the_model": bad_total,
               "reports_checked": sum(1 for r in out if r.get("checked")),
               "reports_not_checked": sum(1 for r in out
                                          if not r.get("checked")),
               "what_this_establishes":
                   "whether any row the reader returns names a residue the "
                   "coordinate model does not carry. It does NOT establish "
                   "that the returned list is COMPLETE: a genuine outlier "
                   "displaced by a plausible-looking row from elsewhere "
                   "would be absent without any row here being wrong. It "
                   "also compares every report against one coordinate file, "
                   "and the atom count moves across the history, so a "
                   "mismatch may be the model rather than the row."}
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"\n  wrote {OUT.relative_to(ROOT)}")
    print(f"  {checked_total} kept row(s) across "
          f"{payload['reports_checked']} report(s), "
          f"{payload['reports_not_checked']} not checked")
    if checked_total == 0:
        print(f"  => NOT A PASS. No row was compared against the model, so "
              f"this establishes nothing about any returned list. "
              f"{payload['reports_checked']} report(s) were read and each "
              f"yielded no row to check, which is a defect in this "
              f"measurement or in the reader, not a clean result.")
        return 2
    if bad_total:
        print(f"  => {bad_total} kept row(s) name a residue the model does "
              f"not carry, so a returned list has been displaced or "
              f"misread.")
        return 1
    print(f"  => every kept row names a residue the model carries. No "
          f"returned list has been displaced by a line that merely looks "
          f"like a row. This bounds the hazard and does not remove it: a "
          f"displacing row drawn from another table of the same report "
          f"would also be a real residue.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
