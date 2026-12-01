#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the locally installed evaluator reproduce the report's outlier set?

An operation that corrects a flagged residue is accepted against some
criterion. Where that criterion is not the one the validation report applied,
an operation can satisfy it and still be flagged. A planarity correction
accepted against a restraint library whose planes stop at a monomer boundary
is one such case, because the report's planes span two residues. The question
is therefore settled before an operation is written against the evaluator.

The rotamer and Ramachandran classes are evaluated by the archive's pipeline
with MolProbity. If the MolProbity programs installed here reproduce a
report's outlier set residue for residue, then an operation accepted by them
is accepted, for those classes, against the criterion the depositor is judged
on.

The comparison is made residue by residue, on chain, residue number,
alternate conformation and residue name. Equal counts over different members
would pass a count comparison and refute the claim, so the sets are compared
and both one-sided differences are recorded.

Scope. Agreement on the entries measured here is not agreement in general:
the archive's pipeline pins a MolProbity version and a library version, and a
local install is a different build. The record carries the software lines
found in each report and the version of the local evaluator, and the number
of pairs measured is printed with the result.

The two programs do not take the model in the same way.
`molprobity.rotalyze` accepts `model=PATH`. `molprobity.ramalyze` accepts the
same string, prints it back in its PHIL summary, and then exits 1 with
"0 model(s) found": the path is taken as a parameter and never opened. The
model is therefore passed positionally, which both read. Every call checks
the return code, and a non-zero one is recorded as an error rather than as an
empty outlier list.

Usage: ./.venv/bin/python -I bench/measure_molprobity_agreement.py
           [MODEL REPORT ...]
Pairs are read from the command line and from
`bench/molprobity_agreement_pairs.tsv` where that file exists.
Exit 0 measured, 2 no pair was given or the pairs file could not be read.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from depverdict import ccp4                                     # noqa: E402
from depverdict.geometry import rotamer
from depverdict.diagnose import valreport_pdf                   # noqa: E402

OUT = HERE / "molprobity_agreement.json"

#: Report class to program. The programs print one row per residue as
#: `CHAIN NUM NAME:field:...`, and the only thing read from a row here is
#: whether it says OUTLIER.
PROGRAMS = {
    "rotamer": "molprobity.rotalyze",
    "ramachandran": "molprobity.ramalyze",
}

#: Where a standing list of pairs may be declared, one per line as
#: `label<TAB>model<TAB>report`. The file is not tracked, because a pair
#: names a model and a report on the machine that holds them and some of
#: those are unreleased. Pairs may also be given on the command line.
PAIRS_FILE = HERE / "molprobity_agreement_pairs.tsv"


def pairs_from(argv_pairs: list) -> tuple:
    """(pairs, where they came from). Each pair is (label, model, report).

    `main` uses a pair only if both files are present. A missing one is
    named and counted, so that the denominator in the summary is the number
    of pairs measured and not the number listed.
    """
    out, source = [], []
    for i in range(0, len(argv_pairs) - 1, 2):
        out.append((f"pair {i // 2 + 1}", argv_pairs[i], argv_pairs[i + 1]))
    if out:
        source.append("the command line")
    if PAIRS_FILE.exists():
        for n, line in enumerate(PAIRS_FILE.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            bits = [x.strip() for x in line.split("\t") if x.strip()]
            if len(bits) != 3:
                raise ValueError(
                    f"{PAIRS_FILE.name}:{n}: expected "
                    f"label<TAB>model<TAB>report and got {len(bits)} "
                    f"field(s). Nothing was measured.")
            out.append(tuple(bits))
        source.append(str(PAIRS_FILE.name))
    return out, source


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def program_outliers(program: str, model: pathlib.Path) -> tuple:
    """The outlier set a MolProbity program reports, or an error.

    The model is passed positionally, because `model=PATH` is read by
    rotalyze and not by ramalyze. A non-zero return code gives `None` and
    the error, never an empty set.
    """
    r, how = ccp4.run([program, str(model), "outliers_only=True"],
                      timeout=3600)
    if r.returncode != 0:
        return None, {"program": program, "returncode": r.returncode,
                      "stderr_tail": r.stderr[-400:], "entry": how}
    out = set()
    for line in r.stdout.splitlines():
        if "OUTLIER" not in line or line.startswith(("residue:", "SUMMARY")):
            continue
        head = line.split(":")[0].split()
        if len(head) != 3:
            continue
        # The residue field goes through the shared splitter. The
        # evaluator prefixes the alternate conformation to the residue name
        # (`BGLU`), and the whole field read as the component would match
        # no row of the report.
        from depverdict.geometry.rotamer import split_comp
        _al, _cp = split_comp(head[2])
        out.add((head[0], int(head[1]), _al, _cp))
    return out, {"program": program, "returncode": 0, "entry": how,
                 "n": len(out)}


def report_software(report: pathlib.Path) -> list:
    """The software a validation report says produced it.

    A report lists its own versions, so the comparison between a local
    program and the one the archive ran is a measurement rather than an
    assumption. Returned as the lines found, so an absence is visible.
    """
    text = valreport_pdf.to_text(str(report))
    import re as _re
    out = []
    m = _re.search(r"were used in the production of this report:(.{0,400})",
                   _re.sub(r"\s+", " ", text))
    if m:
        for part in _re.split(r"[,;]", m.group(1)):
            part = part.strip()
            if ":" in part and len(part) < 90:
                out.append(part)
    return out


def report_outliers(report: pathlib.Path, cls: str) -> tuple:
    d = valreport_pdf.outliers(str(report))
    rows = d["outliers"].get(cls, [])
    # A report names the conformation in its own column when there is
    # one; where it does not, the blank altloc is the right key and the
    # comparison below is between like and like.
    got = {(str(f["chain"]).strip(), int(f["resnum"]),
            str(f.get("altloc", "") or "").strip().upper(),
            str(f["resname"]).strip().upper()) for f in rows}
    return got, d.get("accounting", {}).get(cls)


def main(argv=()) -> int:
    try:
        pairs, source = pairs_from(list(argv))
    except ValueError as exc:
        print(f"{exc}")
        return 2
    if not pairs:
        print(f"No model/report pair was given. Pass them as "
              f"MODEL REPORT [MODEL REPORT ...], or list them in "
              f"{PAIRS_FILE.name} as label<TAB>model<TAB>report.\n"
              f"NOT A PASS: nothing was measured, and an empty result here "
              f"is not a statement that the evaluator agrees with anything.")
        return 2
    print(f"  {len(pairs)} pair(s) declared, from {', '.join(source)}")
    results, skipped = [], []
    for label, m, rp in pairs:
        mp, rpp = pathlib.Path(m), pathlib.Path(rp)
        if not (mp.exists() and rpp.exists()):
            skipped.append({"label": label, "model_present": mp.exists(),
                            "report_present": rpp.exists()})
            continue
        row = {"label": label, "model": str(mp), "model_sha256_16": sha(mp),
               "report": str(rpp), "report_sha256_16": sha(rpp),
               "report_software": report_software(rpp),
               "local_evaluator_version": rotamer.evaluator_version(),
               "classes": {}}
        for cls, prog in PROGRAMS.items():
            got, meta = program_outliers(prog, mp)
            rep, acct = report_outliers(rpp, cls)
            if got is None:
                row["classes"][cls] = {
                    "state": "program failed, so NOTHING was measured and "
                             "an empty outlier list would be a false zero",
                    "program_error": meta,
                    "report_flags": len(rep),
                    "report_reader_accounting": acct}
                continue
            union = got | rep
            row["classes"][cls] = {
                "state": "measured",
                "program": meta,
                "program_outliers": len(got),
                "report_flags": len(rep),
                "report_reader_accounting": acct,
                "in_both": sorted(list(x) for x in (got & rep)),
                "program_only": sorted(list(x) for x in (got - rep)),
                "report_only": sorted(list(x) for x in (rep - got)),
                "jaccard": (len(got & rep) / len(union)) if union else None,
            }
        results.append(row)

    out = {
        "pairs_measured": len(results),
        "pairs_skipped": skipped,
        "entries": results,
        "what_this_does_not_establish": (
            "agreement in general. The archive's pipeline pins a MolProbity "
            "version and a rotamer and Ramachandran library version, and a "
            "report states neither, so a local install is a different build "
            "evaluated against the same published criterion rather than the "
            "same binary. Agreement is measured on the entries listed here "
            "and the count of them is reported beside it."),
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True))

    print(f"  {len(results)} pair(s) measured, {len(skipped)} skipped")
    for row in results:
        print(f"\n  {row['label']}  model {row['model_sha256_16']}  "
              f"report {row['report_sha256_16']}")
        for cls, c in row["classes"].items():
            if c["state"] != "measured":
                print(f"    {cls:14s} NOT MEASURED: "
                      f"{c['program_error']['program']} exited "
                      f"{c['program_error']['returncode']}")
                continue
            print(f"    {cls:14s} program {c['program_outliers']:3d}   "
                  f"report {c['report_flags']:3d}   both "
                  f"{len(c['in_both']):3d}   jaccard "
                  f"{c['jaccard']:.3f}" if c["jaccard"] is not None else "")
            if c["program_only"] or c["report_only"]:
                print(f"      program only {c['program_only']}")
                print(f"      report only  {c['report_only']}")
    for s in skipped:
        print(f"    SKIPPED {s['label']}: model_present="
              f"{s['model_present']} report_present={s['report_present']}")
    print(f"\n  wrote {OUT}")
    print("  WHAT THIS DOES NOT ESTABLISH: agreement in general. "
          "The version the archive ran is not stated in a report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
