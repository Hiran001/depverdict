#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Can an angle be told to span a polymer link from its atom names alone?

An angle that spans a peptide or phosphodiester bond is restrained by a
LINK record, and its three atoms do not all belong to one residue. A
one-residue restraint written for such an angle restrains a different
angle: on a real entry, a non-bonded O...N triple toward a target twelve
degrees away. The route that writes restraints therefore has to
recognise these angles.

The archive marks them with the `link` attribute of its `angle-outlier`
elements, and the package uses that where a report carries it. A report
read from PDF has no such attribute, and a rule on atom names is then
the only means available. This script measures that rule.

The candidate rule, fixed before the measurement:

  PROTEIN   both `N` and `C` are among the three atoms and the vertex is
            not `CA`. Within one residue `N` and `C` are not bonded, so
            an angle carrying both with any vertex other than `CA` cannot
            lie inside a residue. `N-CA-C` is tau, which is intra-residue,
            and the vertex condition is what keeps it out.
  NUCLEIC   both `P` and `O3'` are among the three atoms. Within one
            nucleotide those two are five bonds apart, so no angle holds
            both.

Measured: over every angle-outlier row in the corpus, the rule's answer
against the archive's own `link` attribute. Both error directions are
counted and named, because they cost different things: a row the rule
misses is restrained wrongly, and a row the rule invents is a correction
declined that could have been made.

Scope. The result does not extend to a link kind the corpus does not
contain. The kinds present are listed in the record, so that the
coverage can be read from it.

    ./.venv/bin/python -I bench/measure_link_angle_rule.py
Exit 0 when reports were read, 2 when none is present. A corpus in which
no row carries a link attribute also exits 0, and the output states that
the run is NOT A PASS as evidence.
"""
from __future__ import annotations

import collections
import gzip
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "bench" / "reports"
OUT = ROOT / "bench" / "link_angle_rule.json"

BACKBONE = {"N", "C"}
PHOSPHO = {"P", "O3'"}


def rule(atoms: list) -> bool:
    """The candidate rule, defined once so that the measurement tests one
    thing."""
    if not atoms or len(atoms) != 3:
        return False
    s = {str(a).strip() for a in atoms}
    vertex = str(atoms[1]).strip()
    if BACKBONE <= s and vertex != "CA":
        return True
    return PHOSPHO <= s


def main() -> int:
    paths = sorted(REPORTS.glob("*.xml.gz"))
    if not paths:
        print("no report under %s. NOT A PASS: nothing measured." % REPORTS)
        return 2

    n_rows = n_link = 0
    agree_link = agree_plain = 0
    missed = collections.Counter()      # archive says link, rule says no
    invented = collections.Counter()    # rule says link, archive is silent
    link_kinds = collections.Counter()
    reports_with_any_link = 0

    for p in paths:
        try:
            with gzip.open(p, "rb") as fh:
                root = ET.parse(fh).getroot()
        except Exception as exc:                            # noqa: BLE001
            print("  %s unreadable: %s" % (p.name, exc))
            continue
        saw_link = False
        for el in root.iter("angle-outlier"):
            a = el.get("atoms")
            atoms = [x for x in (a.split(",") if a else []) if x]
            if len(atoms) != 3:
                for k in ("atom0", "atom1", "atom2"):
                    if el.get(k):
                        atoms.append(el.get(k))
            if len(atoms) != 3:
                continue
            n_rows += 1
            link = el.get("link")
            said = rule(atoms)
            label = "-".join(x.strip() for x in atoms)
            if link:
                saw_link = True
                n_link += 1
                link_kinds[label] += 1
                if said:
                    agree_link += 1
                else:
                    missed[label] += 1
            else:
                if said:
                    invented[label] += 1
                else:
                    agree_plain += 1
        if saw_link:
            reports_with_any_link += 1

    rec = {
        "generator": str(pathlib.Path(__file__).relative_to(ROOT)),
        "reports": len(paths),
        "reports_carrying_any_link_attribute": reports_with_any_link,
        "angle_rows": n_rows,
        "rows_the_archive_calls_a_link": n_link,
        "rule_agrees_on_a_link": agree_link,
        "rule_agrees_on_a_non_link": agree_plain,
        "rule_missed": sum(missed.values()),
        "rule_missed_by_framing": dict(missed.most_common()),
        "rule_invented": sum(invented.values()),
        "rule_invented_by_framing": dict(invented.most_common()),
        "link_framings_present": dict(link_kinds.most_common()),
        "rule": ("both N and C among the atoms with a vertex other than "
                 "CA, or both P and O3' among the atoms"),
        "what_this_cannot_establish": (
            "that the rule holds for a link kind this corpus does not "
            "contain. The framings it does contain are listed."),
    }
    OUT.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")

    print("reports %d, of which %d carry a link attribute at all"
          % (len(paths), reports_with_any_link))
    print("angle rows %d, the archive calls %d of them a link"
          % (n_rows, n_link))
    print("  rule agrees on a link     : %d" % agree_link)
    print("  rule MISSED               : %d  %s"
          % (sum(missed.values()), dict(missed.most_common(6))))
    print("  rule INVENTED             : %d  %s"
          % (sum(invented.values()), dict(invented.most_common(6))))
    print("  framings the archive links: %s"
          % dict(link_kinds.most_common(10)))
    print()
    if n_link == 0:
        print("READING: no row in this corpus carries a link attribute, so "
              "the rule was compared against nothing and this run "
              "establishes neither direction. NOT A PASS as evidence.")
        return 0
    if not missed and not invented:
        print("READING: the rule and the archive agree on every row of "
              "this corpus, in both directions.")
    elif not missed:
        print("READING: the rule catches every link the archive names and "
              "calls %d further row(s) a link that the archive does not. "
              "Those are corrections declined, not wrong restraints."
              % sum(invented.values()))
    else:
        print("READING: the rule MISSES %d row(s) the archive calls a "
              "link. Each of those would be written as a one-residue "
              "restraint on atoms that are not one residue's."
              % sum(missed.values()))
    print("wrote %s" % OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
