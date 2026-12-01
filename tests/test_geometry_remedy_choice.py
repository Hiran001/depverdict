#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the ligand-geometry remedy decision.

The central arms are the three recommendations, `new_dictionary`,
`rebuild` and `explain`. The recommendation is the sentence a depositor
acts on, and the three situations have opposite remedies, so each arm
asserts that the recommendation follows the measurement. A decision
that recommended `new_dictionary` whichever way the measurement came
out would read as advice without being derived from the data.

Not assessed: whether a recommendation is the right advice for a real
deposition.

Every arm also runs the record through `present.verify`, which ties the
prose to the record: a figure in the rendered text with no measurement
behind it fails there rather than reaching a reader.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from depverdict.advise import present  # noqa: E402
from depverdict.advise.reference import geometry_remedy_choice  # noqa: E402
from depverdict.ligand import reference as R  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_reference_disagreement import write, ATOMS, BONDS_OWN, ANGLES_OWN  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def verified(ch, label):
    """Render it and tie the prose to the record, as the package requires."""
    prose = present.render(ch)
    v = present.verify(ch, prose)
    ok = v.get("ok", v.get("verified", False))
    check(f"{label}: the prose's figures all come from the record",
          bool(ok), str(v)[:150] if not ok else f"{len(prose)} chars")
    return prose


ON_TARGET = {"atoms": ["N1", "S1"], "observed": 1.730, "z": 7.59,
             "report_mean": 1.610, "report_stdev": 0.0158,
             "chain": "A", "resnum": 401}
OFF_TARGET = {"atoms": ["N1", "S1"], "observed": 1.830, "z": 13.9,
              "report_mean": 1.610, "report_stdev": 0.0158,
              "chain": "A", "resnum": 401}


def main():
    with tempfile.TemporaryDirectory() as td:
        own = write(td, "own.cif", ATOMS, BONDS_OWN, ANGLES_OWN)
        cand = write(td, "cand.cif",
                     [("CA", "C"), ("CB", "C"), ("NX", "N"), ("SY", "S"),
                      ("HZ", "H")],
                     [("CA", "CB", 1.486, 0.010), ("CB", "NX", 1.471, 0.009),
                      ("NX", "SY", 1.616, 0.011), ("CA", "HZ", 0.970, 0.020)])

        # 1. nothing flagged: no decision. The absence of a decision does
        #    not state that the geometry is clean.
        check("no flagged geometry produces no decision",
              geometry_remedy_choice({"bond": [], "angle": []}, own) is None)

        # 2. on target, with a measured candidate -> change the dictionary
        ch = geometry_remedy_choice({"bond": [ON_TARGET]}, own,
                                    candidate=cand, candidate_name="AceDRG",
                                    component="LIG")
        check("on target with a closer candidate recommends the dictionary",
              ch["recommendation"] == "new_dictionary",
              str(ch["recommendation"]))
        check("and its reasoning says a rebuild would move atoms already on "
              "their targets",
              "already on their targets" in (ch["because"] or ""))
        verified(ch, "new_dictionary")

        # 3. off target -> rebuild, even with a closer candidate available.
        #    This arm shows that the decision does not follow whichever
        #    candidate it is handed.
        ch = geometry_remedy_choice({"bond": [OFF_TARGET]}, own,
                                    candidate=cand, candidate_name="AceDRG",
                                    component="LIG")
        check("off target recommends a rebuild even with a closer candidate",
              ch["recommendation"] == "rebuild", str(ch["recommendation"]))
        check("and says no change of dictionary repairs it",
              "no change of dictionary repairs" in (ch["because"] or ""))
        verified(ch, "rebuild")

        # 3c. An item between the two references does not recommend a
        #     rebuild, and counts as a cost of rebuilding rather than a
        #     reason for it.
        own_loose = write(td, "own_loose.cif", ATOMS, BONDS_OWN,
                          [("C1", "C2", "N1", 101.14, 3.0)])
        BETWEEN = {"atoms": ["C1", "C2", "N1"], "observed": 108.01,
                   "z": -9.48, "report_mean": 119.52, "report_stdev": 1.21,
                   "chain": "A", "resnum": 401}
        ch = geometry_remedy_choice({"angle": [BETWEEN]}, own_loose,
                                    component="LIG")
        check("an item between the two references does not recommend a "
              "rebuild",
              ch["recommendation"] != "rebuild",
              str(ch["recommendation"]))
        rebuild = [o for o in ch["options"] if o["key"] == "rebuild"][0]
        pulled = [c for c in rebuild["costs"]
                  if "pull BACK" in c.get("label", "")]
        check("and it is a COST of rebuilding, counted",
              pulled and pulled[0].get("value") == 1,
              str(pulled[0].get("value") if pulled else "absent"))
        check("and the question's evidence says a rebuild would pull it back",
              any("pull them back" in w for w in ch["why_asked"]))
        verified(ch, "between references")

        # 4. on target with no candidate -> explain, because a switch of
        #    dictionary would have no measured benefit
        ch = geometry_remedy_choice({"bond": [ON_TARGET]}, own,
                                    component="LIG")
        check("on target with no candidate recommends explaining",
              ch["recommendation"] == "explain", str(ch["recommendation"]))
        check("and names the unmeasured benefit as the reason not to switch",
              "unmeasured benefit" in (ch["because"] or ""))
        prose = verified(ch, "explain")
        check("the unmeasured benefit is rendered as a declared absence",
              "no candidate dictionary was supplied" in prose)

        # 5. The five categories. With no torsion rows the record says
        #    three of the five are unexamined, because a copy can exceed
        #    the archive's bar on torsions alone.
        labels = [g["label"] for g in ch["not_measured_but_bears_on_it"]]
        check("with no torsion rows the gap names the unexamined categories",
              any("torsion" in l for l in labels), str(labels))

        # 6. with torsion rows, the decomposition reaches the record and the
        #    decision says no option addresses them
        tors = [{"atoms": ["O1", "C2", "C4", "C5"], "chain": "B", "resnum": 403},
                {"atoms": ["O3", "C2", "C4", "C5"], "chain": "B", "resnum": 403},
                {"atoms": ["C15", "C13", "C16", "N22"], "chain": "B", "resnum": 403}]
        ch = geometry_remedy_choice({"bond": [ON_TARGET]}, own,
                                    candidate=cand, candidate_name="AceDRG",
                                    torsion_outliers=tors, component="LIG")
        why = " ".join(ch["why_asked"])
        check("torsion rows reach the question's own evidence",
              "2 rotation(s)" in why and "not addressed by any option" in why,
              why[-90:])
        flabels = [f["label"] for f in ch["facts"]]
        check("and the rotation count is a fact with a source",
              "distinct rotations they describe" in flabels, str(flabels))
        verified(ch, "with torsions")

        # 7. the record offers three options, each with its costs, and
        #    leaves the decision to the depositor
        check("three options, each with a key and costs",
              len(ch["options"]) == 3
              and all(o["costs"] for o in ch["options"]))
        check("and the record says the decision is not the package's",
              ch["whose_decision"] == "the depositor"
              and "is not the package's" in ch["this_is_not_a_verdict"])

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether the recommendation is the "
          "right advice for a real deposition. It checks that the "
          "recommendation follows the measurement, which is a different "
          "and smaller claim.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
