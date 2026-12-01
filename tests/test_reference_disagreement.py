#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the reference-disagreement discriminator.

The second arm is the discriminating one: a model that does not satisfy
its own dictionary is called a MODEL PROBLEM. Without it the module could
return REFERENCE DISAGREEMENT for everything, the answer that tells a
depositor not to rebuild, and it would be wrong exactly when rebuilding
is the remedy.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from depverdict.ligand import reference as R  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


def write(d, name, atoms, bonds, angles=()):
    """A minimal monomer dictionary. atoms: [(id, element)]."""
    p = pathlib.Path(d) / name
    lines = ["data_comp_list", "loop_", "_chem_comp.id", "LIG",
             "data_comp_LIG", "loop_",
             "_chem_comp_atom.comp_id", "_chem_comp_atom.atom_id",
             "_chem_comp_atom.type_symbol"]
    for a, e in atoms:
        lines.append(f"LIG {a} {e}")
    lines += ["loop_", "_chem_comp_bond.comp_id",
              "_chem_comp_bond.atom_id_1", "_chem_comp_bond.atom_id_2",
              "_chem_comp_bond.value_dist", "_chem_comp_bond.value_dist_esd"]
    for a, b, v, e in bonds:
        lines.append(f"LIG {a} {b} {v} {e}")
    if angles:
        lines += ["loop_", "_chem_comp_angle.comp_id",
                  "_chem_comp_angle.atom_id_1", "_chem_comp_angle.atom_id_2",
                  "_chem_comp_angle.atom_id_3",
                  "_chem_comp_angle.value_angle",
                  "_chem_comp_angle.value_angle_esd"]
        for a, b, c, v, e in angles:
            lines.append(f"LIG {a} {b} {c} {v} {e}")
    p.write_text("\n".join(lines) + "\n")
    return p


ATOMS = [("C1", "C"), ("C2", "C"), ("N1", "N"), ("S1", "S"), ("H1", "H")]
BONDS_OWN = [("C1", "C2", 1.530, 0.015), ("C2", "N1", 1.470, 0.012),
             ("N1", "S1", 1.725, 0.015), ("C1", "H1", 0.980, 0.020)]
ANGLES_OWN = [("C1", "C2", "N1", 110.5, 1.8)]


def main():
    with tempfile.TemporaryDirectory() as td:
        own = write(td, "own.cif", ATOMS, BONDS_OWN, ANGLES_OWN)

        # 1. the model sits on its own target and the archive expects
        #    something else. The remedy is a dictionary, not a rebuild.
        agree = [{"atoms": ["N1", "S1"], "observed": 1.730, "z": 7.59,
                  "report_mean": 1.610, "report_stdev": 0.0158,
                  "chain": "A", "resnum": 401}]
        r = R.classify(agree, own, kind="bond")
        check("a model on its own target is a REFERENCE DISAGREEMENT",
              r["verdict"] == R.REFERENCE_DISAGREEMENT
              and r["rows"][0]["z_vs_own_dictionary"] == 0.33,
              f"{r['verdict']}, z_own={r['rows'][0]['z_vs_own_dictionary']}")

        # 2. The discriminating arm. The model is far from its own target
        #    too, so no dictionary repairs it.
        far = [{"atoms": ["N1", "S1"], "observed": 1.830, "z": 13.9,
                "report_mean": 1.610, "report_stdev": 0.0158,
                "chain": "A", "resnum": 401}]
        r = R.classify(far, own, kind="bond")
        check("a model far from its own target is a MODEL PROBLEM",
              r["verdict"] == R.MODEL_PROBLEM,
              f"{r['verdict']}, z_own={r['rows'][0]['z_vs_own_dictionary']}")

        # 2b. The third case. Outside its own target and between that
        #     target and the archive's: a model that resisted a wrong
        #     restraint, not a misplaced atom. The values are those of a
        #     sulfonamide O=S=O angle restrained to 101.14 degrees where
        #     the archive expects 119.52, refined to 108.01.
        between = [{"atoms": ["C1", "C2", "N1"], "observed": 108.01,
                    "z": -9.48, "report_mean": 119.52, "report_stdev": 1.21,
                    "chain": "A", "resnum": 401}]
        own_loose = write(td, "own_loose.cif", ATOMS, BONDS_OWN,
                          [("C1", "C2", "N1", 101.14, 3.0)])
        r = R.classify(between, own_loose, kind="angle")
        check("outside its own target but between the two references is "
              "its own verdict, not a MODEL PROBLEM",
              r["rows"][0]["verdict"] == R.MODEL_BETWEEN_REFERENCES
              and r["counts"][R.MODEL_PROBLEM] == 0,
              f"{r['rows'][0]['verdict']}, "
              f"z_own={r['rows'][0]['z_vs_own_dictionary']}")
        check("and the overall verdict stays a reference disagreement, "
              "because a dictionary still fixes it",
              r["verdict"] == R.REFERENCE_DISAGREEMENT, r["verdict"])
        check("and the reading says a rebuild would pull it the wrong way",
              "pull those back toward the target" in r["reading"])
        # The far side is still a MODEL PROBLEM: 95 is outside the
        # interval [101.14, 119.52] on the side away from the archive.
        far_side = [{**between[0], "observed": 95.0, "z": -20.0}]
        r = R.classify(far_side, own_loose, kind="angle")
        check("and outside on the side AWAY from the archive is still a "
              "MODEL PROBLEM",
              r["verdict"] == R.MODEL_PROBLEM, r["verdict"])

        # 3. One of each: the worse verdict wins, and both are counted.
        r = R.classify(agree + far, own, kind="bond")
        check("one of each reports MODEL PROBLEM and counts both",
              r["verdict"] == R.MODEL_PROBLEM
              and r["counts"][R.MODEL_PROBLEM] == 1
              and r["counts"][R.REFERENCE_DISAGREEMENT] == 1,
              str(r["counts"]))

        # 4. a flagged bond the dictionary does not define
        absent = [{"atoms": ["C1", "N1"], "observed": 1.50, "z": 3.0,
                   "report_mean": 1.45, "report_stdev": 0.016}]
        r = R.classify(absent, own, kind="bond")
        check("a bond absent from the dictionary is named, not classified",
              r["counts"][R.NOT_IN_DICTIONARY] == 1
              and r["rows"][0]["verdict"] == R.NOT_IN_DICTIONARY)
        # The overall verdict is then not a REFERENCE DISAGREEMENT. With
        # nothing classified, that answer would tell a depositor not to
        # rebuild on the strength of a comparison that was not made.
        check("with nothing classified the verdict is NO VERDICT, not a "
              "reference disagreement",
              r["verdict"] == "NO VERDICT" and r["classified"] == 0
              and "wrong dictionary" in r["reading"], r["verdict"])
        # One classified and one not: the verdict stands on the one, and
        # the other is counted and named rather than dropped.
        r = R.classify(agree + absent, own, kind="bond")
        check("one classified and one not: the verdict rests on the "
              "classified one and the other is named",
              r["verdict"] == R.REFERENCE_DISAGREEMENT
              and r["classified"] == 1 and r["not_classified"] == 1
              and "not in the dictionary" in r["reading"],
              f"{r['verdict']}, {r['classified']}/{r['examined']}")

        # 5. An empty input is not a pass.
        r = R.classify([], own, kind="bond")
        check("no outliers gives NO VERDICT rather than a clean bill",
              r["verdict"] == "NO VERDICT" and r["examined"] == 0
              and "not a statement that the model is clean" in r["reading"])

        # 6. angles go through the same discriminator
        ang = [{"atoms": ["C1", "C2", "N1"], "observed": 111.0, "z": -9.0,
                "report_mean": 117.35, "report_stdev": 0.7}]
        r = R.classify(ang, own, kind="angle")
        check("an angle on its own target is a REFERENCE DISAGREEMENT",
              r["verdict"] == R.REFERENCE_DISAGREEMENT,
              f"{r['verdict']}, z_own={r['rows'][0]['z_vs_own_dictionary']}")

        # 7. a dictionary with no bonds at all cannot classify, and says so
        empty = write(td, "nobonds.cif", ATOMS, [])
        try:
            R.classify(agree, empty, kind="bond")
            check("a dictionary with no bonds refuses", False, "it returned")
        except R.CannotCompare as e:
            check("a dictionary with no bonds refuses rather than passing",
                  "declares no bond" in str(e))

        # 8. The mapping. A candidate naming its atoms differently is
        #    still compared, through the mapping rather than the names.
        cand = write(td, "cand.cif",
                     [("CA", "C"), ("CB", "C"), ("NX", "N"), ("SY", "S"),
                      ("HZ", "H")],
                     [("CA", "CB", 1.486, 0.010), ("CB", "NX", 1.471, 0.009),
                      ("NX", "SY", 1.616, 0.011), ("CA", "HZ", 0.970, 0.020)])
        c = R.compare_candidate(agree, own, cand, kind="bond")
        check("a candidate with different atom names is mapped and compared",
              c["comparable"] == 1 and c["atoms_mapped"] == 4,
              f"comparable={c['comparable']} mapped={c['atoms_mapped']}")
        check("and the candidate closer to the report is named as closer",
              c["closer_to_the_report"]["candidate"] == 1
              and c["mean_deviation_candidate"] < c["mean_deviation_supplied"],
              f"{c['mean_deviation_candidate']} vs "
              f"{c['mean_deviation_supplied']}")

        # 9. a different molecule must refuse rather than compare by name
        other = write(td, "other.cif",
                      [("C1", "C"), ("C2", "C"), ("O1", "O")],
                      [("C1", "C2", 1.50, 0.01), ("C2", "O1", 1.43, 0.01)])
        try:
            R.compare_candidate(agree, own, other, kind="bond")
            check("a different molecule refuses", False, "it compared")
        except R.CannotCompare as e:
            check("a different molecule refuses rather than comparing by name",
                  "not the same molecule" in str(e) or "isomorphism" in str(e))

        # 10. the torsion decomposition
        tors = [{"atoms": ["O1", "C2", "C4", "C5"], "chain": "B", "resnum": 403},
                {"atoms": ["O1", "C2", "C4", "C8"], "chain": "B", "resnum": 403},
                {"atoms": ["O3", "C2", "C4", "C5"], "chain": "B", "resnum": 403},
                {"atoms": ["O3", "C2", "C4", "C8"], "chain": "B", "resnum": 403},
                {"atoms": ["C15", "C13", "C16", "C17"], "chain": "B", "resnum": 403},
                {"atoms": ["C15", "C13", "C16", "N22"], "chain": "B", "resnum": 403},
                {"atoms": ["C04", "C08", "S09", "O11"], "chain": "B", "resnum": 403}]
        d = R.decompose_torsions(tors)
        check("seven torsion outliers decompose to three rotations",
              d["outliers"] == 7 and d["rotations"] == 3,
              f"{d['outliers']} outliers, {d['rotations']} rotations")
        check("and the rotation counted four times is named first",
              d["by_rotation"][0]["counted"] == 4
              and d["by_rotation"][0]["central_bond"] == "C2-C4",
              d["by_rotation"][0]["central_bond"])
        d = R.decompose_torsions([])
        check("no torsion outliers gives NO VERDICT, not a clean bill",
              d["verdict"] == "NO VERDICT"
              and "not a statement that the model has none" in d["reading"])

        # 11. the placeholder esds
        ph = write(td, "placeholder.cif", ATOMS,
                   [("C1", "C2", 1.530, 0.2), ("C2", "N1", 1.470, 0.2),
                    ("N1", "S1", 1.725, 0.2), ("C1", "H1", 0.98, 0.2)])
        e = R.esd_profile(ph)
        check("a dictionary of loose esds is called too loose to restrain",
              e["esds_too_loose_to_restrain"] and "0.2" in e["too_loose_why"],
              e["too_loose_why"][:60])
        e = R.esd_profile(own)
        check("and a dictionary of real varying esds is neither",
              not e["esds_too_loose_to_restrain"]
              and not e["esds_are_uniform"])
        # A uniform but tight esd is a different finding and not a warning.
        # eLBOW writes one value per category, 0.02 Angstrom and 3 degrees,
        # which restrains normally. Such a dictionary is reported as
        # uniform and not as too loose to restrain.
        uni = write(td, "uniform.cif", ATOMS,
                    [(a, b, v, 0.02) for a, b, v, _ in BONDS_OWN],
                    [("C1", "C2", "N1", 110.5, 3.0),
                     ("C2", "N1", "S1", 120.0, 3.0),
                     ("C1", "C2", "S1", 115.0, 3.0),
                     ("H1", "C1", "C2", 109.0, 3.0)])
        e = R.esd_profile(uni)
        check("a uniform but tight esd is reported as uniform",
              e["esds_are_uniform"] and "0.02" in e["uniform_why"],
              e["uniform_why"][:70])
        check("and NOT as too loose to restrain, which it is not",
              not e["esds_too_loose_to_restrain"])
        check("and its reading says it restrains normally",
              "restrains normally" in e["uniform_reading"])
        # The two findings together do not contradict each other. A
        # dictionary of uniform 0.2 is both uniform and too loose, so its
        # uniform reading does not say that it restrains normally.
        e = R.esd_profile(ph)
        check("a uniform AND loose dictionary reports both findings",
              e["esds_too_loose_to_restrain"] and e["esds_are_uniform"])
        check("and the uniform reading does NOT then claim normal restraint",
              "restrains normally" not in e["uniform_reading"],
              e["uniform_reading"][:70])
        check("and it says the single value stands in for every uncertainty",
              "standing in for every" in e["uniform_reading"])

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that the bar of "
          f"{R.OWN_BAR} sigma is the right bar. It is the archive's own bar "
          "against its own reference, and using a different one here would "
          "make the two halves of the comparison incommensurable.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
