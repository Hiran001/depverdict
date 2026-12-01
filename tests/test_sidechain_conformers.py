#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A side chain is a bond graph with conformers, not an ordered list of names.

Two properties are held here. Without either, correct input would receive a
wrong verdict:

* **A branch is not read as a chain.** ILE's atoms are CB, CG1, CG2, CD1. CG2
  is on the other branch from CD1, so a routine that walked the list and
  stopped at the first weak atom would report that density ends at CG1 when
  CG2 is weak, while CD1 sits in 2.0 sigma on the branch it never reached.

* **The verdict does not depend on row order.** With ALA CB at 2.0 sigma in
  conformer A and 0.1 sigma in conformer B, a lookup keyed by atom name alone
  would keep whichever row came last, so swapping two lines of the coordinate
  file would move the verdict between well ordered and side chain absent on
  identical evidence.

Both directions are tested, because a routine that ignored the density
entirely would pass an order-independence test on its own. A name-keyed
lookup is defined here as a negative control and is required to show the
order dependence the test is meant to detect.

Run: ./.venv/bin/python -I tests/test_sidechain_conformers.py
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                                     # noqa: E402
from depverdict.diagnose import density as D                       # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


class Maps:
    """Density read from a table keyed by position, for controlled input."""

    def __init__(self, by_pos, default=3.0):
        self.by_pos, self.default = by_pos, default

    def at(self, pos):
        return self.by_pos.get((round(pos.x, 3), round(pos.y, 3),
                                round(pos.z, 3)), self.default), 0.0


def residue(name, atoms):
    """atoms: [(atom_name, altloc, sigma)] in the order given."""
    r = gemmi.Residue()
    r.name = name
    r.seqid = gemmi.SeqId(1, " ")
    table = {}
    for i, (an, alt, sig) in enumerate(atoms):
        a = gemmi.Atom()
        a.name = an
        if alt:
            a.altloc = alt
        a.element = gemmi.Element("N" if an.startswith("N") else
                                  "O" if an.startswith("O") else
                                  "S" if an.startswith("S") else "C")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.b_iso, a.occ = 30.0, 1.0
        r.add_atom(a)
        table[(float(i), 0.0, 0.0)] = sig
    return r, Maps(table)


BACKBONE = [("N", "", 3.0), ("CA", "", 3.0), ("C", "", 3.0), ("O", "", 3.0)]


def name_keyed_verdict(res, maps, threshold=D.WEAK):
    """A lookup keyed on atom name alone, in which the last row read wins.

    The negative control: it is required to give different verdicts for
    the two row orders.
    """
    rows = {}
    for a in res:
        if a.name in D.MAINCHAIN:
            continue
        rows[a.name] = maps.at(a.pos)[0]          # name alone: last row wins
    cb = rows.get("CB")
    return "sidechain_absent" if cb is not None and cb < threshold \
        else "well_ordered"


def main() -> int:
    # 1. The bond table names the same atoms as the order table.
    missing = sorted(set(D.SIDECHAIN_ORDER) - set(D.SIDECHAIN_BONDS))
    mismatch = []
    for rn, order in D.SIDECHAIN_ORDER.items():
        edges = D.SIDECHAIN_BONDS.get(rn, [])
        named = {x for e in edges for x in e} - {"CB"}
        want = set(order) - {"CB"}
        if named != want:
            mismatch.append(f"{rn}: {sorted(named ^ want)}")
    check("every residue type has a bond table over its own atoms",
          not missing and not mismatch,
          f"missing {missing}; mismatched {mismatch}" if (missing or mismatch)
          else f"{len(D.SIDECHAIN_BONDS)} residue types")

    # 2. The ILE branch. CG2 weak, CD1 strong, on the other branch.
    res, m = residue("ILE", BACKBONE + [("CB", "", 2.0), ("CG1", "", 2.0),
                                        ("CG2", "", 0.1), ("CD1", "", 2.0)])
    sup = D.sidechain_support(res, m)["conformers"][""]
    by = {a["atom"]: a for a in sup["atoms"]}
    check("a weak ILE CG2 bounds its own branch only",
          sup["unsupported_atoms"] == ["CG2"]
          and by["CD1"]["joined_to_CB_through_density"] is True,
          f"unsupported {sup['unsupported_atoms']}, CD1 joined "
          f"{by['CD1']['joined_to_CB_through_density']}")
    a = D.assess(res, m, model_mean_b=30.0)
    check("and the recommendation does not say density ends before CD1",
          "CD1" not in a["recommendation"],
          f"verdict {a['verdict']}")

    # 3. The altloc case, both orders.
    ala_ab = BACKBONE + [("CB", "A", 2.0), ("CB", "B", 0.1)]
    ala_ba = BACKBONE + [("CB", "B", 0.1), ("CB", "A", 2.0)]
    r1, m1 = residue("ALA", ala_ab)
    r2, m2 = residue("ALA", ala_ba)
    s1 = D.sidechain_support(r1, m1)
    s2 = D.sidechain_support(r2, m2)
    check("both conformations are reported, not one",
          sorted(s1["conformers"]) == ["A", "B"],
          f"conformers {sorted(s1['conformers'])}")
    check("conformer A supported and conformer B not",
          s1["conformers"]["A"]["cb_supported"] is True
          and s1["conformers"]["B"]["cb_supported"] is False)
    v1 = D.assess(r1, m1, model_mean_b=30.0)
    v2 = D.assess(r2, m2, model_mean_b=30.0)
    check("the verdict does not depend on which conformer is listed first",
          v1["verdict"] == v2["verdict"],
          f"{v1['verdict']} and {v2['verdict']}")
    check("and the disagreement between conformers is stated",
          v1["conformers_disagree"] is True
          and any("alternate conformations" in n for n in v1["notes"]))

    # 4. The negative control. The name-keyed lookup gives a different
    #    verdict for each order.
    old1 = name_keyed_verdict(r1, m1)
    old2 = name_keyed_verdict(r2, m2)
    check("the name-keyed lookup IS order-dependent here",
          old1 != old2, f"{old1} against {old2} on the same evidence")

    # 5. Every permutation of a branched residue gives one answer.
    atoms = [("CB", "", 2.0), ("CG1", "", 2.0), ("CG2", "", 0.1),
             ("CD1", "", 2.0)]
    seen = set()
    for perm in itertools.permutations(atoms):
        r, mm = residue("ILE", BACKBONE + list(perm))
        got = D.assess(r, mm, model_mean_b=30.0)
        seen.add(json.dumps({"verdict": got["verdict"],
                             "unsupported": got["unsupported_sidechain_atoms"],
                             "support": got["sidechain_support"]},
                            sort_keys=True))
    check("all 24 row permutations of an ILE give one identical result",
          len(seen) == 1, f"{len(seen)} distinct result(s)")

    # 6. A ring stays joined through its second path.
    ring = BACKBONE + [("CB", "", 2.0), ("CG", "", 2.0), ("CD1", "", 0.1),
                       ("CD2", "", 2.0), ("CE1", "", 2.0), ("CE2", "", 2.0),
                       ("CZ", "", 2.0)]
    r, mm = residue("PHE", ring)
    sup = D.sidechain_support(r, mm)["conformers"][""]
    by = {x["atom"]: x for x in sup["atoms"]}
    check("one weak PHE ring atom does not detach the rest of the ring",
          by["CE1"]["joined_to_CB_through_density"] is True
          and sup["unsupported_atoms"] == ["CD1"],
          f"CE1 joined {by['CE1']['joined_to_CB_through_density']}, "
          f"unsupported {sup['unsupported_atoms']}")

    # 7. A component with no bond table makes no connectivity claim.
    r, mm = residue("UNK", BACKBONE + [("CB", "", 2.0), ("CX", "", 0.1)])
    sup = D.sidechain_support(r, mm)
    check("an unknown component reports density and no connectivity",
          sup["bond_table"] is False
          and all(x["joined_to_CB_through_density"] is None
                  for x in sup["conformers"][""]["atoms"]))

    # 8. A component with no CB is not a side chain the map failed to
    #    support. A nucleotide and an unusual residue both reach this, and
    #    reading an absent atom as an unsupported one would call their side
    #    chains absent on every entry that carries one.
    nuc = BACKBONE + [("C1'", "", 2.0), ("N9", "", 2.0), ("C8", "", 2.0)]
    r, mm = residue("DA", nuc)
    got = D.assess(r, mm, model_mean_b=30.0)
    check("a component with no CB and supported atoms is not called absent",
          got["verdict"] != "sidechain_absent", f"verdict {got['verdict']}")
    sup = D.sidechain_support(r, mm)["conformers"][""]
    check("and its cb_supported is None rather than False",
          sup["cb_supported"] is None
          and sup["any_atom_supported"] is True)
    # And the converse: with every atom weak it is reported as absent.
    r, mm = residue("DA", BACKBONE + [("C1'", "", 0.1), ("N9", "", 0.1),
                                      ("C8", "", 0.1)])
    got = D.assess(r, mm, model_mean_b=30.0)
    check("and with every atom weak it is still reported as absent",
          got["verdict"] == "sidechain_absent", f"verdict {got['verdict']}")

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether an unsupported atom should be "
          "removed. Density at an atom's current coordinates does not "
          "distinguish a misplaced atom from a disordered one, and nothing "
          "here establishes a decision rule for either.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
