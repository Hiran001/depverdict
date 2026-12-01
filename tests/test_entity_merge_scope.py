#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which chains a sequence grouping proposes to merge.

`entity.chains_grouped` clusters chains by sequence identity and compares
the number of clusters with the number of declared protein entities. The
comparison is approximate by design: copies of one entity differ in how
much of each is ordered, so exact string equality would not group them.

The count alone does not say which chains a depositor would have to move.
A cluster whose chains already share a declared entity proposes nothing.
Only a cluster spread across more than one declared entity proposes a
merge. The severity is taken from the second kind, because BLOCKER asserts
that the deposition will be rejected, and a cluster that proposes no
change shows the annotation to be right.

Not established here: that the grouping threshold is right for a
particular assembly. A paralogue pair close enough to cluster is reported
as a WARNING for a person to settle.

Exit status: 0 every control passed, 1 one or more failed.

Run: ./.venv/bin/python -I tests/test_entity_merge_scope.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                   # noqa: E402
from depverdict.checks.registry import Context                   # noqa: E402
from depverdict.checks import entity                             # noqa: E402

BASE = "ACDEFGHIKLMNPQRSTVWY" * 3
AA1to3 = {v: k for k, v in entity.AA3to1.items() if len(k) == 3}
AA1to3["M"] = "MET"

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


class FakeCif:
    """A depositor's file, which declares its sequence.

    These arms simulate a depositor who grouped chains into entities
    wrongly. `entity.chains_grouped` rules only where a depositor
    declared the grouping. A format conversion writes `_entity_poly`
    from the chains it finds, and a finding on that output would
    attribute to the user a grouping the converter chose.

    Measured on one model of each kind: a converted model carries `8`
    `_entity_poly` rows and `0` sequence rows, and a deposition carries
    `1` and `213`. `_entity_poly` alone therefore does not separate
    them. The declared sequence does, and the check keys on it.

    This fixture declares a sequence, so that the arms exercise the
    behaviour for a depositor's file and not the UNCHECKED result a
    conversion receives.
    """

    def __init__(self, rows):
        self._rows = rows

    def column(self, cat, item):
        return []

    def table(self, cat, items):
        if cat == "_entity_poly":
            return self._rows
        if cat == "_entity_poly_seq":
            # one row per residue of the declared sequence, which is
            # what a depositor's file carries
            return [{"entity_id": "1"}] * len(BASE)
        return []


def mutate(seq: str, swaps: dict) -> str:
    out = list(seq)
    for pos, aa in swaps.items():
        out[pos] = aa
    return "".join(out)


def build(chains: dict, entities: list) -> Context:
    """chains = {name: sequence}; entities = [(entity_id, "A,B"), ...]."""
    st, m = gemmi.Structure(), gemmi.Model("1")
    for name, seq in chains.items():
        ch = gemmi.Chain(name)
        for i, c in enumerate(seq, start=1):
            r = gemmi.Residue()
            r.name, r.seqid, r.het_flag = AA1to3[c], gemmi.SeqId(str(i)), "A"
            a = gemmi.Atom()
            a.name, a.element = "CA", gemmi.Element("C")
            r.add_atom(a)
            ch.add_residue(r)
        m.add_chain(ch)
    st.add_model(m)
    rows = [{"entity_id": eid, "type": "polypeptide(L)",
             "pdbx_strand_id": strands} for eid, strands in entities]
    return Context(model_path="m.cif", st=st, cif=FakeCif(rows))


def run(ctx) -> list:
    return entity.chains_grouped(ctx)


def summary(findings) -> str:
    return "; ".join(f"[{f.severity}] {f.summary}" for f in findings) or "none"


# ----------------------------------------------------------- controls ----

def a_correct_pair_does_not_supply_confidence_for_someone_else() -> None:
    """A correctly declared pair does not set the severity for another
    cluster.

    Chains A and B correctly share entity 1. C and D are declared as
    separate entities and differ from each other at one residue in sixty,
    which the approximate grouping merges. That leaves two clusters for
    three entities. The severity is taken from the C/D cluster, which
    crosses an entity boundary, and not from the identical A/B pair,
    which proposes no change. The finding names only C and D.
    """
    C = mutate(BASE, {0: "W", 1: "W", 2: "W", 3: "W"})
    D = mutate(BASE, {0: "W", 1: "W", 2: "W", 3: "F"})
    ctx = build({"A": BASE, "B": BASE, "C": C, "D": D},
                [("1", "A,B"), ("2", "C"), ("3", "D")])
    got = run(ctx)
    check("an already-correct identical pair does not raise a BLOCKER",
          not [f for f in got if f.severity == "BLOCKER"], summary(got))
    check("and the finding names only the chains that cross an entity "
          "boundary",
          got and "C,D" in got[0].evidence and "[A,B]" not in got[0].evidence,
          got[0].evidence[:120] if got else "no finding")


def a_genuine_duplicate_entity_still_blocks() -> None:
    """Two identical chains declared as two entities raise a BLOCKER.

    This is the case the BLOCKER is for, and the one a narrower severity
    rule is most likely to drop.
    """
    ctx = build({"A": BASE, "B": BASE}, [("1", "A"), ("2", "B")])
    got = run(ctx)
    check("two identical chains declared as two entities still raise a "
          "BLOCKER",
          [f for f in got if f.severity == "BLOCKER"], summary(got))
    check("and the finding names both chains and both entities",
          got and "A,B" in got[0].evidence and "1,2" in got[0].evidence,
          got[0].evidence[:120] if got else "no finding")


def similar_but_not_identical_chains_are_a_warning() -> None:
    """A merge proposed on approximate identity is not a confident claim."""
    B = mutate(BASE, {0: "W"})
    ctx = build({"A": BASE, "B": B}, [("1", "A"), ("2", "B")])
    got = run(ctx)
    check("two similar chains declared as two entities are a WARNING, not "
          "a BLOCKER",
          [f for f in got if f.severity == "WARNING"]
          and not [f for f in got if f.severity == "BLOCKER"], summary(got))


def a_correctly_annotated_assembly_is_quiet() -> None:
    ctx = build({"A": BASE, "B": BASE, "C": BASE}, [("1", "A,B,C")])
    got = run(ctx)
    check("chains correctly declared as one entity raise nothing above INFO",
          not [f for f in got if f.severity in ("BLOCKER", "WARNING")],
          summary(got))


def two_genuinely_distinct_entities_are_quiet() -> None:
    other = mutate(BASE, {i: "W" for i in range(0, 30)})
    ctx = build({"A": BASE, "B": other}, [("1", "A"), ("2", "B")])
    got = run(ctx)
    check("two different molecules declared as two entities raise nothing "
          "above INFO",
          not [f for f in got if f.severity in ("BLOCKER", "WARNING")],
          summary(got))


def main() -> int:
    for fn in (a_correct_pair_does_not_supply_confidence_for_someone_else,
               a_genuine_duplicate_entity_still_blocks,
               similar_but_not_identical_chains_are_a_warning,
               a_correctly_annotated_assembly_is_quiet,
               two_genuinely_distinct_entities_are_quiet):
        fn()
    bad = results.count(False)
    print(f"\n  {results.count(True)} of {len(results)} entity merge-scope "
          f"controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the grouping threshold is "
          "right for any particular assembly. It establishes which clusters "
          "the severity may be taken from, not where the boundary between "
          "one molecule and two should sit, and a paralogue pair close "
          "enough to cluster is reported as a WARNING for a human to "
          "settle.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
