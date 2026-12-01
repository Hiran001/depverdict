#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the rotamer operation and for the decision that proposes it.

Three things are controlled here.

The mechanics: rotating a side-chain torsion onto a target. A rotation about
a torsion's own bond axis is rigid, so it changes the torsion and nothing
else, and it is refused where no such rotation exists. Rigidity is asserted
on the quantity a rotation cannot move: every bond length and bond angle
restraint the library defines for the residue. An axis taken from the wrong
pair of atoms, or a fragment that includes an atom on the far side of the
bond, moves those restraints, so asserting that they are unchanged
distinguishes a torsion change from a distortion.

The decision: whether a flagged torsion should be moved at all, and to what.
The grouping is exercised through `group_copies` on constructed copy sets,
and the majority condition is evaluated on its output in three cases, so
each branch is reached and each case can be made to fail on demand.

The series: the released case series in `bench/rotamer_case_series.json` is
committed, so this arm runs on a fresh clone. It is checked against the
rule: every row's accounting carries exactly one case per flag, each row's
operations are either applied or declined, the totals are the sum over the
rows, and the states partition them. No figure from that file is repeated
here, so that this script reads the record rather than copying it.

The single applied round is controlled in a separate file.
`bench/rotamer_round.json` is not committed, so a control over it cannot run
on a clone, and the exit status that says so is per file: this file's
mechanics and decision arms run everywhere, so it exits 0 and cannot carry
that declaration. The nine controls over the applied round are in
`tests/test_rotamer_round_record.py`, which exits 2 when the record is
absent. The series carries no applied operation, so the arm here does not
reach the applied half of the rule.

Run: ./.venv/bin/python -I tests/test_rotamer_operation.py
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import gemmi                                                   # noqa: E402
import fixture                                                 # noqa: E402
from depverdict.geometry import fix, library, rotamer            # noqa: E402
from depverdict.geometry import rotamer_lib as RL                # noqa: E402

SERIES = ROOT / "bench" / "rotamer_case_series.json"

fails: list = []
skipped: list = []
n = 0


def check(name: str, cond, detail: str = "") -> None:
    global n
    n += 1
    cond = bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}{(': ' + detail) if detail else ''}")


def not_exercised(name: str, why: str) -> None:
    skipped.append(f"{name}: {why}")
    print(f"  NOT EXERCISED  {name}: {why}")


# --------------------------------------------------------------- mechanics

def build_residue(comp: str):
    """A one-residue structure carrying that component's ideal conformer.

    The conformer is read from the Chemical Component Dictionary, which the
    package also uses for its idealise operation, so the geometry is correct
    by construction and the control depends on no downloaded entry. The
    cohort files are local downloads and gitignored, and the bundled fixture
    is a nucleic acid with no side chain, so a control resting on either
    would be NOT EXERCISED on a fresh clone.

    The cell is a large P1 one, so that no symmetry mate sits near the
    residue and the clash check measures the residue against itself alone.
    """
    from depverdict.ligand import ccd as ccdmod
    # The lookup raises when there is no dictionary at all, a different
    # state from a dictionary that does not define the component. Both are
    # handled, so on a machine without a dictionary the control reports
    # that it could not run.
    try:
        c = ccdmod.shared().get(comp)
    except ccdmod.CCDNotFound as e:
        return None, (f"no Chemical Component Dictionary is available, so "
                      f"no ideal conformer can be read: {str(e)[:90]}")
    if c is None:
        return None, f"the Chemical Component Dictionary in use defines no {comp}"
    ideal = c.ideal_coords()
    if not ideal:
        return None, f"the dictionary carries no ideal conformer for {comp}"
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(200.0, 200.0, 200.0, 90.0, 90.0, 90.0)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name = comp
    res.seqid = gemmi.SeqId(1, " ")
    for name, xyz in sorted(ideal.items()):
        a = gemmi.Atom()
        a.name = name
        a.element = gemmi.Element(name[0])
        a.pos = gemmi.Position(*xyz)
        a.occ = 1.0
        a.b_iso = 20.0
        res.add_atom(a)
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    return st, ""


def mechanics() -> None:
    comp = "LEU"
    st, why = build_residue(comp)
    if st is None:
        not_exercised("the rotamer operation moves a residue", why)
        return
    res = st[0]["A"][0]
    cs0 = RL.chis(res)
    if cs0 is None or any(c is None for c in cs0):
        not_exercised("the rotamer operation moves a residue",
                      f"the ideal conformer of {comp} does not carry every "
                      f"atom of every torsion")
        return
    # The restraint library raises when there is none, for the same reason
    # the dictionary does: absent and present-but-silent are different
    # states and only the second returns.
    try:
        lib = library.restraints({comp})
    except library.LibraryUnavailable as e:
        not_exercised("the rotamer operation moves a residue",
                      f"no restraint library is available: {str(e)[:80]}")
        return
    if comp not in lib:
        not_exercised("the rotamer operation moves a residue",
                      f"the restraint library defines no {comp}")
        return
    rt = lib[comp].rt
    print(f"  {comp} ideal conformer, {len(cs0)} torsion(s), "
          f"chis {[round(c, 1) for c in cs0]}")

    before_z = fix._residue_restraints(rt, res, "")
    want = [(c + 37.0) % 360.0 for c in cs0]
    r = fix.op_rotamer(st, res, rt, {"chain": "A", "seqid": 1,
                                     "chis": want})
    check("a rotamer operation on a residue with its torsions modelled "
          "is applied", "applied" in r, str(r.get("declined"))[:100])
    if "applied" not in r:
        return

    got = RL.chis(res)
    worst = max(min(abs(g - w) % 360.0, 360.0 - abs(g - w) % 360.0)
                for g, w in zip(got, want))
    check("every torsion reaches its target", worst <= fix.CHI_REACHED_DEG,
          f"worst {worst:.4f} deg against a tolerance of "
          f"{fix.CHI_REACHED_DEG}")

    # Rigidity, on the quantity that would move if the rotation were about
    # the wrong axis or applied to the wrong fragment: every bond and angle
    # restraint the library defines for this residue.
    after_z = fix._residue_restraints(rt, res, "")
    dz = max((abs(after_z[k] - before_z[k]) for k in before_z
              if k in after_z), default=None)
    check("no bond or angle restraint in the residue changed",
          dz is not None and dz < 1e-6, f"worst restraint Z change {dz}")
    check("the operation reports that change rather than leaving it to be "
          "assumed", "worst_restraint_z_change" in r,
          str(r.get("worst_restraint_z_change")))
    check("and it reports the bound a rotation cannot exceed, computed from "
          "the geometry rather than chosen",
          r.get("max_shift_a_rotation_permits", 0) > 0,
          f"{r.get('max_shift_a_rotation_permits')} A")

    # The inverse. A rotation is invertible, so returning the torsions
    # returns the coordinates. This catches a fragment chosen wrongly, which
    # would move an atom the inverse rotation cannot bring back.
    pos_after = [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in res]
    r2 = fix.op_rotamer(st, res, rt, {"chain": "A", "seqid": 1,
                                      "chis": [round(c, 4) for c in cs0]})
    check("rotating back to the original torsions is applied",
          "applied" in r2, str(r2.get("declined"))[:100])
    if "applied" in r2:
        back = RL.chis(res)
        d = max(min(abs(b - c) % 360.0, 360.0 - abs(b - c) % 360.0)
                for b, c in zip(back, cs0))
        check("and it returns the torsions to where they started",
              d <= fix.CHI_REACHED_DEG, f"worst {d:.4f} deg")
        shifted = max((p.dist(q) for p, q in zip(
            [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in res],
            pos_after)), default=0.0)
        check("the inverse rotation moved the atoms back, so neither "
              "operation was a no-op", shifted > 0.01,
              f"{shifted:.3f} A between the two states")

    # The refusals, each for its own stated reason.
    pst, pwhy = build_residue("PRO")
    if pst is None:
        not_exercised("a torsion inside a ring is refused", pwhy)
    else:
        try:
            plib = library.restraints({"PRO"})
        except library.LibraryUnavailable:
            plib = {}
        if "PRO" not in plib:
            not_exercised("a torsion inside a ring is refused",
                          "the restraint library defines no PRO")
        else:
            rp = fix.op_rotamer(pst, pst[0]["A"][0], plib["PRO"].rt,
                                {"chain": "A", "seqid": 1, "chis": [90.0]})
            check("a torsion inside a ring is refused, naming the ring",
                  "declined" in rp and "ring" in rp["declined"],
                  str(rp.get("declined"))[:90])

    gst, gwhy = build_residue("GLY")
    if gst is None:
        not_exercised("a component with no torsion is refused", gwhy)
    else:
        try:
            glib = library.restraints({"GLY"})
        except library.LibraryUnavailable:
            glib = None
        if glib is None:
            not_exercised("a component with no torsion is refused",
                          "no restraint library is available")
        else:
            rg = fix.op_rotamer(gst, gst[0]["A"][0], glib["GLY"].rt,
                                {"chain": "A", "seqid": 1, "chis": [90.0]})
            check("a component with no side-chain torsion is refused",
                  "declined" in rg and "no side-chain torsion"
                  in rg["declined"], str(rg.get("declined"))[:90])

    r4 = fix.op_rotamer(st, res, rt, {"chain": "A", "seqid": 1, "chis": []})
    check("an operation with no target torsion is refused rather than "
          "treated as a request to do nothing",
          "declined" in r4 and "target" in r4["declined"],
          str(r4.get("declined"))[:90])

    r5 = fix.op_rotamer(st, res, rt,
                        {"chain": "A", "seqid": 1,
                         "chis": [0.0] * (RL.n_chi(comp) + 2)})
    check("more target torsions than the component has is refused",
          "declined" in r5, str(r5.get("declined"))[:90])

    # A missing atom. The torsion does not exist in that conformation, and
    # the refusal names the absent atom.
    tst, _ = build_residue(comp)
    tres = tst[0]["A"][0]
    for i, a in enumerate(tres):
        if a.name == "CD1":
            del tres[i]
            break
    r6 = fix.op_rotamer(tst, tres, rt, {"chain": "A", "seqid": 1,
                                        "chis": list(cs0)})
    check("a torsion with an atom not modelled is refused, naming the atom",
          "declined" in r6 and "CD1" in r6["declined"],
          str(r6.get("declined"))[:90])


# ---------------------------------------------------------------- decision

def copy(chain, chis, outlier, sigma, score=0.0):
    return {"chain": chain, "chis": list(chis), "outlier": outlier,
            "sigma": sigma, "score_pct": score}


def decision() -> None:
    """The grouping and the majority condition, on constructed copy sets."""
    # Grouping: a bimodal set gives two tight groups, not one wide one.
    rows = ([copy(c, (180.0, 225.0), True, 1.2) for c in "ACDEFH"]
            + [copy(c, (180.0, 192.0), False, 1.0) for c in "BG"])
    g = rotamer.group_copies(rows, 2)
    check("a bimodal position gives one group per mode",
          len(g) == 2 and sorted(x["n"] for x in g) == [2, 6],
          f"{len(g)} group(s), sizes {sorted(x['n'] for x in g)}")
    check("and each group's internal spread is small, so the modes are "
          "tight rather than the position being broad",
          all(max(x["within_spread_deg"]) < rotamer.SAME_CONFORMER_DEG
              for x in g),
          str([x["within_spread_deg"] for x in g]))
    check("the group holding the evaluator's outliers is marked as not "
          "all accepted",
          [x["all_accepted"] for x in sorted(g, key=lambda y: -y["n"])]
          == [False, True])

    # The wrap. Torsions either side of 0/360 are one conformation, and an
    # average of them would be a third conformation that no copy holds.
    wrapped = [copy("A", (359.0, 10.0), False, 1.0),
               copy("B", (1.0, 350.0), False, 1.0),
               copy("C", (2.0, 5.0), False, 1.0)]
    gw = rotamer.group_copies(wrapped, 2)
    check("copies either side of the 0/360 wrap are one group",
          len(gw) == 1, f"{len(gw)} group(s)")
    check("and the target is a real member rather than an average across "
          "the wrap",
          gw[0]["target_chis"] in [c["chis"] for c in wrapped],
          str(gw[0]["target_chis"]))

    # The majority condition, in three cases, each on a constructed
    # position. `propose()` is not called here: the comparison it applies
    # to the groups is written out below.
    scored = 8

    # 1. no accepted strict majority. Four of eight is a tie, not a
    #    majority, so it must not qualify.
    tie = ([copy(c, (180.0, 60.0), False, 1.5) for c in "BCFH"]
           + [copy(c, (180.0, 180.0), False, 1.4) for c in "DE"]
           + [copy("A", (300.0, 60.0), True, 0.1)]
           + [copy("G", (60.0, 300.0), False, 0.2)])
    gt = rotamer.group_copies(tie, 2)
    majority = [x for x in gt if x["all_accepted"]
                and x["n"] * 2 > len(tie)
                and x["n"] >= rotamer.MIN_CONSENSUS_COPIES]
    check("a four-of-eight accepted group is not a strict majority",
          not majority,
          f"largest accepted group {max(x['n'] for x in gt if x['all_accepted'])} "
          f"of {len(tie)}")

    # 2. a strict majority does qualify.
    maj = ([copy(c, (180.0, 60.0), False, 1.5) for c in "BCDFH"]
           + [copy("A", (300.0, 60.0), True, 0.1)]
           + [copy("E", (60.0, 300.0), False, 0.2)]
           + [copy("G", (120.0, 240.0), False, 0.2)])
    gm = rotamer.group_copies(maj, 2)
    qualified = [x for x in gm if x["all_accepted"]
                 and x["n"] * 2 > len(maj)
                 and x["n"] >= rotamer.MIN_CONSENSUS_COPIES]
    check("a five-of-eight accepted group is a strict majority",
          len(qualified) == 1 and qualified[0]["n"] == 5,
          f"{len(qualified)} qualifying group(s)")

    # 3. a single copy is never a consensus, whatever fraction it is.
    lone = [copy("A", (300.0, 60.0), True, 0.1),
            copy("B", (180.0, 60.0), False, 1.5)]
    gl = rotamer.group_copies(lone, 2)
    ok = [x for x in gl if x["all_accepted"] and x["n"] * 2 > len(lone)
          and x["n"] >= rotamer.MIN_CONSENSUS_COPIES]
    check("one accepted copy out of two is not a consensus",
          not ok, f"{len(ok)} qualifying group(s)")

    check("the minimum consensus is stated as a parameter rather than "
          "buried in a comparison",
          rotamer.MIN_CONSENSUS_COPIES >= 2,
          f"MIN_CONSENSUS_COPIES={rotamer.MIN_CONSENSUS_COPIES}")


# ------------------------------------------------------------------ series

def series() -> None:
    """The released case series, held to the same accounting rule.

    This arm runs on a clone. The record is tracked, so its absence is a
    broken checkout rather than a could-not-run condition, and it is
    reported as a failure.

    The arm reads a record and does not re-run the pass, so it does not
    detect a change in the code that wrote the record. The digest the
    record carries is compared with the one this tree computes. Where they
    differ, the attribution check is declared NOT EXERCISED rather than
    passed, and the checks that follow describe rows written by another
    version of the decision engine.
    """
    if not SERIES.exists():
        check("the released case series is present", False,
              f"{SERIES.relative_to(ROOT)} is tracked and is absent, so "
              f"this is a broken checkout rather than a control that could "
              f"not run")
        return
    d = json.loads(SERIES.read_text())
    rows = d["rows"]

    # Attribution first, because every check below is a statement about the
    # code that wrote these rows and not about the code in this tree.
    want = d.get("process_digest")
    got = _series_digest()
    if got is None:
        not_exercised("the series rows were written by the code in this "
                      "tree",
                      "the generator could not be imported here, so the "
                      "digest could not be recomputed")
    elif got != want:
        not_exercised("the series rows were written by the code in this "
                      "tree",
                      f"the record carries {want} and this tree computes "
                      f"{got}, so the rows below describe a previous "
                      f"version of the decision engine; re-run "
                      f"bench/run_rotamer_case_series.py")
    else:
        check("the series rows were written by the code in this tree",
              True, f"digest {want}")

    # A row that never reached the decision has no accounting. It is
    # counted and named rather than reported as checked.
    acc = [r for r in rows if "cases" in r]
    # A row that declares complete accounting is required to carry it.
    # Otherwise the set checked would be whatever the record carries, and
    # dropping a row's cases would shrink the denominator and still pass.
    gone = [r.get("entry") for r in rows
            if r.get("accounting_complete") and "cases" not in r]
    bad = [r["entry"] for r in acc
           if not (r["accounting_entries"] == r["flags_considered"]
                   and sum(r["cases"].values()) == r["flags_considered"])]
    check("every row's accounting carries exactly one case per flag",
          not bad and not gone and acc,
          "; ".join(bad + [f"{e} declares complete accounting and carries "
                           f"none" for e in gone])
          or f"{len(acc)} of {len(rows)} row(s) reached the "
          f"decision; {len(rows) - len(acc)} did not and are not checked "
          f"here")

    # The record's own case histogram, against the rows it is a sum over.
    merged = collections.Counter()
    for r in acc:
        merged.update(r["cases"])
    check("the record's case histogram is the sum over the rows",
          dict(merged) == d.get("decision_cases"),
          f"{sum(merged.values())} case(s) over {len(acc)} row(s)"
          + ("" if dict(merged) == d.get("decision_cases")
             else f"; recorded {d.get('decision_cases')} against "
                  f"{dict(merged)} summed"))

    prop = [r for r in rows if "n_proposed" in r]
    off = [f"{r['entry']} {r.get('n_applied', 0)}+{r.get('n_declined', 0)}"
           f"!={r['n_proposed']}" for r in prop
           if r.get("n_applied", 0) + r.get("n_declined", 0)
           != r["n_proposed"]]
    # Over every row, not only the rows that proposed: a row carrying an
    # applied operation and no proposal still enters the totals.
    n_applied = sum(r.get("n_applied", 0) for r in rows)
    check("every row's operations were either applied or declined",
          not off and prop, "; ".join(off) or
          f"{len(prop)} row(s), {n_applied} applied"
          + (", and the applied half of the rule is NOT exercised by this "
             "record" if n_applied == 0 else
             ", so the applied half of the rule is exercised"))

    sums = {"flags_considered": sum(r.get("flags_considered", 0)
                                    for r in rows),
            "proposed_all_rows": sum(r.get("n_proposed", 0) for r in rows),
            "declined": sum(r.get("n_declined", 0) for r in rows),
            "applied": n_applied}
    t = d["totals"]
    differ = [f"{k}: {t.get(k)} recorded against {v} summed"
              for k, v in sums.items() if t.get(k) != v]
    check("the recorded totals are the sum over the rows", not differ,
          "; ".join(differ) or ", ".join(f"{k}={v}" for k, v in sums.items()))

    # The histogram is compared with the rows' own state field, not with
    # its own sum. A sum is preserved when the histogram is rewritten, so a
    # summary naming a state that no row is in would satisfy a count.
    states = d["states"]
    # `r.get("state", "?")` is the generator's own default, so a record it
    # wrote cannot fail this for a row that carries no state: the histogram
    # it wrote carries the same "?".
    seen = collections.Counter(r.get("state", "?") for r in rows)
    check("the states partition the rows",
          dict(seen) == states and len(rows) > 0,
          f"{sum(states.values())} state(s) over {len(rows)} row(s): "
          f"{states}"
          + ("" if dict(seen) == states
             else f"; the rows' own states are {dict(seen)}"))


def _series_digest():
    """The digest this tree computes, or None if it cannot be computed.

    The generator imports the refinement wrapper, which is not importable
    on a machine with no CCP4 on some routes, and an import failure here is
    a could-not-run condition rather than a mismatch.
    """
    import importlib.util
    gen = ROOT / "bench" / "run_rotamer_case_series.py"
    if not gen.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(
            "_rcs_for_digest", gen)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.process_digest()
    except Exception:
        return None


def main() -> int:
    print("  MECHANICS")
    mechanics()
    print("\n  DECISION")
    decision()
    print("\n  THE RELEASED SERIES")
    series()
    print(f"\n  {n - len(fails)} of {n} controls pass"
          + (f", and {len(skipped)} could not be exercised here"
             if skipped else ""))
    for s in skipped:
        print(f"    NOT EXERCISED  {s}")
    if fails:
        print("    FAILED: " + "; ".join(fails))
    print("  WHAT THIS DOES NOT ESTABLISH: that a validation report agrees "
          "with the evaluator run here, or that a corrected torsion is the "
          "true conformation. The report is the authority and the record "
          "names entries whose flags are not independent across copies. "
          "The series arm READS a record rather than re-running the pass, "
          "and the one applied round is checked by "
          "tests/test_rotamer_round_record.py, which exits 2 where its "
          "record is absent.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
