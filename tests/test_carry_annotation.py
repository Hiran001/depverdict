#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for carrying a deposition's annotation across a refinement.

The measured category counts are held in `bench/annotation_carry.json`,
written by `bench/measure_annotation_carry.py`, and the controls compare
what they measure against that file by equality. The counts are not
restated in this file: the record is the one place these controls read
them from.

The merge measured is `carry.merge_values`, the one the refinement loop
calls. It is useful only if the result carries the refined coordinates and
the full annotation, category by category and item by item, and if two
files that are not the same structure are refused. Each of these is
asserted.

Where REFMAC or the fixture inputs are absent, the file reports NOT RUN and
returns 3. The merge itself needs no refinement program, but the path under
test is the merge of a refinement output against its own input, which does.

Usage: ./.venv/bin/python -I tests/test_carry_annotation.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gemmi  # noqa: E402

import fixture  # noqa: E402
from depverdict import run as dcrun  # noqa: E402
from depverdict.ligand import inventory as inv  # noqa: E402
from depverdict.refine import refmac, carry  # noqa: E402

CATS_THAT_MUST_SURVIVE = ("entity", "entity_poly", "exptl", "exptl_crystal",
                          "diffrn", "struct_ref", "citation", "database_2")

# The single source of the figures these controls compare against.
RECORD = ROOT / "bench" / "annotation_carry.json"


def _cats(path) -> set:
    doc = gemmi.cif.read(str(path))
    blk = carry._coordinate_block(doc)
    return set(carry._categories(blk))


def _items(path) -> dict:
    """{category: set of items} over the coordinate block."""
    blk = carry._coordinate_block(gemmi.cif.read(str(path)))
    return {name.strip("_."): {t.split(".", 1)[1] for t in
                               blk.find_mmcif_category(name).tags}
            for name in blk.get_mmcif_category_names()}


def _positions(path) -> list:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    return [(round(a.pos.x, 3), round(a.pos.y, 3), round(a.pos.z, 3))
            for ch in st[0] for r in ch for a in r]


def main() -> int:
    fx = fixture.load("chosen")
    absent = fixture.missing_inputs(fx)
    if absent:
        for line in fixture.not_run_lines(fx, absent):
            print(line)
        return 3
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as e:
        print(f"  NOT RUN  {e}")
        print("\n  0 of 0 controls ran. This is NOT a pass: the merge was "
              "never exercised against a real refinement.")
        return 3

    print(f"  fixture  {fx['entry']}, {fx['n_atoms']} atoms")
    fails, checks = [], 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}"
              + (f": {detail}" if cond and detail else ""))
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    tmp = tempfile.TemporaryDirectory()
    t = pathlib.Path(tmp.name)
    res = refmac.run(fx["model"], fx["sf"], str(t / "refined"), ncyc=1)
    # The merge the refinement loop calls, with the refined file as its own
    # intermediate exactly as `orchestrate.driver.one_block_model` passes it.
    rec = carry.merge_values(res["xyzout"], fx["model"], str(t / "merged"),
                             refined_is_an_intermediate=True)

    a_cats, r_cats, m_cats = (_cats(fx["model"]), _cats(res["xyzout"]),
                              _cats(rec["output"]))

    # 1. The refinement output drops most of the annotation, and the
    #    merge restores it. The three counts are asserted by equality
    #    against the recorded measurement, so a document that quotes the
    #    record states what is measured here. The inequality that
    #    follows asserts the property itself and passes for any output
    #    carrying under half the input's categories.
    if not RECORD.exists():
        check("the recorded annotation-carry measurement exists", False,
              f"{RECORD} is absent. Run "
              f"bench/measure_annotation_carry.py. NOT A PASS: without it "
              f"these counts are compared against nothing")
    else:
        want = json.loads(RECORD.read_text())
        for name, got, key in (
                ("the annotated input", len(a_cats),
                 "categories_in_annotated_input"),
                ("the refinement output", len(r_cats),
                 "categories_in_refinement_output"),
                ("the categories shared between them",
                 len(a_cats & r_cats), "categories_shared")):
            ok = got == want[key]
            check(f"{name} matches the recorded measurement", ok,
                  f"measured {got}, recorded {want[key]}"
                  + ("" if ok else
                     ". One of the two is stale: re-run "
                     "bench/measure_annotation_carry.py if the refinement "
                     "changed, and correct whatever quotes it if it did "
                     "not"))
        check("the refinement drops most of the annotation",
              len(r_cats) < len(a_cats) / 2,
              f"{len(a_cats)} categories in, {len(r_cats)} out")

    # 2. Every annotation category survives.
    lost = sorted(a_cats - m_cats - set(carry.DROP))
    check("the merge loses no annotation category", not lost, f"got {lost}")
    missing_key = [c for c in CATS_THAT_MUST_SURVIVE
                   if c in a_cats and c not in m_cats]
    check("the deposition categories specifically survive", not missing_key,
          f"{len([c for c in CATS_THAT_MUST_SURVIVE if c in m_cats])} of "
          f"{len(CATS_THAT_MUST_SURVIVE)} present")
    # Item level. A category can survive while an item inside it is lost,
    # which a category comparison cannot see. Every item the annotated file
    # carries, in every category the merged file carries, is present after
    # the merge unless `carry.NOT_CARRIED` declares it a statistic of the
    # earlier refinement.
    a_items, m_items = _items(fx["model"]), _items(rec["output"])
    items_lost = {c: sorted(i for i in a_items[c] - m_items[c]
                            if carry.not_carried_reason(c, i) is None)
                  for c in a_items if c in m_items}
    items_lost = {c: v for c, v in items_lost.items() if v}
    check("the merge loses no annotation item", not items_lost,
          f"{sum(len(v) for v in a_items.values())} annotated item(s) "
          f"compared" if not items_lost else f"lost {items_lost}")

    # 3. The coordinates are the refined ones, not the originals. Without
    #    this the merge could pass control 2 by copying the input.
    p_ref, p_merged, p_orig = (_positions(res["xyzout"]),
                               _positions(rec["output"]),
                               _positions(fx["model"]))
    check("the merged coordinates are the refined ones",
          p_merged == p_ref and p_merged != p_orig,
          f"{sum(1 for a, b in zip(p_orig, p_ref) if a != b)} atom(s) moved "
          f"in the refinement, and the merge carries the moved positions")

    # 4. The refinement statistics are carried with them.
    blk = carry._coordinate_block(gemmi.cif.read(rec["output"]))
    got = blk.find_value("_refine.ls_R_factor_R_free")
    check("the refinement's R-free reaches the merged file",
          got is not None and abs(float(got) - float(res["rfree_final"])) < 1e-6,
          f"{got} against the run's {res['rfree_final']}")

    # 5. The deposition checks reach the same verdicts on the merge as
    #    on the deposited file. What is compared is which check reaches
    #    which severity, as sets, with the recorded sets as the standard.
    #    A count of the checks that could not run would measure whether
    #    the refinement output parses, not whether the annotation
    #    survived.
    def battery(path) -> dict:
        r = dcrun.run(str(path), fx["sf"])
        by_sev: dict = {}
        for f in r["findings"]:
            by_sev.setdefault(f["severity"], []).append(f["check"])
        return {k: sorted(v) for k, v in sorted(by_sev.items())}

    b_raw, b_merged, b_dep = (battery(res["xyzout"]), battery(rec["output"]),
                              battery(fx["model"]))
    rec_bat = (json.loads(RECORD.read_text()).get("battery")
               if RECORD.exists() else None)
    if not rec_bat:
        check("the recorded battery for the three files exists", False,
              "the record holds no `battery` key. Run "
              "bench/measure_annotation_carry.py. NOT A PASS: without it "
              "these sets are compared against nothing")
    else:
        check("the measured battery matches the recorded one, for all "
              "three files",
              all(rec_bat.get(k) == v for k, v in
                  (("refinement_output", b_raw), ("merged", b_merged),
                   ("deposited", b_dep))),
              f"{sum(len(v) for v in b_merged.values())} finding(s) on the "
              f"merge against the record")

    # The merge is examinable exactly as the deposited file is. The sets
    # are compared for equality, so a carried category that changes one
    # verdict fails this even where every count is unchanged.
    check("the merge reaches the same verdicts as the deposited file",
          b_merged == b_dep,
          f"identical across {len(b_dep)} severity class(es): "
          + ", ".join(f"{k} {len(v)}" for k, v in b_dep.items()))

    # The merge is not vacuous. The refinement output alone carries
    # findings at the two severities that stop a deposition, the merge
    # removes at least one of them, and at those severities it carries
    # nothing the deposited file does not. The checks are named in the
    # detail, not counted.
    #
    # The findings removed arise from the refinement program's output
    # declaring no SEQRES and no ligand entity, which this package does
    # not supply and only a change in the refinement program would
    # alter. If that output changes, the recorded-battery control above
    # fails first and names the file whose findings moved.
    stop = ("BLOCKER", "REQUIRED")
    raw_stop = {k: set(b_raw.get(k, [])) for k in stop}
    merged_stop = {k: set(b_merged.get(k, [])) for k in stop}
    removed = {k: sorted(raw_stop[k] - merged_stop[k]) for k in stop}
    check("the merge removes findings the unmerged refinement output "
          "carries at a deposition-stopping severity",
          any(removed[k] for k in stop)
          and all(merged_stop[k] <= set(b_dep.get(k, [])) for k in stop),
          "; ".join(f"{k} {removed[k]}" for k in stop if removed[k]))

    # 6. Ligands, which a refinement can lose.
    lig = inv.diff(inv.inventory(gemmi.read_structure(str(fx["model"]))),
                   inv.inventory(gemmi.read_structure(rec["output"])))
    check("the ligands survive the merge",
          lig.get("preserved") is True, inv.summarise_diff(lig)[:70])

    # 7. Inputs untouched.
    check("both inputs are verified byte-identical",
          rec["inputs_unchanged"]["intact"] is True,
          f"{rec['inputs_unchanged']['checked']} checked")

    # 8. The negative control. A merge across two different structures
    #    would give a header describing one model over another's
    #    coordinates, and nothing downstream could detect it.
    other = fixture.load("chosen_for_waters")
    if fixture.missing_inputs(other):
        check("merging two different structures is refused", False,
              "the second fixture is absent, so this was not exercised")
    else:
        try:
            carry.merge_values(res["xyzout"], other["model"],
                               str(t / "wrong"),
                               refined_is_an_intermediate=True)
            check("merging two different structures is refused", False,
                  "it was accepted")
        except carry.CarryRefused as e:
            msg = str(e)
            check("merging two different structures is refused",
                  "do not hold the same atoms" in msg
                  and "Nothing was written" in msg,
                  msg.split(":")[1].strip()[:60] if ":" in msg else "")
            check("and nothing was written when it refused",
                  not list((t / "wrong").glob("*.mmcif")))

    tmp.cleanup()
    print(f"\n  {checks - len(fails)} of {checks} controls pass")
    for f in fails:
        print(f"    FAILED: {f}")
    print("  WHAT THIS DOES NOT ESTABLISH: that the carried annotation is "
          "CORRECT. The merge moves fields; it does not check them. A field "
          "that disagreed with the coordinates before still disagrees, which "
          "is what running the deposition checks on the result is for.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
