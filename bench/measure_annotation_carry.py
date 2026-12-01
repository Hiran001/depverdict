#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How much deposition annotation a refinement drops, measured not asserted.

The figure this emits is quoted in the manuscript and in the module
docstring of `depverdict/refine/carry.py`, and `tests/test_carry_annotation.py`
compares what it measures against it. The figure is measured here and
written once, to `bench/annotation_carry.json`, which is the reference for
every place that states it.

The measurement is REFMAC's own output, parsed with gemmi, over the fixture
entry the control uses, named in the record as `entry`. It depends on the
refinement program and its version. The record carries the program, its
executable and the number of cycles. The merge measured is
`carry.merge_values`, the one the refinement loop calls, and the record
names it.

    ./.venv/bin/python -I bench/measure_annotation_carry.py

Exit status: 0 the measurement was taken, 2 it could not run.
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

RECORD = HERE / "annotation_carry.json"
NCYC = 1

# The categories counted as deposition annotation rather than
# coordinate-file detail. They are listed explicitly because the
# classification is a judgement, and the list shows which categories it
# covers. The names carry no leading underscore, because
# `carry._categories` strips it and a name that kept it would match
# nothing. `main` confirms that the list and the input share a naming
# convention before the record is written.
DEPOSITION = (
    "entity", "entity_poly", "entity_poly_seq", "entity_src_gen",
    "entity_name_com", "exptl", "exptl_crystal", "exptl_crystal_grow",
    "diffrn", "diffrn_detector", "diffrn_radiation", "diffrn_source",
    "struct_ref", "struct_ref_seq", "citation", "citation_author",
    "audit_author", "pdbx_database_status", "database_2", "struct",
    "struct_keywords", "pdbx_entity_src_syn", "software",
)


def main() -> int:
    from depverdict.refine import refmac, carry
    from provenance import relative
    from depverdict.ligand.ccd import available

    # The same fixture the control uses, loaded through the same helper,
    # so that the figure recorded here and the figure the control asserts
    # are measurements of one entry.
    sys.path.insert(0, str(ROOT / "tests"))
    import fixture as fixture_mod
    fx = fixture_mod.load("chosen")
    absent = fixture_mod.missing_inputs(fx)
    if absent:
        for line in fixture_mod.not_run_lines(fx, absent):
            print(line)
        print("NOT A PASS: nothing was measured.")
        return 2
    exe = refmac.find_refmac()
    if not exe:
        print("REFMAC5 is not on this machine. NOT A PASS: nothing was "
              "measured, and the figure this record holds is unchanged "
              "rather than confirmed.")
        return 2

    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        res = refmac.run(fx["model"], fx["sf"], str(d / "refined"),
                         ncyc=NCYC)
        # The merge the refinement loop calls, given the refined file as
        # its own intermediate as `orchestrate.driver.one_block_model`
        # gives it.
        rec = carry.merge_values(res["xyzout"], fx["model"],
                                 str(d / "merged"),
                                 refined_is_an_intermediate=True)
        import gemmi

        # Categories are counted in the coordinate block, through the
        # package's own helpers. A deposition is one mmCIF data block, and
        # its annotation lives in the same block as its atoms. Counting
        # across every block in the document would include what REFMAC
        # writes into separate blocks, which is not part of what would be
        # deposited, and would understate the loss: 24 categories against
        # 14 on this entry, while the input counts 64 either way.
        def cats(path) -> set:
            doc = gemmi.cif.read(str(path))
            return set(carry._categories(carry._coordinate_block(doc)))

        annotated = cats(fx["model"])
        refined = cats(res["xyzout"])
        merged = cats(rec["output"])

        # What the battery says about each file, as the sets of check
        # names per severity rather than their sizes. The merge's purpose
        # is that the result is examinable as the deposited file is, and
        # that is a statement about which checks reach which verdict, not
        # about how many do. Recorded for all three files so that the
        # control can compare them with each other and with this record.
        from depverdict import run as dcrun

        def battery(path) -> dict:
            r = dcrun.run(str(path), fx["sf"])
            by_sev: dict = {}
            for f in r["findings"]:
                by_sev.setdefault(f["severity"], []).append(f["check"])
            return {k: sorted(v) for k, v in sorted(by_sev.items())}

        battery_rows = {
            "refinement_output": battery(res["xyzout"]),
            "merged": battery(rec["output"]),
            "deposited": battery(fx["model"]),
        }

    shared = annotated & refined
    dropped = annotated - refined
    dropped_annotation = sorted(c for c in dropped if c in DEPOSITION)
    lost_by_merge = sorted(annotated - merged - set(carry.DROP))

    out = {
        "entry": pathlib.Path(fx["model"]).stem,
        # The program and its path are recorded because this figure is a
        # property of the refinement program as much as of the entry, and
        # a comparison of two runs depends on whether the program was the
        # same one.
        "refinement": {"program": "REFMAC5", "executable": relative(exe),
                       "ncyc": NCYC},
        "categories_in_annotated_input": len(annotated),
        "categories_in_refinement_output": len(refined),
        "categories_shared": len(shared),
        "categories_dropped": len(dropped),
        "dropped_that_are_deposition_annotation":
            len(dropped_annotation),
        "dropped_annotation_names": dropped_annotation,
        "merge": "depverdict.refine.carry.merge_values",
        "categories_in_merged_output": len(merged),
        "annotation_categories_lost_by_the_merge": lost_by_merge,
        # Keyed by file, then by severity, then the sorted check names.
        # Names are recorded rather than counts, because equal counts do
        # not show that the same checks reach the same verdict.
        "battery": battery_rows,
        # Written through `provenance.relative`, so that the tracked
        # record holds no absolute path. A home directory is a personal
        # identifier and resolves on no other machine.
        "reference_chemistry": (relative(_ccd) if (_ccd := available().get(
            "ccd_path")) else None),
        "what_this_does_not_establish": (
            "that any other refinement program drops the same categories, "
            "or that this one does on another entry. The figure is one "
            "program at one version on one deposited entry, and it is "
            "reported with all three so a reader can say what it is a "
            "measurement of. The merge's guarantee is the separate claim, "
            "and it is that no annotation category present in the input "
            "is absent from the output."),
    }
    # A filter that matches nothing has not been applied. The names must
    # share a convention with the categories they filter, so at least one
    # name in the list is required to exist in the input before the record
    # is written.
    present = sorted(c for c in DEPOSITION if c in annotated)
    if not present:
        print(f"none of the {len(DEPOSITION)} deposition category names is "
              f"present in the input's {len(annotated)} categories, so the "
              f"filter matched nothing and its zero means nothing. NOT A "
              f"PASS: the naming conventions do not agree.")
        return 2
    out["deposition_names_found_in_the_input"] = len(present)

    RECORD.write_text(json.dumps(out, indent=1) + "\n")

    print(f"  entry {out['entry']}, REFMAC at {exe}, ncyc {NCYC}")
    print(f"  annotated input        {len(annotated):>3} categories")
    print(f"  refinement output      {len(refined):>3} categories, "
          f"{len(shared)} shared with the input")
    print(f"  dropped                {len(dropped):>3}, of which "
          f"{len(dropped_annotation)} are deposition annotation")
    print(f"  merged output          {len(merged):>3} categories, "
          f"{len(lost_by_merge)} annotation category(ies) lost")
    print(f"  wrote {RECORD}")
    print("  " + out["what_this_does_not_establish"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
