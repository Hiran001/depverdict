#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the two reflection-file operations in depverdict/data.

Both write a file a depositor submits, so every arm here asks whether the
operation refuses what it must refuse, and whether it still does the work
when it should. A writer that refuses everything and a writer that refuses
nothing are indistinguishable to a control that tests one direction only,
so each refusal is paired with the case it must accept.

The inputs are synthetic and the operations are the package's. Every
reflection file here is built in this file from invented indices and an
invented cell, so these controls run on any machine with no experimental
data, no Chemical Component Dictionary, no monomer library and no network.
The space-group table is gemmi's, and the check consulted at the end,
`data.free_set`, is the package's own.

The reference data is checked against a source outside it. The only
external table these operations consult is gemmi's space-group table, which
is compiled into the gemmi extension module, selected by import order
rather than by content, and present more than once on a machine that has
CCP4. The entries the operations depend on are asserted against the
International Tables numbers, which are published, and against the
enantiomorph relation recomputed from the table's own change-of-hand
operators, a constraint the table must satisfy rather than a value read out
of it.

ON NOTHING. Two arms drive the declared empty-input behaviour: a relabel
whose forbidden-reflection condition cannot be applied because no
reflection carries an observation, and a carry whose two files share no
Miller index. Each refuses with the text in `reflections.ON_NOTHING`, and
each writes nothing.

Exit 0 every control passed, 1 one or more failed, 2 the workspace could
not be created and nothing was established. An exception out of an
operation is a failure and not a skip: each section runs inside its own
guard, an exception records a failed arm naming the section, and the
remaining sections still run. Exit 2 is reserved for the case where no arm
could be attempted, because the wrapper that runs this file treats 2 as a
skip and a skip is not a pass.

Run: ./.venv/bin/python -I tests/test_reflection_operations.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import gemmi  # noqa: E402
import numpy as np  # noqa: E402

from depverdict.checks import data as data_checks  # noqa: E402
from depverdict.checks.registry import BLOCKER, Context  # noqa: E402
from depverdict.data import reflections as R  # noqa: E402
from depverdict.refine import refmac  # noqa: E402
from depverdict.safety import ReadOnlyGuard, WouldModifyInput  # noqa: E402

# A cell for each lattice the arms below need. Tetragonal for the
# enantiomorphic pair, monoclinic for the screw-axis pair.
TETRAGONAL = (80.0, 80.0, 120.0, 90.0, 90.0, 90.0)
MONOCLINIC = (70.0, 80.0, 90.0, 90.0, 100.0, 90.0)
ORTHORHOMBIC = (70.0, 80.0, 90.0, 90.0, 90.0, 90.0)
NAN = float("nan")

# The published International Tables numbers for the settings these
# operations are driven over. Held here as the expectation, against which
# the table in use is compared.
PUBLISHED_NUMBERS = {
    "P 1": 1,
    "P 1 2 1": 3,
    "P 1 21 1": 4,
    "C 1 2 1": 5,
    "P 21 21 21": 19,
    "P 41 21 2": 92,
    "P 43 21 2": 96,
}

results: list = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    return bool(ok)


def write_mtz(path, sg, rows, columns=(("IMEAN", "J"), ("SIGIMEAN", "Q")),
              cell=TETRAGONAL, batches=0):
    """A merged MTZ holding exactly `rows`, which are [h, k, l, ...]."""
    m = gemmi.Mtz(with_base=True)
    m.cell = gemmi.UnitCell(*cell)
    m.spacegroup = gemmi.find_spacegroup_by_name(sg)
    m.add_dataset("synthetic")
    for label, typ in columns:
        m.add_column(label, typ)
    m.set_data(np.array(rows, dtype="float32"))
    m.update_reso()
    for _ in range(batches):
        m.batches.append(gemmi.Mtz.Batch())
    path.parent.mkdir(parents=True, exist_ok=True)
    m.write_to_file(str(path))
    return len(rows)


def asu_rows(sg, n, nan_at=-1):
    """`n` rows inside the reciprocal asymmetric unit of `sg`.

    Systematic absences are skipped, so a file built here says nothing
    about the absence conditions by accident. One row's intensity and sigma
    are missing when `nan_at` names it, because a missing value is the
    ordinary state of an MTZ and is what a plain array comparison gets
    wrong.
    """
    group = gemmi.find_spacegroup_by_name(sg)
    asu = gemmi.ReciprocalAsu(group)
    ops = group.operations()
    rows, h = [], 0
    while len(rows) < n and h < 200:
        h += 1
        for k in range(0, h + 1):
            for l in range(0, 5):
                t = (h, k, l)
                if not asu.is_in(t) or ops.is_systematically_absent(t):
                    continue
                missing = len(rows) == nan_at
                rows.append([h, k, l,
                             NAN if missing else 100.0 + len(rows),
                             NAN if missing else 5.0])
                if len(rows) >= n:
                    return rows
    return rows


def refused(fn, *args, **kwargs):
    """(whether it refused, the message or what it did instead)."""
    try:
        fn(*args, **kwargs)
    except R.ReflectionOpRefused as exc:
        return True, str(exc)
    except Exception as exc:                                # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    return False, "it was written"


def files_in(d) -> list:
    return sorted(p.name for p in pathlib.Path(d).iterdir() if p.is_file())


# ----------------------------------------------------------------- the table

def control_space_group_table() -> None:
    print("\nthe space-group table in use, against what is published")
    for name, number in sorted(PUBLISHED_NUMBERS.items()):
        sg = gemmi.find_spacegroup_by_name(name)
        check(f"{name} is International Tables number {number}",
              sg is not None and sg.number == number,
              "absent from the table" if sg is None else f"got {sg.number}")

    low = gemmi.find_spacegroup_by_name("P 41 21 2")
    high = gemmi.find_spacegroup_by_name("P 43 21 2")
    ops = low.operations()
    ops.change_basis_forward(low.change_of_hand_op())
    partner = gemmi.find_spacegroup_by_ops(ops)
    check("92 and 96 are an enantiomorphic pair under the table's own "
          "change-of-hand operator",
          partner is not None and partner.xhm() == high.xhm(),
          f"got {partner.xhm() if partner else None}")
    check("and they agree on Laue class, centring and reciprocal "
          "asymmetric unit, which is what makes a header change a relabel",
          (low.laue_str(), low.centring_type(),
           gemmi.ReciprocalAsu(low).condition_str()) ==
          (high.laue_str(), high.centring_type(),
           gemmi.ReciprocalAsu(high).condition_str()),
          f"{low.laue_str()}/{low.centring_type()} against "
          f"{high.laue_str()}/{high.centring_type()}")
    check("their operator sets differ, so the two entries are distinct by "
          "content and not only by name",
          R._group_record(low)["operations_sha256_16"] !=
          R._group_record(high)["operations_sha256_16"])

    screw = gemmi.find_spacegroup_by_name("P 1 21 1")
    plain = gemmi.find_spacegroup_by_name("P 1 2 1")
    check("P 1 2 1 and P 1 21 1 share Laue class and centring and differ "
          "in their absences, which is the pair the absence arm needs",
          (plain.laue_str(), plain.centring_type()) ==
          (screw.laue_str(), screw.centring_type()) and
          screw.operations().is_systematically_absent((0, 1, 0)) and
          not plain.operations().is_systematically_absent((0, 1, 0)))

    by_number = R._resolve_group(96)
    by_name = R._resolve_group("P 43 21 2")
    check("a group resolves identically from its number and its name",
          by_number.xhm() == by_name.xhm() == "P 43 21 2",
          f"{by_number.xhm()} against {by_name.xhm()}")
    ok, why = refused(R._resolve_group, "P 4(3) 2(1) 2")
    check("a spelling the table cannot resolve is refused, and the "
          "refusal names the alternative", ok and "96" in why, why[:70])

    prov = R._table_provenance()
    check("the table in use is named with its version and its file",
          prov["version"] == gemmi.__version__ and bool(prov["module"]),
          f"{prov['library']} {prov['version']}")


def control_values_match() -> None:
    print("\nthe comparison that decides whether the data survived")
    a = np.array([[1.0, 2.0, NAN], [4.0, NAN, 6.0]], dtype="float32")
    same = a.copy()
    ok, why = R.values_match(a, same)
    check("two identical arrays holding missing values match", ok, why)
    check("and a plain element-by-element comparison would not, which is "
          "what this helper is for",
          not np.array_equal(a, same))

    filled = a.copy()
    filled[0, 2] = 0.0
    ok, why = R.values_match(a, filled)
    check("a missing value that acquired a number is caught",
          not ok and "missing" in why, why)

    emptied = a.copy()
    emptied[0, 0] = NAN
    ok, why = R.values_match(a, emptied)
    check("a value that became missing is caught",
          not ok and "missing" in why, why)

    moved = a.copy()
    moved[1, 0] = 4.5
    ok, why = R.values_match(a, moved)
    check("a value that changed is caught, with its position",
          not ok and "row 1 column 0" in why, why)

    ok, why = R.values_match(a, a[:, :2])
    check("a change of shape is caught", not ok and "shape" in why, why)


def control_flag_policy_is_shared() -> None:
    print("\nwhat counts as a test-set flag is one policy, not two copies")
    check("the label list is refmac's own object",
          R.FREE_LABELS is refmac._WANTED["FREE"],
          f"{R.FREE_LABELS}")
    check("the value test is refmac's own function",
          R._looks_like_a_flag is refmac._looks_like_a_flag)


# --------------------------------------------------------------- the relabel

def control_relabel_positive(work) -> None:
    print("\nrelabel: the case it must do")
    src = work / "in" / "scaled.mtz"
    out = work / "out_relabel"
    out.mkdir(parents=True, exist_ok=True)
    n = write_mtz(src, "P 41 21 2", asu_rows("P 41 21 2", 40, nan_at=7))
    before_bytes = src.read_bytes()
    before_data = np.array(gemmi.read_mtz_file(str(src)), copy=True)

    rec = R.relabel(str(src), str(out), "P 43 21 2")
    written = pathlib.Path(rec["output"])
    check("the output is written inside the directory given, under a name "
          "carrying the target group",
          written.parent == out.resolve() and
          written.name == "scaled_P43212.mtz", written.name)
    back = gemmi.read_mtz_file(str(written))
    check("the written file states the target group",
          back.spacegroup.xhm() == "P 43 21 2" and
          back.spacegroup.number == 96,
          f"{back.spacegroup.xhm()} ({back.spacegroup.number})")
    check(f"all {n} reflections are still there",
          back.nreflections == n, str(back.nreflections))
    ok, why = R.values_match(before_data, np.array(back, copy=True))
    check("every index, intensity and sigma is unchanged, missing values "
          "included", ok, why)
    check("the input is byte-identical", src.read_bytes() == before_bytes)
    check("the record reports the input unchanged",
          rec["inputs_unchanged"]["intact"] and
          rec["inputs_unchanged"]["checked"] == 1,
          str(rec["inputs_unchanged"]))
    check("the record names the pair as enantiomorphic, which is computed "
          "from the operators rather than recalled",
          "enantiomorphic pair" in rec["relation"], rec["relation"][:60])
    check("no reflection lay outside the target asymmetric unit and none "
          "became forbidden",
          rec["reflections_outside_target_asu"] == 0 and
          rec["reflections_newly_forbidden"] == 0)
    check("the count of reflections carrying an observation excludes the "
          "missing one",
          rec["reflections_with_an_observation"] == n - 1,
          f"{rec['reflections_with_an_observation']} of {n}")

    # The second branch of the relation sentence, which must say something
    # different: two groups that are not a hand pair.
    src2 = work / "in" / "plain.mtz"
    out2 = work / "out_relabel_plain"
    out2.mkdir(parents=True, exist_ok=True)
    rows = [r for r in asu_rows("P 1 2 1", 30) if not (r[0] == 0 and r[1] % 2)]
    write_mtz(src2, "P 1 2 1", rows, cell=MONOCLINIC)
    rec2 = R.relabel(str(src2), str(out2), "P 1 21 1")
    check("a relabel between two groups that are not a hand pair says so, "
          "and says what they do share",
          "not an enantiomorphic pair" in rec2["relation"] and
          "2/m" in rec2["relation"], rec2["relation"][:70])
    check("and it reports that no reflection in the file falls in the "
          "class the target newly forbids",
          rec2["reflections_newly_forbidden"] == 0)


def control_relabel_refusals(work) -> None:
    print("\nrelabel: the cases it must refuse")
    inp = work / "in"
    out = work / "out_refused"
    out.mkdir(parents=True, exist_ok=True)

    # 1. A reflection outside the target asymmetric unit: a reindex.
    outside = inp / "outside_asu.mtz"
    rows = asu_rows("P 41 21 2", 20)
    rows.append([2, 5, 1, 300.0, 9.0])          # h < k, outside 4/mmm's asu
    write_mtz(outside, "P 41 21 2", rows)
    ok, why = refused(R.relabel, str(outside), str(out), "P 43 21 2")
    check("a reflection outside the target asymmetric unit is refused as a "
          "reindex", ok and "REINDEX" in why, why[:90])

    # 2. A change of Laue class: a re-merge.
    laue = inp / "ortho.mtz"
    write_mtz(laue, "P 21 21 21", asu_rows("P 21 21 21", 20),
              cell=ORTHORHOMBIC)
    ok, why = refused(R.relabel, str(laue), str(out), "P 1 21 1")
    check("a change of Laue class is refused as a re-merge",
          ok and "RE-MERGE" in why, why[:90])

    # 3. A measured reflection the target forbids.
    forbidden = inp / "forbidden.mtz"
    rows = asu_rows("P 1 2 1", 20)
    rows.append([0, 1, 0, 400.0, 9.0])          # 0k0, k odd: absent in P 1 21 1
    write_mtz(forbidden, "P 1 2 1", rows, cell=MONOCLINIC)
    ok, why = refused(R.relabel, str(forbidden), str(out), "P 1 21 1")
    check("an observed reflection in a class the target forbids is refused",
          ok and "systematically absent" in why, why[:90])

    # 4. The same file with no observation anywhere: the condition cannot
    #    be applied, which is not a pass.
    nothing = inp / "forbidden_all_missing.mtz"
    rows = [[r[0], r[1], r[2], NAN, NAN] for r in asu_rows("P 1 2 1", 20)]
    rows.append([0, 1, 0, NAN, NAN])
    write_mtz(nothing, "P 1 2 1", rows, cell=MONOCLINIC)
    ok, why = refused(R.relabel, str(nothing), str(out), "P 1 21 1")
    check("with the same class occupied and no observation in the file, "
          "the condition is reported as unapplied rather than passed",
          ok and why == R.ON_NOTHING["relabel"], why[:90])
    check("and that declaration says NOT A PASS",
          R.ON_NOTHING["relabel"].startswith("NOT A PASS"))

    # 5. A cell the target group's lattice cannot have.
    badcell = inp / "badcell.mtz"
    write_mtz(badcell, "P 1", asu_rows("P 1", 12),
              cell=(70.0, 65.0, 100.0, 90.0, 90.0, 90.0))
    ok, why = refused(R.relabel, str(badcell), str(out), "P 43 21 2")
    check("a cell that violates the target group's lattice constraints is "
          "refused", ok and "lattice constraints" in why, why[:90])

    # 6. The group it already states.
    same = inp / "scaled.mtz"
    ok, why = refused(R.relabel, str(same), str(out), "P 41 21 2")
    check("the group the file already states is refused as nothing to do",
          ok and "nothing to relabel" in why, why[:90])

    # 7. A file with no observation column at all.
    flagonly = inp / "flag_only.mtz"
    write_mtz(flagonly, "P 1 2 1",
              [[1, 1, 1, 0.0], [1, 1, 2, 1.0], [2, 1, 1, 0.0]],
              columns=(("FreeR_flag", "I"),), cell=MONOCLINIC)
    ok, why = refused(R.relabel, str(flagonly), str(out), "P 1 21 1")
    check("a file carrying no intensity or amplitude is refused",
          ok and "no intensity or amplitude" in why, why[:90])

    # 8. An unmerged file.
    unmerged = inp / "unmerged.mtz"
    write_mtz(unmerged, "P 41 21 2", asu_rows("P 41 21 2", 10), batches=1)
    ok, why = refused(R.relabel, str(unmerged), str(out), "P 43 21 2")
    check("an unmerged file is refused, because a space-group change "
          "implies re-merging it", ok and "unmerged" in why, why[:90])

    # 9. A structure-factor mmCIF, which this operation does not convert.
    sfcif = inp / "data-sf.cif"
    sfcif.write_text(SF_CIF)
    ok, why = refused(R.relabel, str(sfcif), str(out), "P 1 21 1")
    check("a structure-factor mmCIF is refused by name rather than "
          "silently converted", ok and "sf-mmcif" in why, why[:90])

    # 10. A name the table cannot resolve.
    ok, why = refused(R.relabel, str(same), str(out), "P 4(3) 2(1) 2")
    check("an unresolvable group name is refused before anything is read",
          ok and "space-group name" in why, why[:90])

    check("not one of those refusals wrote a file",
          files_in(out) == [], str(files_in(out)))


def control_write_destination(work) -> None:
    print("\nboth operations write where they are told and nowhere else")
    inp = work / "in"
    out = work / "out_dest"
    out.mkdir(parents=True, exist_ok=True)
    src = inp / "scaled.mtz"
    before = src.read_bytes()
    for label, name in (("a parent-directory name", "../escaped.mtz"),
                        ("an absolute name", str(src)),
                        ("a nested name", "sub/x.mtz")):
        ok, why = refused(R.relabel, str(src), str(out), "P 43 21 2",
                          out_name=name)
        check(f"relabel refuses {label}", ok, why[:70])
    check("nothing escaped the output directory",
          not (work / "escaped.mtz").exists())
    check("and the input is byte-identical", src.read_bytes() == before)

    try:
        rec = R.relabel(str(src), str(out), "P 43 21 2",
                        out_name="ordinary.mtz")
        check("relabel accepts an ordinary name",
              pathlib.Path(rec["output"]).name == "ordinary.mtz")
    except R.ReflectionOpRefused as exc:
        check("relabel accepts an ordinary name", False, str(exc)[:70])

    flags = inp / "flags_full.mtz"
    rows = asu_rows("P 41 21 2", 40)
    write_mtz(flags, "P 41 21 2",
              [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    out2 = work / "out_dest2"
    out2.mkdir(parents=True, exist_ok=True)
    for label, name in (("a parent-directory name", "../escaped2.mtz"),
                        ("an absolute name", str(src)),
                        ("a nested name", "sub/x.mtz")):
        ok, why = refused(R.carry_free_set, str(src), str(flags), str(out2),
                          out_name=name)
        check(f"carry_free_set refuses {label}", ok, why[:70])
    check("nothing escaped the second output directory",
          not (work / "escaped2.mtz").exists())

    try:
        R.relabel(str(src), str(inp), "P 43 21 2")
        check("an output directory holding an input is refused", False,
              "it was written")
    except WouldModifyInput as exc:
        check("an output directory holding an input is refused", True,
              str(exc)[:60])
    except Exception as exc:                                # noqa: BLE001
        check("an output directory holding an input is refused", False,
              f"raised {type(exc).__name__}")


# ------------------------------------------------------------------ the carry

SF_CIF = """data_synthetic
_cell.length_a      70.0
_cell.length_b      80.0
_cell.length_c      90.0
_cell.angle_alpha   90.0
_cell.angle_beta   100.0
_cell.angle_gamma   90.0
_symmetry.space_group_name_H-M  'P 1 2 1'
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_refln.status
_refln.F_meas_au
_refln.F_meas_sigma_au
1 0 1 o 100.0 5.0
1 1 1 f 110.0 5.0
2 0 1 o 120.0 5.0
2 1 1 o 130.0 5.0
"""


def control_carry_positive(work) -> None:
    print("\ncarry_free_set: the case it must do")
    inp = work / "in"
    out = work / "out_carry"
    out.mkdir(parents=True, exist_ok=True)
    rows = asu_rows("P 41 21 2", 40, nan_at=3)
    dest = inp / "intensities.mtz"
    write_mtz(dest, "P 41 21 2", rows)
    # A flag source over the first 30 indices only, so ten reflections
    # have no flag to carry and one source row carries no value.
    flag_rows = [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
                 for i, r in enumerate(rows[:30])]
    flag_rows[5][3] = NAN
    flags = inp / "refined.mtz"
    write_mtz(flags, "P 41 21 2", flag_rows,
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    before_data = np.array(gemmi.read_mtz_file(str(dest)), copy=True)
    before_bytes = dest.read_bytes()
    unmatched_index = (int(rows[35][0]), int(rows[35][1]), int(rows[35][2]))

    rec = R.carry_free_set(str(dest), str(flags), str(out))
    back = gemmi.read_mtz_file(str(rec["output"]))
    written = np.array(back, copy=True)
    check("the reflection count is unchanged",
          back.nreflections == len(rows), str(back.nreflections))
    ok, why = R.values_match(before_data, written[:, :before_data.shape[1]])
    check("every index, intensity and sigma is unchanged", ok, why)
    check("the input is byte-identical", dest.read_bytes() == before_bytes)
    check("the flag column is added last, with the source's label and "
          "type I",
          [c.label for c in back.columns][-1] == "FreeR_flag" and
          back.columns[-1].type == "I",
          f"{[c.label for c in back.columns][-1]} "
          f"({back.columns[-1].type})")
    check("the flag is identified by the package's own rule, and the rule "
          "used is recorded",
          rec["flag_column"] == "FreeR_flag" and
          rec["flag_identified_by"] == "matched by label",
          rec["flag_identified_by"])
    check("29 reflections carry a flag and 11 are left without one",
          rec["matched_with_a_value"] == 29 and
          rec["matched_but_missing_in_source"] == 1 and
          rec["unmatched_left_missing"] == 10 and
          rec["left_without_a_flag"] == 11,
          f"{rec['matched_with_a_value']} with a value, "
          f"{rec['matched_but_missing_in_source']} matched and missing, "
          f"{rec['unmatched_left_missing']} unmatched")

    miller = back.make_miller_array()
    got = written[:, -1]
    position = {(int(h), int(k), int(l)): i
                for i, (h, k, l) in enumerate(miller)}
    check("a reflection the source does not cover is left MISSING rather "
          "than given a value",
          np.isnan(got[position[unmatched_index]]),
          f"{unmatched_index} carries {got[position[unmatched_index]]}")
    source_flags = {(int(r[0]), int(r[1]), int(r[2])): r[3]
                    for r in flag_rows}
    mismatched = [t for t, v in source_flags.items()
                  if v == v and got[position[t]] != v]
    check("every carried flag equals the value in the source",
          not mismatched, f"{len(mismatched)} differ")
    check("the matched reflection whose source row carried no value is "
          "left missing too",
          np.isnan(got[position[(int(flag_rows[5][0]),
                                 int(flag_rows[5][1]),
                                 int(flag_rows[5][2]))]]))
    check("the value histogram is reported rather than a test-set size "
          "inferred from it",
          set(rec["flag_value_histogram"]) == {"0", "1"} and
          sum(rec["flag_value_histogram"].values()) == 29,
          str(rec["flag_value_histogram"]))
    check("the coverage sentence names the number left without a flag and "
          "the resolution range they span",
          "11 are left missing" in rec["coverage"] and
          "span d = " in rec["coverage"], rec["coverage"][:80])

    # The other branch of that sentence, over a source covering everything.
    full = inp / "flags_full.mtz"
    if not full.exists():
        write_mtz(full, "P 41 21 2",
                  [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
                   for i, r in enumerate(rows)],
                  columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    out_full = work / "out_carry_full"
    out_full.mkdir(parents=True, exist_ok=True)
    rec_full = R.carry_free_set(str(dest), str(full), str(out_full))
    check("a source covering every reflection reports full coverage, "
          "which is a different sentence",
          rec_full["left_without_a_flag"] == 0 and
          "covers the whole file" in rec_full["coverage"],
          rec_full["coverage"][:70])


def control_carry_from_sf_mmcif(work) -> None:
    print("\ncarry_free_set: the archive's own structure-factor file as "
          "the source")
    inp = work / "in"
    out = work / "out_carry_sf"
    out.mkdir(parents=True, exist_ok=True)
    sfcif = inp / "data-sf.cif"
    sfcif.write_text(SF_CIF)
    dest = inp / "mono_intensities.mtz"
    write_mtz(dest, "P 1 2 1",
              [[1, 0, 1, 100.0, 5.0], [1, 1, 1, 110.0, 5.0],
               [2, 0, 1, 120.0, 5.0], [3, 1, 1, 140.0, 5.0]],
              cell=MONOCLINIC)
    rec = R.carry_free_set(str(dest), str(sfcif), str(out))
    check("the flag source is read as a structure-factor mmCIF and the "
          "record says so", rec["flag_source_format"] == "sf-mmcif",
          rec["flag_source_format"])
    back = gemmi.read_mtz_file(str(rec["output"]))
    written = np.array(back, copy=True)
    position = {(int(h), int(k), int(l)): i for i, (h, k, l)
                in enumerate(back.make_miller_array())}
    got = written[:, -1]
    check("the reflection marked 'f' carries 0 and one marked 'o' carries "
          "1, which is the mapping the record states",
          got[position[(1, 1, 1)]] == 0 and got[position[(1, 0, 1)]] == 1,
          f"f -> {got[position[(1, 1, 1)]]}, o -> {got[position[(1, 0, 1)]]}")
    check("and the reflection absent from the source is left missing",
          np.isnan(got[position[(3, 1, 1)]]))
    check("the record names where the flag came from",
          "_refln.status" in rec["flag_provenance"],
          rec["flag_provenance"][:70])


def control_carry_refusals(work) -> None:
    print("\ncarry_free_set: the cases it must refuse")
    inp = work / "in"
    out = work / "out_carry_refused"
    out.mkdir(parents=True, exist_ok=True)
    rows = asu_rows("P 41 21 2", 30)
    dest = inp / "intensities.mtz"
    flags = inp / "refined.mtz"

    # 1. Two files that state different space groups.
    other = inp / "flags_other_group.mtz"
    write_mtz(other, "P 43 21 2",
              [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(other), str(out))
    check("a space-group disagreement is refused, and the refusal names "
          "both groups and the operation that resolves it",
          ok and "P 41 21 2" in why and "P 43 21 2" in why
          and "relabel" in why, why[:90])

    # 2. Two cells that are not one crystal.
    stretched = inp / "flags_other_cell.mtz"
    write_mtz(stretched, "P 41 21 2",
              [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")),
              cell=(84.0, 84.0, 120.0, 90.0, 90.0, 90.0))
    ok, why = refused(R.carry_free_set, str(dest), str(stretched), str(out))
    check("cells differing by more than the stated tolerance are refused",
          ok and "cells differ" in why, why[:90])

    # 3. A destination that already has a test set.
    ok, why = refused(R.carry_free_set, str(flags), str(flags), str(out))
    check("a destination that already carries a test set is refused",
          ok and "already carries a test-set flag" in why, why[:90])

    # 4. A source with no flag at all.
    noflag = inp / "amplitudes_only.mtz"
    write_mtz(noflag, "P 41 21 2",
              [[r[0], r[1], r[2], 50.0, 2.0] for r in rows],
              columns=(("F", "F"), ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(noflag), str(out))
    check("a source carrying no test set is refused",
          ok and "no test-set flag to copy" in why, why[:90])

    # 5. An integer column that is a counter rather than a flag.
    counter = inp / "with_counter.mtz"
    write_mtz(counter, "P 41 21 2",
              [[r[0], r[1], r[2], float(300 + i), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("BATCH_NUMBER", "I"), ("F", "F"), ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(counter), str(out))
    check("an integer column of large distinct values is rejected as a "
          "counter, with the reason reported",
          ok and "counter rather than a flag" in why, why[:90])

    # 6. Two columns that could each be the flag.
    ambiguous = inp / "two_candidates.mtz"
    write_mtz(ambiguous, "P 41 21 2",
              [[r[0], r[1], r[2], float(i % 10 == 0), float(i % 7 == 0),
                50.0, 2.0] for i, r in enumerate(rows)],
              columns=(("SET_A", "I"), ("SET_B", "I"), ("F", "F"),
                       ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(ambiguous), str(out))
    check("two plausible flag columns are refused rather than one being "
          "chosen", ok and "could each be a test-set flag" in why, why[:90])

    # 7. A repeated Miller index, where a match would depend on row order.
    duplicated = inp / "duplicate_index.mtz"
    dup_rows = [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
                for i, r in enumerate(rows)]
    dup_rows.append(list(dup_rows[0]))
    dup_rows[-1][3] = 1.0 - dup_rows[0][3]
    write_mtz(duplicated, "P 41 21 2", dup_rows,
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(duplicated), str(out))
    check("a repeated Miller index is refused", ok and "repeats" in why,
          why[:90])

    # 8. A flag column holding a fractional value.
    fractional = inp / "fractional_flag.mtz"
    frac_rows = [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
                 for i, r in enumerate(rows)]
    frac_rows[2][3] = 0.5
    write_mtz(fractional, "P 41 21 2", frac_rows,
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(fractional), str(out))
    check("a flag column holding a non-integral value is refused whatever "
          "its label says", ok and "non-integral" in why, why[:90])

    # 9. Two files that share no index at all.
    disjoint = inp / "disjoint.mtz"
    write_mtz(disjoint, "P 41 21 2",
              [[r[0] + 100, r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    ok, why = refused(R.carry_free_set, str(dest), str(disjoint), str(out))
    check("two files sharing no index carry nothing, which is reported as "
          "unapplied rather than as an empty success",
          ok and why == R.ON_NOTHING["carry_free_set"], why[:90])
    check("and that declaration says NOT A PASS",
          R.ON_NOTHING["carry_free_set"].startswith("NOT A PASS"))

    # 10. An unmerged source.
    unmerged = inp / "unmerged_flags.mtz"
    write_mtz(unmerged, "P 41 21 2",
              [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")),
              batches=2)
    ok, why = refused(R.carry_free_set, str(dest), str(unmerged), str(out))
    check("an unmerged flag source is refused", ok and "unmerged" in why,
          why[:90])

    check("not one of those refusals wrote a file",
          files_in(out) == [], str(files_in(out)))


def control_the_checks_decide(work) -> None:
    """The two operations are judged by the finding they are there to clear.

    `data.free_set` is run on the intensity file before the operations and
    on the file they produce. The verdict is the package's check, not an
    assertion made in this file.
    """
    print("\nwhat the package's own checks say before and after")
    inp = work / "in"
    scaled = inp / "scaled.mtz"
    flags = inp / "flags_full.mtz"
    out_a = work / "out_judged_relabel"
    out_b = work / "out_judged_carry"
    for d in (out_a, out_b):
        d.mkdir(parents=True, exist_ok=True)

    def free_set_severities(path):
        ctx = Context(model_path=str(path), sf_path=str(path),
                      mtz=gemmi.read_mtz_file(str(path)), sf_format="mtz")
        return [f.severity for f in data_checks.free_set(ctx)]

    before = free_set_severities(scaled)
    check("data.free_set reports a BLOCKER on an intensity file with no "
          "test set", BLOCKER in before, str(before))
    rec = R.relabel(str(scaled), str(out_a), "P 43 21 2")
    flags96 = inp / "flags_full_96.mtz"
    rows = asu_rows("P 41 21 2", 40)
    write_mtz(flags96, "P 43 21 2",
              [[r[0], r[1], r[2], float(i % 10 == 0), 50.0, 2.0]
               for i, r in enumerate(rows)],
              columns=(("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")))
    rec2 = R.carry_free_set(rec["output"], str(flags96), str(out_b))
    after = free_set_severities(rec2["output"])
    check("and no BLOCKER on the file the two operations produce",
          BLOCKER not in after, str(after))
    check("the test set the check then reads is the one carried, not a "
          "regenerated one",
          rec2["matched_with_a_value"] == 40 and
          rec2["flag_value_histogram"].get("1") == 4,
          f"{rec2['matched_with_a_value']} carried, "
          f"{rec2['flag_value_histogram']}")
    del flags


# The sections, in the order they run. The ones taking the workspace build
# their own fixtures inside it, and each runs whether or not an earlier one
# finished.
SECTIONS = (
    ("the space-group table", control_space_group_table, False),
    ("values_match", control_values_match, False),
    ("the shared flag policy", control_flag_policy_is_shared, False),
    ("relabel, the case it must do", control_relabel_positive, True),
    ("relabel, the cases it must refuse", control_relabel_refusals, True),
    ("the write destination", control_write_destination, True),
    ("carry_free_set, the case it must do", control_carry_positive, True),
    ("carry_free_set from a structure-factor mmCIF",
     control_carry_from_sf_mmcif, True),
    ("carry_free_set, the cases it must refuse",
     control_carry_refusals, True),
    ("what the package's own checks say", control_the_checks_decide, True),
)


def main() -> int:
    try:
        work = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_refl_ops_"))
        (work / "in").mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"NOT A PASS: no workspace could be created ({exc}), so no "
              f"control was attempted and nothing was established.")
        return 2
    completed = 0
    try:
        for label, fn, needs_work in SECTIONS:
            try:
                fn(work) if needs_work else fn()
                completed += 1
            except Exception as exc:                        # noqa: BLE001
                import traceback
                traceback.print_exc()
                # A failed arm, not a skip. An exception out of an
                # operation under test is a failure of the operation.
                # Reported as could-not-run, it would be recorded as a
                # skip by the wrapper that runs this file, and a skip
                # does not fail the run.
                check(f"the section '{label}' ran to completion", False,
                      f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass, over "
          f"{completed} of {len(SECTIONS)} sections that ran to "
          f"completion")
    print("  WHAT THIS DOES NOT CHECK. Every file here is synthetic, so "
          "these arms demonstrate the operations' behaviour and measure no "
          "rate on real depositions. Nothing here establishes that a "
          "carried test set is the set a refinement withheld, which no "
          "reflection file can show. The space-group table is checked for "
          "the seven settings listed above and not for the whole table. "
          "The output is written by gemmi rather than patched, so a header "
          "record gemmi does not model is not covered.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
