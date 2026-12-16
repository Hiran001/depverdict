# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Two operations on a merged reflection file, each of which refuses rather
than guesses.

`relabel` changes the space group recorded in the header and nothing else.
`carry_free_set` copies an existing free-R flag column into a file that has
none. A deposition needs one reflection file carrying the observations and
the test set the refinement withheld, and the two are routinely in two
files: a scaling output holds the intensities and no flag, and the
refinement output holds the flag and the amplitudes it refined against.

Both operations are writers. They produce a file a depositor will submit,
so each asserts that the observations are the observations it was given.
The index, the intensity, the sigma and the pattern of missing values are
compared element by element after the write, and a failed postcondition
deletes the output and raises.

A missing number in an MTZ is NaN, and NaN does not equal itself. A plain
element-by-element comparison therefore reports every missing value as
changed, and a comparison that ignores NaN reports a value that became
missing as unchanged. `values_match` compares the pattern of missing values
first and the numbers afterwards, which excludes both readings.

Scope of the two operations:

* Neither moves an index. A change that would require one is refused and
  named as the operation it is: a reindex, or a re-merge.
* `carry_free_set` does not regenerate a free set. A fresh flag places
  reflections the refinement fitted into the test set, so an R-free
  computed afterwards is measured partly on fitted reflections and reads
  lower than a true one. A reflection the flag source does not cover is
  left missing, and the number left unflagged is reported beside the
  number carried.
* Neither decides which value in a flag column designates the test set.
  That is a convention of the program that wrote the column, and a CCP4
  column commonly holds twenty bins where one of them is the test set.
  `carry_free_set` reports the value histogram and copies the column
  unchanged. The check `depverdict.checks.data.free_set` reads a column
  under the convention it names, and that policy is not restated in this
  module.

A caller that chains the two gives each operation its own output
directory. An output of one operation is an input to the next, and
`ReadOnlyGuard` refuses to write into a directory that holds an input, so a
second operation given the first one's output directory is refused by name.
Sibling subdirectories of one parent are accepted, which also makes each
step's output attributable.

The file is re-encoded rather than patched. Both operations write through
gemmi, so the output is a new MTZ rather than the input with one field
altered. What is asserted is the data and the enumerated header fields, not
byte equality outside an insertion point. A header record this reader does
not model is not carried, and both operations therefore refuse an unmerged
file, whose batch headers are most of what it is.

Reference data. The only external table either operation consults is
gemmi's space-group table, compiled into the gemmi extension module. It is
a bundled snapshot of the International Tables settings, selected by
`sys.path` order and not by content, and more than one copy can be
installed on a machine: a CCP4 installation ships its own. Every record
therefore names the version and the file in use, so a verdict can be
attributed to a table. `tests/test_reflection_operations.py` checks the
entries these operations depend on against the published International
Tables numbers and against the enantiomorph relation computed from the
table's own operators, which is a comparison with something outside the
file. No Chemical Component Dictionary, no monomer library and no network
is used.

ON NOTHING. Each operation's behaviour on an empty input is declared in
`ON_NOTHING` below, and the declaration is the text the refusal is built
from, so the two cannot drift apart.
"""
from __future__ import annotations

import hashlib
import pathlib

import gemmi
import numpy as np

from ..refine.refmac import _WANTED, _looks_like_a_flag, free_flag_column
from ..safety import (InputCorrupted, ReadOnlyGuard, UnsafeDestination,
                      safe_destination)

# MTZ column types that hold an observation: "J" for an intensity, "F" for
# an amplitude, "K" and "G" for their anomalous pairs, "D" for an anomalous
# difference. The types left out hold something else: "H" a Miller index,
# "Q", "M" and "L" an uncertainty, "P" a phase, "W" a weight, "B" a batch
# number, and "I" an integer such as a test-set flag.
OBSERVATION_TYPES = ("J", "F", "K", "G", "D")

# A free-set flag is recognised from the labels sites use for one and from
# the column's own values. Both rules are `depverdict.refine.refmac`'s,
# imported rather than restated: a file this package would refine against a
# column and a file this package would write a column into must agree about
# what a test flag is. A control asserts the two are the same objects.
FREE_LABELS = _WANTED["FREE"]

# How far two cells may differ before the two files stop being one crystal.
# An index means a different reflection under a different cell, so matching
# across a real difference pairs numbers that do not belong together.
# Reprocessing the same images moves a cell by much less than this.
CELL_TOLERANCE_FRACTION = 0.01
CELL_TOLERANCE_DEGREES = 1.0

ON_NOTHING = {
    "relabel": (
        "NOT A PASS: the target space group forbids reflections the "
        "current one allows, and no reflection in this file carries an "
        "observation, so whether any forbidden reflection was measured "
        "cannot be established. Nothing was written."),
    "carry_free_set": (
        "NOT A PASS: no reflection in the intensity file has a matching "
        "index in the flag source, so no flag was carried and the output "
        "would hold an empty column. Nothing was written."),
}


class ReflectionOpRefused(ValueError):
    """A precondition is not met, so nothing was written."""


def values_match(before: np.ndarray, after: np.ndarray) -> tuple:
    """(whether the two arrays hold the same numbers, why not).

    Missing values are compared as a pattern and the numbers afterwards
    with NaN equal to NaN, because NaN does not equal itself: a plain
    comparison calls every missing value changed, and an NaN-tolerant
    comparison alone cannot see a value that became missing.
    """
    if before.shape != after.shape:
        return False, (f"the data changed shape, {before.shape} to "
                       f"{after.shape}")
    mb, ma = np.isnan(before), np.isnan(after)
    if not np.array_equal(mb, ma):
        appeared = int((ma & ~mb).sum())
        vanished = int((mb & ~ma).sum())
        return False, (f"{appeared + vanished} value(s) changed "
                       f"missingness: {appeared} became missing and "
                       f"{vanished} acquired a number")
    if not np.array_equal(before, after, equal_nan=True):
        bad = np.argwhere((before != after) & ~mb)
        where = ", ".join(f"row {int(r)} column {int(c)}"
                          for r, c in bad[:3])
        return False, f"{len(bad)} value(s) changed: {where}"
    return True, ""


def _table_provenance() -> dict:
    """Which space-group table answered, so a verdict can be attributed."""
    return {"library": "gemmi", "version": gemmi.__version__,
            "module": getattr(gemmi, "__file__", "")}


def _group_record(sg) -> dict:
    """A space group identified by content as well as by name."""
    ops = sorted(op.triplet() for op in sg.operations())
    return {"hm": sg.hm, "xhm": sg.xhm(), "number": sg.number,
            "hall": sg.hall, "short_name": sg.short_name(),
            "laue_class": sg.laue_str(), "point_group": sg.point_group_hm(),
            "centring": sg.centring_type(),
            "crystal_system": sg.crystal_system_str(),
            "n_operations": len(ops),
            "operations_sha256_16": hashlib.sha256(
                "|".join(ops).encode()).hexdigest()[:16],
            "reciprocal_asu": gemmi.ReciprocalAsu(sg).condition_str()}


def _resolve_group(value) -> "gemmi.SpaceGroup":
    """A space group from a name or an International Tables number.

    A number is accepted because a name is a spelling, and a spelling the
    table does not hold does not resolve: `P 4(3) 2(1) 2` names the same
    group as `P 43 21 2` and is not found.
    """
    if isinstance(value, gemmi.SpaceGroup):
        return value
    text = str(value).strip()
    sg = None
    if text.isdigit():
        sg = gemmi.find_spacegroup_by_number(int(text))
        if sg is None:
            raise ReflectionOpRefused(
                f"{text} is not a space-group number in the table in use "
                f"({_table_provenance()['library']} "
                f"{_table_provenance()['version']}). Nothing was written.")
        return sg
    sg = gemmi.find_spacegroup_by_name(text)
    if sg is None:
        raise ReflectionOpRefused(
            f"{text!r} is not a space-group name the table in use can "
            f"resolve. Give the International Tables number instead, or the "
            f"Hermann-Mauguin name with single spaces, for example "
            f"'P 43 21 2' or 96. Nothing was written.")
    return sg


def _read_mtz(path, guard: ReadOnlyGuard, role: str,
              require_mtz: bool = True, test_set: dict | None = None) -> tuple:
    """(mtz, format name) for a reflection file, or a refusal.

    `require_mtz` is set for the file an output is derived from. Converting
    a structure-factor mmCIF and writing the result as an MTZ would change
    the format and drop every category the converter does not model, which
    is a different operation from the one asked for. The flag source is
    read in either format, because nothing is written to it and the
    archive's own structure-factor file carries the test set in
    `_refln.status`. A structure-factor mmCIF read here has its deposited
    test set carried in the convention the refinement reads
    (`refine.refmac.test_set_for_refinement`), and where `test_set` is a
    dict that function's record is put in it under "record".
    """
    from ..run import read_reflections
    p = guard.register(path)
    mtz, fmt, errors = read_reflections(p)
    if mtz is None:
        raise ReflectionOpRefused(
            f"the {role} {p} could not be read as reflection data. "
            + " | ".join(errors) + ". Nothing was written.")
    if fmt == "sf-mmcif" and not require_mtz:
        from ..refine.refmac import (TestSetNotIdentified,
                                     test_set_for_refinement)
        try:
            _rec = test_set_for_refinement(mtz, p)
        except TestSetNotIdentified as exc:
            raise ReflectionOpRefused(
                f"the {role}: {exc}. Nothing was written.") from exc
        if test_set is not None:
            test_set["record"] = _rec
    if require_mtz and fmt != "mtz":
        raise ReflectionOpRefused(
            f"the {role} {p} reads as {fmt} and not as an MTZ. This "
            f"operation writes an MTZ, so running it on a "
            f"structure-factor mmCIF would convert the format as well, "
            f"dropping every category the converter does not model. "
            f"Convert it deliberately first if that is what is wanted. "
            f"Nothing was written.")
    if mtz.nreflections <= 0:
        # Unreachable through this reader: gemmi raises on an MTZ carrying
        # no reflections, and the structure-factor mmCIF route asserts a
        # positive count before returning. The refusal is kept because
        # every count below is zero over an empty file and every condition
        # on one holds, so no route into this function may reach the
        # counting with nothing to count.
        raise ReflectionOpRefused(
            f"the {role} {p} carries no reflections. NOT A PASS: nothing "
            f"was checked and nothing was written.")
    if len(mtz.batches):
        raise ReflectionOpRefused(
            f"the {role} {p} is unmerged: it carries {len(mtz.batches)} "
            f"batch header(s). These operations are for merged data. An "
            f"unmerged file holds the whole sphere rather than one "
            f"asymmetric unit, its batch headers are most of what it is, "
            f"and a space-group change implies re-merging it. Nothing was "
            f"written.")
    return mtz, fmt


def _observation_columns(mtz) -> list:
    return [c.label for c in mtz.columns if c.type in OBSERVATION_TYPES]


def _has_an_observation(mtz, data: np.ndarray) -> np.ndarray:
    """Per reflection, whether any intensity or amplitude is present."""
    labels = [c.label for c in mtz.columns]
    idx = [labels.index(lab) for lab in _observation_columns(mtz)]
    if not idx:
        return np.zeros(len(data), dtype=bool)
    return np.isfinite(data[:, idx]).any(axis=1)


def _duplicate_indices(miller: np.ndarray) -> tuple:
    """(how many rows repeat an index, up to three examples)."""
    seen, dups = {}, []
    for i, row in enumerate(miller):
        t = (int(row[0]), int(row[1]), int(row[2]))
        if t in seen:
            dups.append(t)
        else:
            seen[t] = i
    return len(dups), dups[:3]


def _flag_candidates(mtz) -> dict:
    """Which column in this file is a test-set flag, and how that was
    decided.

    The rule is `depverdict.refine.refmac`'s, applied here rather than
    restated: a labelled column of type `I` is taken in the label list's
    preference order, and an unlabelled one only when its own values look
    like a flag and the choice is forced. A batch number, an image number
    and a run index are all type `I`, and a column of 300 distinct
    integers is a counter.
    """
    integer = [c.label for c in mtz.columns if c.type == "I"]
    fr = free_flag_column(mtz)
    if fr["how"] == "matched by label":
        return {"chosen": fr["label"], "how": "matched by label",
                "integer_columns": integer, "rejected": []}
    if fr["label"]:
        return {"chosen": fr["label"],
                "how": "the only integer column whose values look like a "
                       "flag",
                "integer_columns": integer, "rejected": fr["rejected"]}
    return {"chosen": "", "how": "", "integer_columns": integer,
            "rejected": fr["rejected"], "ambiguous": fr["ambiguous"]}


def _cell_differences(a, b) -> list:
    out = []
    for name, x, y in (("a", a.a, b.a), ("b", a.b, b.b), ("c", a.c, b.c)):
        if abs(x - y) > CELL_TOLERANCE_FRACTION * max(abs(x), abs(y)):
            out.append(f"{name}: {x:.3f} against {y:.3f}")
    for name, x, y in (("alpha", a.alpha, b.alpha),
                       ("beta", a.beta, b.beta),
                       ("gamma", a.gamma, b.gamma)):
        if abs(x - y) > CELL_TOLERANCE_DEGREES:
            out.append(f"{name}: {x:.2f} against {y:.2f}")
    return out


def _destination(out_dir, name, guard) -> pathlib.Path:
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        return safe_destination(out, name, guard)
    except UnsafeDestination as exc:
        raise ReflectionOpRefused(str(exc)) from exc


def _inputs_intact(guard: ReadOnlyGuard, where: str) -> dict:
    rec = guard.verify_unchanged()
    if not rec["intact"]:
        raise InputCorrupted(rec, where)
    return rec


def relabel(src: str, out_dir: str, space_group, out_name: str = "",
            guard: ReadOnlyGuard | None = None) -> dict:
    """Write a copy of a merged MTZ whose header states a different space
    group, with every reflection left where it is.

    `space_group` is a Hermann-Mauguin name or an International Tables
    number. The copy is written inside `out_dir`, never beside an input,
    and the returned record names what was asserted. Raises
    `ReflectionOpRefused` and writes nothing unless all of the following
    hold, checked in this order:

      1. the source reads as a merged MTZ and carries an intensity or
         amplitude column;
      2. the target group resolves in the space-group table, and the file
         states a group of its own to change from: a file that states none
         gives no way to know what its merged data mean;
      3. the target differs from the current group;
      4. the cell satisfies the target group's lattice constraints;
      5. the Laue class and the centring are unchanged, since a change to
         either means the data were merged under the wrong symmetry and the
         operation needed is a re-merge;
      6. every reflection already lies inside the target group's reciprocal
         asymmetric unit, since otherwise an index would have to move and
         the operation needed is a reindex;
      7. no reflection that the target forbids and the current group allows
         carries an observation.

    Condition 7 is SILENT where the target forbids nothing the current
    group allows, because then no reflection can fall in that class and
    the question does not arise. Where the class is occupied and no
    reflection in the file carries an observation, the condition cannot be
    applied and the operation refuses with `ON_NOTHING['relabel']`.

    The reflection count, every index, every observation, every sigma and
    the pattern of missing values are compared after the write, as is the
    cell, the column list and the column types.
    """
    guard = guard or ReadOnlyGuard()
    mtz, _fmt = _read_mtz(src, guard, "reflection file")
    src_path = pathlib.Path(src).expanduser().resolve()

    if not _observation_columns(mtz):
        raise ReflectionOpRefused(
            f"{src_path} carries no intensity or amplitude column "
            f"(none of types {', '.join(OBSERVATION_TYPES)}); columns "
            f"present: {', '.join(c.label for c in mtz.columns)}. There is "
            f"no observation here whose symmetry a space group would "
            f"describe. Nothing was written.")

    want = _resolve_group(space_group)
    have = mtz.spacegroup
    if have is None:
        raise ReflectionOpRefused(
            f"{src_path} states no space group, so what its merged data "
            f"were averaged under is unknown and a header change cannot be "
            f"shown to leave them meaningful. Establish the group the data "
            f"were merged in first. Nothing was written.")
    if have.xhm() == want.xhm():
        raise ReflectionOpRefused(
            f"{src_path} already states {have.xhm()} (number "
            f"{have.number}), so there is nothing to relabel. Nothing was "
            f"written.")
    if not mtz.cell.is_crystal():
        raise ReflectionOpRefused(
            f"{src_path} carries no unit cell, so the target group's "
            f"lattice constraints cannot be checked. Nothing was written.")
    if not mtz.cell.is_compatible_with_spacegroup(want):
        c = mtz.cell
        raise ReflectionOpRefused(
            f"the cell {c.a:.3f} {c.b:.3f} {c.c:.3f} {c.alpha:.2f} "
            f"{c.beta:.2f} {c.gamma:.2f} does not satisfy the lattice "
            f"constraints of {want.xhm()}, which is "
            f"{want.crystal_system_str()}. A group whose own cell "
            f"constraints the data violate is not a relabel of this file. "
            f"Nothing was written.")
    if (have.laue_str(), have.centring_type()) != \
            (want.laue_str(), want.centring_type()):
        raise ReflectionOpRefused(
            f"{have.xhm()} is Laue class {have.laue_str()} with centring "
            f"{have.centring_type()} and {want.xhm()} is "
            f"{want.laue_str()} with centring {want.centring_type()}. "
            f"Merged data were averaged over the Laue class, so a file "
            f"merged under one cannot be relabelled to another: the "
            f"operation needed is a RE-MERGE from the unmerged "
            f"observations. Nothing was written.")

    data = np.array(mtz, copy=True)
    miller = mtz.make_miller_array()
    asu = gemmi.ReciprocalAsu(want)
    inside_target = np.fromiter(
        (asu.is_in((int(h), int(k), int(l))) for h, k, l in miller),
        dtype=bool, count=len(miller))
    n_outside = int((~inside_target).sum())
    if n_outside:
        examples = ", ".join(
            f"({int(h)} {int(k)} {int(l)})"
            for h, k, l in miller[~inside_target][:3])
        source_asu = gemmi.ReciprocalAsu(have)
        also_outside = sum(
            0 if source_asu.is_in((int(h), int(k), int(l))) else 1
            for h, k, l in miller[~inside_target])
        raise ReflectionOpRefused(
            f"{n_outside} of {len(miller)} reflections lie outside the "
            f"reciprocal asymmetric unit of {want.xhm()} "
            f"({asu.condition_str()}), for example {examples}. Changing "
            f"the header would leave them where no reflection of that "
            f"group can be, so the operation needed is a REINDEX, which "
            f"moves data. {also_outside} of them lie outside the "
            f"asymmetric unit of {have.xhm()} as well, which is a "
            f"property of this file rather than of the change asked for. "
            f"Nothing was written.")

    have_ops, want_ops = have.operations(), want.operations()
    newly_forbidden = np.fromiter(
        (want_ops.is_systematically_absent((int(h), int(k), int(l)))
         and not have_ops.is_systematically_absent(
             (int(h), int(k), int(l)))
         for h, k, l in miller),
        dtype=bool, count=len(miller))
    n_newly_forbidden = int(newly_forbidden.sum())
    observed = _has_an_observation(mtz, data)
    n_observed = int(observed.sum())
    if n_newly_forbidden and not n_observed:
        raise ReflectionOpRefused(ON_NOTHING["relabel"])
    n_forbidden_observed = int((newly_forbidden & observed).sum())
    if n_forbidden_observed:
        examples = ", ".join(
            f"({int(h)} {int(k)} {int(l)})"
            for h, k, l in miller[newly_forbidden & observed][:3])
        raise ReflectionOpRefused(
            f"{n_forbidden_observed} reflection(s) carry an observation "
            f"and are systematically absent in {want.xhm()} while allowed "
            f"in {have.xhm()}, for example {examples}. A measured "
            f"intensity in a class the target group forbids is evidence "
            f"against the target group, so this is not a relabel. Nothing "
            f"was written.")

    before_columns = [(c.label, c.type, c.dataset_id) for c in mtz.columns]
    before_cell = tuple(round(v, 6) for v in (
        mtz.cell.a, mtz.cell.b, mtz.cell.c,
        mtz.cell.alpha, mtz.cell.beta, mtz.cell.gamma))

    name = out_name or f"{src_path.stem}_{want.short_name()}.mtz"
    target = _destination(out_dir, name, guard)
    mtz.spacegroup = want
    mtz.write_to_file(str(target))

    # Postconditions. A relabel that moved or lost a number would be worse
    # than no relabel, because the file looks like the one that went in.
    back = gemmi.read_mtz_file(str(target))
    problems = []
    if back.nreflections != len(data):
        problems.append(f"the reflection count is {back.nreflections} "
                        f"against {len(data)}")
    ok, why = values_match(data, np.array(back, copy=True))
    if not ok:
        problems.append(why)
    after_columns = [(c.label, c.type, c.dataset_id) for c in back.columns]
    if after_columns != before_columns:
        problems.append(f"the column list changed: {before_columns} to "
                        f"{after_columns}")
    after_cell = tuple(round(v, 6) for v in (
        back.cell.a, back.cell.b, back.cell.c,
        back.cell.alpha, back.cell.beta, back.cell.gamma))
    if after_cell != before_cell:
        problems.append(f"the cell changed: {before_cell} to {after_cell}")
    if back.spacegroup is None or back.spacegroup.xhm() != want.xhm():
        problems.append(
            f"the written file states "
            f"{back.spacegroup.xhm() if back.spacegroup else None} rather "
            f"than {want.xhm()}")
    if problems:
        target.unlink(missing_ok=True)
        raise ReflectionOpRefused(
            "the written file is not the input with one header field "
            "changed: " + "; ".join(problems) + ". It has been deleted.")

    hand_ops = have.operations()
    hand_partner = None
    if have.is_enantiomorphic():
        try:
            hand_ops.change_basis_forward(have.change_of_hand_op())
            partner = gemmi.find_spacegroup_by_ops(hand_ops)
            hand_partner = partner.xhm() if partner else None
        except Exception:                                   # noqa: BLE001
            hand_partner = None
    if hand_partner == want.xhm():
        relation = (
            f"{have.xhm()} and {want.xhm()} are an enantiomorphic pair: "
            f"the operators of one are those of the other under its own "
            f"change-of-hand operator. The two give identical systematic "
            f"absences and identical Laue symmetry, so indexing and "
            f"scaling cannot choose between them and a scaled file carries "
            f"whichever the program picked. What distinguishes them is the "
            f"structure.")
    else:
        relation = (
            f"{have.xhm()} and {want.xhm()} share Laue class "
            f"{want.laue_str()}, centring {want.centring_type()} and the "
            f"reciprocal asymmetric unit {asu.condition_str()}, and are "
            f"not an enantiomorphic pair. The merged data are equally "
            f"valid under either, and nothing in this operation says which "
            f"is right.")

    return {
        "operation": "relabel",
        "output": str(target),
        "input": str(src_path),
        "input_sha256_16": ReadOnlyGuard.digest(src_path)[:16],
        "space_group_before": _group_record(have),
        "space_group_after": _group_record(want),
        "reflections": int(back.nreflections),
        "observation_columns": _observation_columns(back),
        "reflections_with_an_observation": n_observed,
        "reflections_outside_target_asu": n_outside,
        "reflections_newly_forbidden": n_newly_forbidden,
        "reflections_newly_forbidden_with_an_observation":
            n_forbidden_observed,
        "relation": relation,
        "space_group_table": _table_provenance(),
        "asserted": [
            "the reflection count is unchanged",
            "every index, observation and sigma is unchanged, compared "
            "element by element, with the pattern of missing values "
            "compared separately",
            "the cell, the column labels, the column types and their "
            "datasets are unchanged",
            "every reflection already lay inside the reciprocal "
            "asymmetric unit of the target group, so no index moved",
            "the Laue class and the centring are unchanged, so the data "
            "remain correctly merged",
            "no reflection carrying an observation is systematically "
            "absent in the target group while allowed in the current one",
            "the written file states the target group",
        ],
        "inputs_unchanged": _inputs_intact(guard, "relabel"),
        "what_this_is_not": (
            "This changes which group the file DECLARES. It is not "
            "evidence for that group: the data are equally consistent with "
            "every group this operation would accept, which is why it "
            "accepts them. The evidence lives in the structure, and a "
            "deposition's coordinate file, reflection file and header must "
            "state one group between them. The file is re-encoded by this "
            "writer rather than patched, so header records this reader "
            "does not model are not carried."),
    }


def carry_free_set(intensities: str, flag_source: str, out_dir: str,
                   out_name: str = "",
                   guard: ReadOnlyGuard | None = None) -> dict:
    """Write a copy of a merged intensity MTZ carrying the free-R flag of
    another file, matched on Miller index.

    The flag is copied and never regenerated. A reflection the flag source
    does not cover is left missing, the number left unflagged is in the
    record beside the number carried, and the resolution range of the
    unflagged reflections is reported, since a test set that does not reach
    the edge of the data is the usual reason for the gap.

    Raises `ReflectionOpRefused` and writes nothing unless all of the
    following hold, checked in this order:

      1. the intensity file reads as a merged MTZ and carries an intensity
         or amplitude column; the flag source reads as a merged MTZ or a
         structure-factor mmCIF, the latter carrying its test set in
         `_refln.status`;
      2. the intensity file carries no test-set flag of its own;
      3. the flag source carries exactly one identifiable test-set flag,
         whose values are integral, and the intensity file carries no
         column already under that label;
      4. both files state a space group and the two are the same group;
      5. the two cells agree to within one per cent on each length and one
         degree on each angle;
      6. neither file repeats a Miller index, since a duplicate makes the
         match ambiguous and the answer would depend on which row was read
         last;
      7. at least one reflection matches, which is
         `ON_NOTHING['carry_free_set']` otherwise.

    Condition 4 is what refuses the common case of a scaling output and a
    refinement output that disagree about the space group. Resolve that
    first, with `relabel` where the disagreement is a header field and by
    re-merging where it is not.
    """
    guard = guard or ReadOnlyGuard()
    dest_mtz, _dfmt = _read_mtz(intensities, guard, "intensity file")
    _source_test_set = {}
    flag_mtz, flag_fmt = _read_mtz(flag_source, guard, "flag source",
                                   require_mtz=False,
                                   test_set=_source_test_set)
    dest_path = pathlib.Path(intensities).expanduser().resolve()
    flag_path = pathlib.Path(flag_source).expanduser().resolve()

    if not _observation_columns(dest_mtz):
        raise ReflectionOpRefused(
            f"{dest_path} carries no intensity or amplitude column "
            f"(none of types {', '.join(OBSERVATION_TYPES)}); columns "
            f"present: {', '.join(c.label for c in dest_mtz.columns)}. A "
            f"test set belongs beside observations. Nothing was written.")

    already = _flag_candidates(dest_mtz)
    if already["chosen"]:
        raise ReflectionOpRefused(
            f"{dest_path} already carries a test-set flag "
            f"({already['chosen']}, {already['how']}). A second test set "
            f"is not carried into a file that has one, because which of "
            f"the two the refinement withheld would then be a guess. If "
            f"{already['chosen']} is not a test set, rename or remove it. "
            f"Nothing was written.")

    found = _flag_candidates(flag_mtz)
    if not found["chosen"]:
        if found.get("ambiguous"):
            raise ReflectionOpRefused(
                f"{flag_path} carries {len(found['ambiguous'])} integer "
                f"columns whose values could each be a test-set flag: "
                f"{sorted(found['ambiguous'])}. This refuses rather than "
                f"choosing, because carrying the wrong column destroys the "
                f"one statistic a depositor reads as held out. Rename the "
                f"test-set column to one of {', '.join(FREE_LABELS)}. "
                f"Nothing was written.")
        raise ReflectionOpRefused(
            f"{flag_path} carries no test-set flag to copy. Integer "
            f"columns present: {found['integer_columns'] or 'none'}"
            + (f"; rejected as flags: {found['rejected']}"
               if found["rejected"] else "")
            + f". A flag is recognised by one of the labels "
              f"{', '.join(FREE_LABELS)}, or from its own values where the "
              f"choice is forced. Nothing was written.")
    flag_label = found["chosen"]
    if flag_label in [c.label for c in dest_mtz.columns]:
        raise ReflectionOpRefused(
            f"{dest_path} already carries a column labelled {flag_label}, "
            f"so adding one would leave two columns of that name and every "
            f"later lookup ambiguous. Nothing was written.")

    d_sg, f_sg = dest_mtz.spacegroup, flag_mtz.spacegroup
    if d_sg is None or f_sg is None:
        which = dest_path if d_sg is None else flag_path
        raise ReflectionOpRefused(
            f"{which} states no space group, so whether the two files "
            f"describe one crystal cannot be established and an index in "
            f"one may not be the same reflection in the other. Nothing "
            f"was written.")
    if d_sg.xhm() != f_sg.xhm():
        raise ReflectionOpRefused(
            f"the two files state different space groups: "
            f"{dest_path.name} says {d_sg.xhm()} (number {d_sg.number}) "
            f"and {flag_path.name} says {f_sg.xhm()} (number "
            f"{f_sg.number}). An index means a different reflection under "
            f"a different group, so matching across the two would pair "
            f"numbers that do not belong together. Resolve which group is "
            f"right first: where the disagreement is a header field and "
            f"the data already lie in the asymmetric unit of both, "
            f"`relabel` is that operation. Nothing was written.")
    diffs = _cell_differences(dest_mtz.cell, flag_mtz.cell)
    if diffs:
        raise ReflectionOpRefused(
            f"the two cells differ by more than "
            f"{CELL_TOLERANCE_FRACTION * 100:.0f} per cent on a length or "
            f"{CELL_TOLERANCE_DEGREES:.0f} degree on an angle: "
            + "; ".join(diffs) +
            ". An index is a different reflection under a different cell. "
            "Confirm the two files are the same crystal. Nothing was "
            "written.")

    dest_miller = dest_mtz.make_miller_array()
    flag_miller = flag_mtz.make_miller_array()
    for path, miller in ((dest_path, dest_miller), (flag_path, flag_miller)):
        n_dup, examples = _duplicate_indices(miller)
        if n_dup:
            raise ReflectionOpRefused(
                f"{path} repeats {n_dup} Miller index(es), for example "
                f"{examples}. A match on index would then depend on which "
                f"row was read last, which is not a rule. Merge or split "
                f"the file so each index appears once. Nothing was "
                f"written.")

    flag_data = np.array(flag_mtz, copy=True)
    flag_col = [c.label for c in flag_mtz.columns].index(flag_label)
    source_flags = flag_data[:, flag_col]
    finite = np.isfinite(source_flags)
    non_integral = int((source_flags[finite] !=
                        np.rint(source_flags[finite])).sum())
    if non_integral:
        raise ReflectionOpRefused(
            f"{flag_path} column {flag_label} holds {non_integral} "
            f"non-integral value(s), so it is not a test-set flag whatever "
            f"its label says. Nothing was written.")

    lookup = {}
    for i, (h, k, l) in enumerate(flag_miller):
        lookup[(int(h), int(k), int(l))] = i

    dest_data = np.array(dest_mtz, copy=True)
    carried = np.full(len(dest_data), np.nan, dtype="float32")
    matched_with_value = 0
    matched_source_missing = 0
    for i, (h, k, l) in enumerate(dest_miller):
        j = lookup.get((int(h), int(k), int(l)))
        if j is None:
            continue
        v = source_flags[j]
        if np.isfinite(v):
            carried[i] = v
            matched_with_value += 1
        else:
            matched_source_missing += 1
    matched = matched_with_value + matched_source_missing
    if not matched:
        raise ReflectionOpRefused(ON_NOTHING["carry_free_set"])

    before_columns = [(c.label, c.type, c.dataset_id)
                      for c in dest_mtz.columns]
    before_cell = tuple(round(v, 6) for v in (
        dest_mtz.cell.a, dest_mtz.cell.b, dest_mtz.cell.c,
        dest_mtz.cell.alpha, dest_mtz.cell.beta, dest_mtz.cell.gamma))
    # The base dataset, where a refinement program writes its flag, when
    # the destination has one; otherwise whichever dataset gemmi appends
    # to, recorded either way.
    base = [d.id for d in dest_mtz.datasets if d.id == 0]
    flag_dataset = 0 if base else -1

    name = out_name or f"{dest_path.stem}_with_free_set.mtz"
    target = _destination(out_dir, name, guard)
    dest_mtz.add_column(flag_label, "I", flag_dataset)
    dest_mtz.set_data(
        np.column_stack([dest_data, carried]).astype("float32"))
    dest_mtz.write_to_file(str(target))

    # Postconditions, over the file on disk rather than the object in
    # memory. The flag of every matched reflection equals its source's,
    # every unmatched reflection is still missing, and nothing else moved.
    back = gemmi.read_mtz_file(str(target))
    written = np.array(back, copy=True)
    problems = []
    if back.nreflections != len(dest_data):
        problems.append(f"the reflection count is {back.nreflections} "
                        f"against {len(dest_data)}")
    elif written.shape[1] != dest_data.shape[1] + 1:
        problems.append(f"the written file has {written.shape[1]} columns "
                        f"against {dest_data.shape[1] + 1} expected")
    else:
        ok, why = values_match(dest_data, written[:, :dest_data.shape[1]])
        if not ok:
            problems.append(why)
        got = written[:, -1]
        wrong, leaked = 0, 0
        for i, (h, k, l) in enumerate(back.make_miller_array()):
            j = lookup.get((int(h), int(k), int(l)))
            expect = source_flags[j] if j is not None else np.nan
            if not np.isfinite(expect):
                if np.isfinite(got[i]):
                    leaked += 1
            elif got[i] != expect:
                wrong += 1
        if wrong:
            problems.append(f"{wrong} carried flag(s) do not equal the "
                            f"value in the source")
        if leaked:
            problems.append(f"{leaked} reflection(s) with no flag in the "
                            f"source carry one in the output")
    after_columns = [(c.label, c.type, c.dataset_id) for c in back.columns]
    if after_columns[:len(before_columns)] != before_columns:
        problems.append(f"the existing columns changed: {before_columns} "
                        f"to {after_columns}")
    if after_columns[-1][:2] != (flag_label, "I"):
        problems.append(f"the added column is {after_columns[-1]} rather "
                        f"than ({flag_label}, I)")
    after_cell = tuple(round(v, 6) for v in (
        back.cell.a, back.cell.b, back.cell.c,
        back.cell.alpha, back.cell.beta, back.cell.gamma))
    if after_cell != before_cell:
        problems.append(f"the cell changed: {before_cell} to {after_cell}")
    if back.spacegroup is None or back.spacegroup.xhm() != d_sg.xhm():
        problems.append(
            f"the written file states "
            f"{back.spacegroup.xhm() if back.spacegroup else None} rather "
            f"than {d_sg.xhm()}")
    if problems:
        target.unlink(missing_ok=True)
        raise ReflectionOpRefused(
            "the written file is not the intensity file with one column "
            "added: " + "; ".join(problems) + ". It has been deleted.")

    unmatched = int(len(dest_data) - matched)
    d_all = back.make_d_array()
    unflagged = ~np.isfinite(written[:, -1])
    n_unflagged = int(unflagged.sum())
    histogram = {}
    for v in np.unique(written[:, -1][np.isfinite(written[:, -1])]):
        histogram[str(int(v))] = int((written[:, -1] == v).sum())
    dest_set = {(int(h), int(k), int(l)) for h, k, l in dest_miller}
    source_not_in_dest = sum(
        0 if (int(h), int(k), int(l)) in dest_set else 1
        for h, k, l in flag_miller)

    # The coverage statement is decided by the number left without a flag:
    # the unmatched reflections plus any whose matching row in the source
    # carried no value. The unmatched count alone would call a file
    # complete while some of its rows are empty.
    if n_unflagged:
        coverage = (
            f"{len(dest_data) - n_unflagged} of {len(dest_data)} "
            f"reflections carry a flag and {n_unflagged} are left missing "
            f"({unmatched} with no matching index in the source and "
            f"{matched_source_missing} whose matching row carried no "
            f"value); the unflagged reflections span d = "
            f"{float(d_all[unflagged].max()):.2f} to "
            f"{float(d_all[unflagged].min()):.2f} A. A refinement program "
            f"reading this file decides for itself what an absent flag "
            f"means, so an R-free computed from it is over the flagged "
            f"reflections only.")
    else:
        coverage = (
            f"every one of {len(dest_data)} reflections carries a flag "
            f"from {flag_path.name}, so the test set covers the whole "
            f"file.")
    if flag_fmt == "sf-mmcif":
        _ts = _source_test_set.get("record") or {}
        provenance = (
            f"the flag came from the structure-factor mmCIF "
            f"{flag_path.name}. "
            + (f"Its test set was identified from {_ts['source']} and is "
               f"carried as {flag_label} in the convention the refinement "
               f"reads: "
               + (_ts["written_as"] if _ts.get("rewritten") else
                  f"flag {_ts.get('refmac_reads_value')} on the test set, "
                  f"as the conversion wrote it")
               + "." if _ts.get("identified") else
               "It states no test set (`refine.refmac."
               "test_set_for_refinement`)."))
    else:
        provenance = (
            f"the flag came from column {flag_label} of the MTZ "
            f"{flag_path.name}, {found['how']}.")

    return {
        "operation": "carry_free_set",
        "output": str(target),
        "intensities": str(dest_path),
        "flag_source": str(flag_path),
        "flag_source_format": flag_fmt,
        "flag_source_test_set": _source_test_set.get("record"),
        "intensities_sha256_16": ReadOnlyGuard.digest(dest_path)[:16],
        "flag_source_sha256_16": ReadOnlyGuard.digest(flag_path)[:16],
        "space_group": _group_record(d_sg),
        "reflections": int(back.nreflections),
        "flag_column": flag_label,
        "flag_dataset_id": int(after_columns[-1][2]),
        "flag_identified_by": found["how"],
        "flag_columns_rejected": found["rejected"],
        "matched": matched,
        "matched_with_a_value": matched_with_value,
        "matched_but_missing_in_source": matched_source_missing,
        "unmatched_left_missing": unmatched,
        "unmatched_fraction": round(unmatched / len(dest_data), 6),
        "left_without_a_flag": n_unflagged,
        "flag_source_reflections": int(len(flag_miller)),
        "flag_source_not_in_intensities": source_not_in_dest,
        "flag_value_histogram": histogram,
        "coverage": coverage,
        "flag_provenance": provenance,
        "space_group_table": _table_provenance(),
        "asserted": [
            "the reflection count is unchanged",
            "every index, observation and sigma is unchanged, compared "
            "element by element, with the pattern of missing values "
            "compared separately",
            "the cell, the existing column labels, their types and their "
            "datasets are unchanged",
            "every carried flag equals the value in the source",
            "every reflection the source does not cover is left missing, "
            "never guessed and never generated",
            "the flag column holds only integral values",
            "neither file repeats a Miller index",
        ],
        "inputs_unchanged": _inputs_intact(guard, "carry_free_set"),
        "what_this_is_not": (
            "This is not evidence that the carried set is the set the "
            "refinement withheld. It is the set recorded in the file "
            "supplied as the refinement's, carried across without "
            "regeneration. Which value designates the test set is a "
            "convention of the program that wrote the column, so the "
            "histogram is reported here and the column is copied as it "
            "stands; `depverdict.checks.data.free_set` is what interprets it, "
            "under the convention it names in its own finding. The "
            "file is re-encoded by this writer rather than patched, so "
            "header records this reader does not model are not carried."),
    }
