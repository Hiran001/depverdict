# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An observed reflection the status column marks free is held out of the
refinement even where its numeric free flag is missing.

A structure-factor mmCIF can state the test set twice, in `_refln.status`
and in the free-flag column, and a flag can be missing on some rows. What
each arm establishes, reading the written MTZ back as REFMAC reads it:

  * **Every observed reflection marked 'f' is in the test set**, under each
    convention for the flag's value and each `--free-set` choice.
  * **That holds in a file whose two columns also conflict**: with every
    kind of row in one file, each choice holds out exactly its own set and
    the reflections marked 'f' that have no flag.
  * **No observed reflection is handed to REFMAC without a flag**: one
    marked 'o' or '<' with none is in the working set, and the record
    counts the reflections that had none.
  * **A missing flag on a reflection with no observation changes nothing.**
  * **The check is made against the status column**: a conversion that loses
    one of its free reflections is refused, not recorded as verified.
  * **A file with every flag present is converted as it was**, whatever the
    choice.

Every file is built here. None needs CCP4 or the network.
"""
from __future__ import annotations

import pathlib
import sys

import gemmi
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.refine import refmac  # noqa: E402

N = 200
FREE = frozenset(range(10, N + 1, 10))
#: (the flag's value on the test set, on the working set)
CONVENTIONS = {"ccp4": (0, 1), "xplor": (1, 0), "other": (5, 0)}


def _hkl(i):
    return (i - 1) // 10 + 1, (i - 1) % 10 + 1, 1


def _write(path, convention="other", no_flag=(), status=None, unobserved=(),
           flagged_free=FREE):
    free, work = CONVENTIONS[convention]
    doc = gemmi.cif.Document()
    b = doc.add_new_block("test")
    for d in "abc":
        b.set_pair(f"_cell.length_{d}", "50")
    for a in ("alpha", "beta", "gamma"):
        b.set_pair(f"_cell.angle_{a}", "90")
    b.set_pair("_symmetry.space_group_name_H-M", "'P 1'")
    loop = b.init_loop("_refln.", [
        "index_h", "index_k", "index_l", "status", "pdbx_r_free_flag",
        "F_meas_au", "F_meas_sigma_au"])
    for i in range(1, N + 1):
        st = (status or {}).get(i, "f" if i in FREE else "o")
        fl = "?" if i in no_flag else str(free if i in flagged_free else work)
        f = ("?", "?") if i in unobserved else ("7", "1")
        loop.add_row([*map(str, _hkl(i)), st, fl, *f])
    doc.write_file(str(path))
    return path


def _convert(src, out, choice=None):
    """(flag per reflection number, the value REFMAC reads as free, record)
    of the file REFMAC would be handed."""
    out.mkdir()
    with refmac.free_set_choice(choice):
        mtz_path, _made, rec = refmac._ensure_mtz_for_refinement(src, out)
    mtz = gemmi.read_mtz_file(str(mtz_path))
    flags = np.asarray(mtz.column_with_label(rec["flag_label"]).array, float)
    number = {_hkl(i): i for i in range(1, N + 1)}
    by = {number[tuple(int(x) for x in hkl)]: v
          for hkl, v in zip(mtz.make_miller_array(), flags)}
    return by, refmac.refmac_test_value(flags), rec


def _held_out(by, value):
    return {i for i, v in by.items() if v == value}


@pytest.mark.parametrize("choice", [None, "status", "flag"])
@pytest.mark.parametrize("convention", sorted(CONVENTIONS))
@pytest.mark.parametrize("missing", [{10}, {10, 50, 200}])
def test_every_observed_reflection_marked_f_is_held_out(
        tmp_path, convention, choice, missing):
    src = _write(tmp_path / "sf.cif", convention, no_flag=missing)
    by, value, rec = _convert(src, tmp_path / "o", choice)
    assert _held_out(by, value) == FREE
    assert not any(np.isnan(v) for v in by.values())
    assert rec["verified_per_index"] is True
    assert rec["test_reflections_with_an_observation"] == len(FREE)
    n = rec["observed_reflections_without_a_flag"]
    assert (n["n"], n["in_the_test_set_by_status_f"],
            n["in_the_working_set"]) == (len(missing), len(missing), 0)


@pytest.mark.parametrize("convention", sorted(CONVENTIONS))
def test_every_kind_of_row_in_one_file_under_each_choice(tmp_path, convention):
    """Rows 1 to 9 and 10 hold one case each, beside 19 ordinary free
    reflections (20, 30, ... 200) that both columns mark."""
    status = {1: "f", 2: "o", 3: "o", 4: "<", 5: "<", 6: "f", 7: "o",
              8: "f", 10: "f"}
    src = _write(
        tmp_path / "sf.cif", convention, status=status,
        no_flag={3, 5, 7, 8, 10},
        # 1: marked f, flag working. 2 and 4: marked o and <, flag free.
        # 3 and 5: marked o and <, no flag. 6: as 1, not observed.
        # 7 and 8: marked o and f, no flag, not observed. 10: marked f, no flag.
        flagged_free=(FREE - {10}) | {2, 4}, unobserved={6, 7, 8})
    observed = set(range(1, N + 1)) - {6, 7, 8}
    ordinary = FREE - {10}
    with pytest.raises(refmac.FreeSetsDisagree):
        _convert(src, tmp_path / "none")
    for choice, want in (("status", ordinary | {1, 10}),
                         ("flag", ordinary | {2, 4, 10})):
        by, value, rec = _convert(src, tmp_path / choice, choice)
        assert _held_out(by, value) & observed == want, choice
        assert not any(np.isnan(by[i]) for i in observed)
        assert rec["verified_per_index"] is True
        assert rec["test_reflections_with_an_observation"] == len(want)
        n = rec["observed_reflections_without_a_flag"]
        assert (n["n"], n["in_the_test_set_by_status_f"],
                n["in_the_working_set"]) == (3, 1, 2)


def test_the_rule_is_stated_in_the_record(tmp_path):
    """The run record's own rule says what a missing flag does, so the
    count beside it can be read."""
    _by, _value, rec = _convert(_write(tmp_path / "sf.cif", no_flag={10}),
                                tmp_path / "o")
    assert "a measured reflection whose flag is missing" in rec["rule"]


@pytest.mark.parametrize("name", ["depverdict/cli.py", "depverdict/server.py",
                                  "GUIDE.md", "docs/INPUTS.md"])
def test_the_rule_is_stated_where_a_user_reads_it(name):
    """The option's help, the tool's description and both documents say it.
    A copy of the package without its documents declares those two arms not
    run."""
    path = pathlib.Path(__file__).resolve().parent.parent / name
    if name.endswith(".md") and not path.is_file():
        pytest.skip(f"NOT RUN, not a pass: {name} is not in this copy")
    text = " ".join(path.read_text().replace('"', " ").split())
    assert "held out whatever the choice" in text


@pytest.mark.parametrize("status", ["o", "<"])
def test_a_reflection_not_marked_f_is_in_the_working_set(tmp_path, status):
    src = _write(tmp_path / "sf.cif", "ccp4", no_flag={11, 12},
                 status={11: status, 12: status})
    by, value, rec = _convert(src, tmp_path / "o")
    assert _held_out(by, value) == FREE
    assert not any(np.isnan(v) for v in by.values())
    n = rec["observed_reflections_without_a_flag"]
    assert (n["n"], n["in_the_test_set_by_status_f"],
            n["in_the_working_set"]) == (2, 0, 2)


def test_a_missing_flag_with_no_observation_changes_nothing(tmp_path):
    src = _write(tmp_path / "sf.cif", "ccp4", no_flag={10, 11},
                 unobserved={10, 11})
    by, value, rec = _convert(src, tmp_path / "o")
    assert _held_out(by, value) == FREE - {10}
    assert "observed_reflections_without_a_flag" not in rec


def test_a_file_that_loses_a_free_reflection_is_not_verified(tmp_path):
    """The reader is handed a conversion whose flag is blank for one free
    reflection, and may not rewrite it."""
    src = _write(tmp_path / "sf.cif", "ccp4")
    out = tmp_path / "o"
    out.mkdir()
    mtz_path, _made, _rec = refmac._ensure_mtz_for_refinement(src, out)
    mtz = gemmi.read_mtz_file(str(mtz_path))
    data = np.array(mtz, copy=True)
    col = [c.label for c in mtz.columns].index("FreeR_flag")
    row = np.where((np.asarray(mtz.make_miller_array())
                    == _hkl(10)).all(axis=1))[0][0]
    for lost_as in (np.nan, 1.0):
        data[row, col] = lost_as
        mtz.set_data(data)
        with pytest.raises(refmac.TestSetNotIdentified):
            refmac.test_set_for_refinement(mtz, src, rewrite=False)


@pytest.mark.parametrize("convention", sorted(CONVENTIONS))
def test_a_file_with_every_flag_is_converted_alike_under_every_choice(
        tmp_path, convention):
    src = _write(tmp_path / "sf.cif", convention)
    got = [_convert(src, tmp_path / str(c), c) for c in
           (None, "status", "flag")]
    for by, value, rec in got:
        assert _held_out(by, value) == FREE
        assert by == got[0][0]
        assert "observed_reflections_without_a_flag" not in rec
