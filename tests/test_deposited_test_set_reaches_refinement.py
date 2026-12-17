# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The test set a structure-factor mmCIF marks is the one REFMAC reads.

The archive's structure-factor file states the test set twice: the
depositor's flag (`_refln.pdbx_r_free_flag`, in the convention of the
program that wrote it) and the archive's status (`_refln.status` 'f').
REFMAC reads flag 0 as the test set, or 1 where flag 0 is on more than half
of the reflections. A file whose test value is another number would
otherwise be refined with a slice of its working set held out and its test
set refined against. `refine.refmac.test_set_for_refinement` identifies the
deposited test set and carries it in REFMAC's convention, and every reader
on the refinement side goes through it. What each arm establishes:

  * **A test value other than 0 reaches REFMAC as its test set**, through
    the library reader, the file REFMAC is handed, the French-Wilson
    conversion, the free-set carry, and REFMAC itself, whose log counts the
    deposited test reflections. A conversion that copied the flag as
    written would make REFMAC hold out flag 0, which the depositor refined
    against.
  * **Files REFMAC already reads correctly are not touched**: a test value
    of 0, a test value of 1 with flag 0 on most reflections (REFMAC's own
    switch), weak test reflections marked `<` that only their flag places
    in the test set, and observed-status rows carrying no observation.
  * **Flag and status that name different test sets are refused without
    a choice, and follow the status where it is chosen**
    (`refmac.free_set_choice`), and the record names both sets.
  * **A test set the file does not state is a refusal**: a many-valued
    flag with no status 'f', two values on equal numbers of reflections,
    a test set on more than half of the reflections, a repeated index.
  * **REFMAC's own log is the postcondition**: a log stating another flag
    value refuses the result.

Every fixture is built here from the synthetic reflections. The arms that
run REFMAC or ctruncate declare themselves NOT RUN where CCP4 is absent,
which is not a pass.
"""
from __future__ import annotations

import hashlib
import pathlib
import shutil
import sys

import gemmi
import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from depverdict import ccp4  # noqa: E402
from depverdict.refine import refmac  # noqa: E402

ROOT = _HERE.parent
F_MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"

#: The test value the fixtures mark, chosen so that the set REFMAC would
#: take by default (flag 0) is a different set of the same size.
TEST_VALUE = 5


def _source():
    if not F_MTZ.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.mtz is "
                    "absent; tests/make_synthetic.py writes it")
    src = gemmi.read_mtz_file(str(F_MTZ))
    return src, np.array(src, copy=True), [c.label for c in src.columns]


def scheme(n):
    """Flags 0 to 19 spread over the reflections, with a third of the
    reflections carrying 0 moved to 19, so that the set REFMAC takes by
    default (flag 0) differs in size as well as membership from the set
    carrying `TEST_VALUE`."""
    f = (np.arange(n) * 7) % 20
    f[np.flatnonzero(f == 0)[::3]] = 19
    return f


def sf_cif(dest, *, flags=None, status=None, kind="F", missing=None,
           repeat_first=False):
    """A structure-factor mmCIF of the synthetic reflections, with the
    given flag and status columns (either may be None), amplitudes (`kind`
    "F") or intensities ("I"), and `?` for the observation where `missing`
    is true."""
    src, a, lab = _source()
    f, s = a[:, lab.index("F")], a[:, lab.index("SIGF")]
    if kind == "I":
        f, s = f * f, 2.0 * f * s
    c = src.cell
    tags = ["_refln.index_h", "_refln.index_k", "_refln.index_l"]
    tags += ["_refln.status"] if status is not None else []
    tags += ["_refln.pdbx_r_free_flag"] if flags is not None else []
    tags += (["_refln.F_meas_au", "_refln.F_meas_sigma_au"] if kind == "F"
             else ["_refln.intensity_meas", "_refln.intensity_sigma"])
    lines = ["data_r_test_sf",
             f"_cell.length_a {c.a}", f"_cell.length_b {c.b}",
             f"_cell.length_c {c.c}", f"_cell.angle_alpha {c.alpha}",
             f"_cell.angle_beta {c.beta}", f"_cell.angle_gamma {c.gamma}",
             f"_symmetry.space_group_name_H-M '{src.spacegroup.hm}'",
             "loop_"] + tags
    rows = range(len(a))
    if repeat_first:
        rows = [0] + list(rows)
    for i in rows:
        v = ([str(status[i])] if status is not None else []) + \
            ([str(int(flags[i]))] if flags is not None else [])
        obs = (["?", "?"] if missing is not None and missing[i]
               else [f"{f[i]:.3f}", f"{s[i]:.3f}"])
        lines.append(" ".join([str(int(a[i, 0])), str(int(a[i, 1])),
                               str(int(a[i, 2]))] + v + obs))
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")
    return dest


def marked(flags, value=TEST_VALUE):
    return np.where(flags == value, "f", "o")


def index_set(miller, mask):
    return {tuple(int(x) for x in miller[i]) for i in np.flatnonzero(mask)}


def deposited(flags, status):
    """Miller indices of the reflections the fixture marks 'f'."""
    _src, a, _lab = _source()
    return index_set(a[:, :3], np.asarray(status) == "f")


def as_refmac_reads(mtz):
    """Miller indices REFMAC reads as the test set of `mtz`: its
    `FreeR_flag` column, flag 0, or 1 where flag 0 is on more than half of
    the reflections in the file. Written here rather than imported, so the
    oracle does not share code with what it checks; the arm that runs
    REFMAC confirms the rule from REFMAC's own log."""
    fl = np.asarray(mtz.column_with_label("FreeR_flag").array, dtype=float)
    v = 1 if int((fl == 0).sum()) > len(fl) / 2 else 0
    return index_set(np.asarray(mtz.make_miller_array(), dtype=int),
                     fl == v), v


def handed(p, tmp_path, name="out"):
    """(the MTZ written for REFMAC from `p`, the record or None), through
    the conversion `refmac.run` uses: `_ensure_mtz_for_refinement` where
    the package has it and `_ensure_mtz` otherwise, so the arm runs, and
    fails on what it measures, on any version of the package."""
    out = tmp_path / name
    out.mkdir(parents=True, exist_ok=True)
    fn = getattr(refmac, "_ensure_mtz_for_refinement", None)
    if fn is None:
        conv, _c = refmac._ensure_mtz(pathlib.Path(p), out)
        return gemmi.read_mtz_file(str(conv)), None
    conv, _c, rec = fn(pathlib.Path(p), out)
    return gemmi.read_mtz_file(str(conv)), rec


#: The refusal, or the package's general refinement failure where the
#: class is absent, in which case the arm fails as DID NOT RAISE.
NOT_IDENTIFIED = getattr(refmac, "TestSetNotIdentified", refmac.RefmacFailed)
NOT_READ = getattr(refmac, "TestSetNotRead", refmac.RefmacFailed)


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ------------------------------------- a test value other than 0 reaches REFMAC

def test_the_reader_carries_a_test_value_other_than_zero(tmp_path):
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl)
    p = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=st)
    mtz, rec = handed(p, tmp_path)
    got, v = as_refmac_reads(mtz)
    assert v == 0 and got == deposited(fl, st), (v, len(got))
    assert rec["rewritten"] and rec["verified_per_index"], rec
    assert rec["flag_value_on_the_test_set"] == [TEST_VALUE], rec
    assert rec["flag_and_status_agree"] is True, rec


def test_the_file_refmac_is_handed_carries_the_deposited_test_set(tmp_path):
    """`_ensure_mtz_for_refinement` is what `refmac.run` converts with; the
    file it writes is read back and identified again."""
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl)
    p = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=st)
    out = tmp_path / "out"
    out.mkdir()
    conv, converted, rec = refmac._ensure_mtz_for_refinement(p, out)
    assert converted and rec["written_file_checked"] == str(conv)
    got, v = as_refmac_reads(gemmi.read_mtz_file(str(conv)))
    assert v == 0 and got == deposited(fl, st)


def _refmac_or_skip():
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py writes it")


def _free_count_in_log(log):
    import re
    text = pathlib.Path(log).read_text(errors="replace")
    got = re.findall(r'Number of "free" reflections\s+(\d+)', text)
    assert got, "REFMAC's log states no free-reflection count"
    return int(got[-1])


def test_refmac_itself_holds_out_the_deposited_test_set(tmp_path):
    """REFMAC at zero cycles on the synthetic model and a structure-factor
    file whose test value is 5: its own log counts the deposited test
    reflections, not the reflections carrying flag 0."""
    _refmac_or_skip()
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl)
    p = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=st)
    res = refmac.run(str(SYNTH), str(p), str(tmp_path / "out"), ncyc=0,
                     require_ligands_preserved=False)
    n_dep, n_zero = int((st == "f").sum()), int((fl == 0).sum())
    assert n_dep != n_zero, (n_dep, n_zero)
    assert _free_count_in_log(res["log"]) == n_dep, (
        _free_count_in_log(res["log"]), n_dep, n_zero)
    assert res["test_set"]["refmac_log_states"]["value"] == 0, res[
        "test_set"]


def test_the_state_record_names_the_test_set_it_was_measured_on(tmp_path):
    """The state measurement of R-free, which the bar reads for the run's
    input and for every cycle, records the test set it was computed on:
    for a test value of 5, identified from the file and rewritten into
    REFMAC's convention, with REFMAC's log stating flag 0. For an MTZ the
    key is present and None. The record is written with `json.dumps`,
    so it must serialize as it stands."""
    _refmac_or_skip()
    import json
    from depverdict.orchestrate import state
    _src, a, _lab = _source()
    fl = scheme(len(a))
    p = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=marked(fl))
    rec = state.recalculated_fit(str(SYNTH), str(p), str(tmp_path / "st"))
    assert rec["r_free"]["status"] == state.MEASURED, rec["r_free"]
    ts = rec["test_set"]
    assert ts and ts["identified"] and ts["rewritten"], ts
    assert ts["refmac_log_states"]["value"] == 0, ts
    json.dumps(rec)
    mtz = state.recalculated_fit(str(SYNTH), str(F_MTZ),
                                 str(tmp_path / "st_mtz"))
    assert mtz["r_free"]["status"] == state.MEASURED, mtz["r_free"]
    assert "test_set" in mtz and mtz["test_set"] is None, sorted(mtz)


def test_a_log_stating_another_flag_refuses_the_result(tmp_path,
                                                        monkeypatch):
    """The postcondition can fail: where REFMAC's log is read as stating a
    flag other than the one the file was written for, the result is not
    used."""
    _refmac_or_skip()
    from depverdict.refine import paired
    _src, a, _lab = _source()
    fl = scheme(len(a))
    p = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=marked(fl))
    real = paired.free_flag_used

    def says_one(log):
        got = dict(real(log))
        got["value"] = 1
        return got
    monkeypatch.setattr(paired, "free_flag_used", says_one)
    with pytest.raises(NOT_READ):
        refmac.run(str(SYNTH), str(p), str(tmp_path / "out"), ncyc=0,
                   require_ligands_preserved=False)


def test_the_intensity_conversion_carries_the_deposited_test_set(tmp_path):
    if ccp4.find_program("ctruncate") is None:
        pytest.skip("NOT RUN, not a pass: CCP4 ctruncate is not installed")
    from depverdict.refine import french_wilson as fw
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl)
    p = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=st,
               kind="I")
    rec = fw.convert(str(p), str(tmp_path / "fw"))
    got, v = as_refmac_reads(gemmi.read_mtz_file(rec["written"]))
    assert v == 0 and got == deposited(fl, st), (v, len(got))
    assert rec["test_set"]["rewritten"], rec["test_set"]


def test_the_free_set_carry_takes_the_deposited_test_set(tmp_path):
    from depverdict.data import reflections as R
    src, a, lab = _source()
    fl = scheme(len(a))
    st = marked(fl)
    flag_src = sf_cif(tmp_path / "in" / "five-sf.cif", flags=fl, status=st)
    f, s = a[:, lab.index("F")], a[:, lab.index("SIGF")]
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = src.spacegroup
    m.set_cell_for_all(src.cell)
    m.add_dataset("intensities")
    m.add_column("IMEAN", "J")
    m.add_column("SIGIMEAN", "Q")
    m.set_data(np.column_stack([a[:, 0], a[:, 1], a[:, 2], f * f,
                                2.0 * f * s]).astype(np.float32))
    dest = tmp_path / "in" / "i.mtz"
    m.write_to_file(str(dest))
    rec = R.carry_free_set(str(dest), str(flag_src), str(tmp_path / "out"))
    got, v = as_refmac_reads(gemmi.read_mtz_file(rec["output"]))
    assert v == 0 and got == deposited(fl, st), (v, len(got))
    assert rec["flag_source_test_set"]["rewritten"], rec[
        "flag_source_test_set"]


# ------------------------------------------- files REFMAC already reads correctly

def _unchanged(tmp_path, name, **kw):
    """The reader's conversion is byte-identical to the plain conversion,
    and its record says nothing was rewritten."""
    from depverdict.run import read_reflections
    p = sf_cif(tmp_path / "in" / f"{name}-sf.cif", **kw)
    plain, _f, _e = read_reflections(p)
    a_out = tmp_path / f"{name}_plain.mtz"
    plain.write_to_file(str(a_out))
    mtz, rec = handed(p, tmp_path, name)
    b_out = tmp_path / f"{name}_reader.mtz"
    mtz.write_to_file(str(b_out))
    assert _sha(a_out) == _sha(b_out), name
    return mtz, rec


def test_the_record_of_an_unchanged_file_says_so(tmp_path):
    _src, a, _lab = _source()
    fl = scheme(len(a))
    _mtz, rec = handed(sf_cif(tmp_path / "in" / "z-sf.cif", flags=fl,
                              status=marked(fl, 0)), tmp_path)
    assert rec["rewritten"] is False and rec["verified_per_index"], rec
    assert rec["refmac_reads_value"] == 0 and rec["flag_and_status_agree"]


def test_a_test_value_of_zero_is_left_as_converted(tmp_path):
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl, 0)
    mtz, _rec = _unchanged(tmp_path, "zero", flags=fl, status=st)
    assert as_refmac_reads(mtz)[0] == deposited(fl, st)


def test_refmac_s_own_switch_to_one_is_left_as_converted(tmp_path):
    """Test value 1 on few reflections and 0 on most: REFMAC switches to
    1 by itself, so the conversion is not rewritten."""
    _src, a, _lab = _source()
    fl = np.where(scheme(len(a)) == 3, 1, 0)
    st = np.where(fl == 1, "f", "o")
    mtz, _rec = _unchanged(tmp_path, "switch", flags=fl, status=st)
    got, v = as_refmac_reads(mtz)
    assert v == 1 and got == deposited(fl, st)


def test_weak_test_reflections_marked_less_than_stay_in_the_test_set(
        tmp_path):
    """A status holds one code per reflection, so a weak test reflection
    is marked `<` and only its flag places it in the test set."""
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl, 0).astype(object)
    weak = np.flatnonzero(scheme(len(a)) == 0)[:40]
    st[weak] = "<"
    mtz, _rec = _unchanged(tmp_path, "weak", flags=fl, status=st)
    got, _v = as_refmac_reads(mtz)
    assert got == index_set(a[:, :3], fl == 0), len(got)


def test_observed_status_rows_with_no_observation_do_not_count(tmp_path):
    """Rows marked `o` that carry the test value and no amplitude take no
    part in R-free, so they are not a disagreement."""
    _src, a, _lab = _source()
    fl = scheme(len(a))
    st = marked(fl, 0).astype(object)
    rows = np.flatnonzero(fl == 0)[:25]
    st[rows] = "o"
    missing = np.zeros(len(a), dtype=bool)
    missing[rows] = True
    mtz, _rec = _unchanged(tmp_path, "noobs", flags=fl, status=st,
                           missing=missing)
    assert as_refmac_reads(mtz)[0] == index_set(a[:, :3], fl == 0)


# ---------------------------------------------- flag and status that disagree

def test_a_flag_that_disagrees_with_the_status_follows_a_chosen_status(
        tmp_path):
    """Which of two test sets is held out is the user's choice. Without
    one the file is refused (`FreeSetsDisagree`); with 'status' the
    reflections marked 'f' are the test set, as REFMAC reads the file it
    is handed. tests/test_free_set_choice.py covers 'flag'."""
    _src, a, _lab = _source()
    fl = np.where(scheme(len(a)) == 0, 1, 0)        # flag 1 on 5 per cent
    st = np.where(scheme(len(a)) == 7, "f", "o")    # status marks others
    p = sf_cif(tmp_path / "in" / "dis-sf.cif", flags=fl, status=st)
    with pytest.raises(getattr(refmac, "FreeSetsDisagree", NOT_IDENTIFIED)):
        handed(p, tmp_path, name="no_choice")
    with refmac.free_set_choice("status"):
        mtz, rec = handed(p, tmp_path)
    got, v = as_refmac_reads(mtz)
    assert v == 0 and got == deposited(fl, st)
    assert rec["flag_and_status_agree"] is False and rec["rewritten"], rec
    assert rec["disagreement"]["followed"].startswith("the status column")
    assert rec["disagreement"]["chosen"] == "status"


# ------------------------------------------------ a test set the file does not state

def test_a_many_valued_flag_without_a_status_is_refused(tmp_path):
    _src, a, _lab = _source()
    p = sf_cif(tmp_path / "in" / "nostatus-sf.cif", flags=scheme(len(a)))
    with pytest.raises(NOT_IDENTIFIED, match="takes 20 values"):
        handed(p, tmp_path)


def test_a_two_valued_flag_without_a_status_takes_its_minority(tmp_path):
    _src, a, _lab = _source()
    fl = np.where(scheme(len(a)) == 4, 0, 1)
    p = sf_cif(tmp_path / "in" / "two-sf.cif", flags=fl)
    mtz, rec = handed(p, tmp_path)
    got, v = as_refmac_reads(mtz)
    assert v == 0 and got == index_set(a[:, :3], fl == 0)
    assert rec["rewritten"] is False and "less frequent" in rec["source"]


def test_two_values_on_equal_numbers_are_refused(tmp_path):
    _src, a, _lab = _source()
    fl = np.arange(len(a)) % 2
    if (fl == 0).sum() != (fl == 1).sum():
        pytest.skip("NOT RUN, not a pass: the fixture has an odd count")
    p = sf_cif(tmp_path / "in" / "even-sf.cif", flags=fl)
    with pytest.raises(NOT_IDENTIFIED, match="equal numbers"):
        handed(p, tmp_path)


def test_a_test_set_on_most_reflections_is_refused(tmp_path):
    _src, a, _lab = _source()
    fl = np.where(scheme(len(a)) < 15, 7, 2)
    st = np.where(fl == 7, "f", "o")
    p = sf_cif(tmp_path / "in" / "most-sf.cif", flags=fl, status=st)
    with pytest.raises(NOT_IDENTIFIED, match="more than half"):
        handed(p, tmp_path)


def test_a_repeated_index_is_refused(tmp_path):
    _src, a, _lab = _source()
    fl = scheme(len(a))
    p = sf_cif(tmp_path / "in" / "rep-sf.cif", flags=fl, status=marked(fl),
               repeat_first=True)
    with pytest.raises(NOT_IDENTIFIED, match="repeats"):
        handed(p, tmp_path)


def test_an_mtz_is_returned_as_read(tmp_path):
    _src, _a, _lab = _source()
    mtz, fmt, _e, rec = refmac.reflections_for_refinement(str(F_MTZ))
    assert fmt == "mtz" and rec is None
