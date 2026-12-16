# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The free set survives the French-Wilson conversion whatever its label.

The conversion (`refine.french_wilson`) and the refinement
(`refine.refmac.detect_columns`) read the test-set flag with one function,
`refine.refmac.free_flag_column`. What each arm establishes:

  * **The same reflections, two labels.** The synthetic fixture's 27,192
    reflections, with their 1,336 test reflections, are converted with the
    flag column named `FreeR_flag` and then `Rfree`. Both outputs carry
    the flag as `FreeR_flag`, with every reflection's flag equal to the
    input's at the same index. Before the shared reader, the `Rfree` file
    was converted to an output with no free set.
  * **One reader.** For every label in a set of conventions, the
    conversion takes the column the refinement takes, including where a
    file carries two labeled flags.
  * **A flag the reader cannot decide is a refusal.** Two unlabeled
    integer columns that each look like a flag: the refinement refuses the
    file, and the conversion refuses it rather than write a file with no
    free set. `for_the_run` reports the refusal as the reason nothing was
    converted.
  * **The postcondition on the written file can fail.** A written file
    whose flags differ from the input's at one index, or whose flag the
    reader does not take, is refused.
  * **No flag at all still converts.** An input with no free-set flag is
    converted, and the record says no free set was carried.

The stand-in for ctruncate writes the program's input back with F = sqrt(I)
and needs no CCP4. The arm that runs ctruncate itself declares itself NOT
RUN where CCP4 is not installed, which is not a pass.
"""
from __future__ import annotations

import pathlib
import sys

import gemmi
import numpy as np
import pytest

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from depverdict import ccp4  # noqa: E402
from depverdict.refine import french_wilson as fw  # noqa: E402
from depverdict.refine import refmac  # noqa: E402

ROOT = _HERE.parent
F_MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"


def _source():
    if not F_MTZ.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.mtz is "
                    "absent; tests/make_synthetic.py writes it")
    src = gemmi.read_mtz_file(str(F_MTZ))
    a = np.array(src, copy=True)
    lab = [c.label for c in src.columns]
    return src, a, lab


def intensities(dest, flag_labels=("FreeR_flag",), *, flags=None):
    """The fixture's amplitudes as intensities (I = F^2, SIGI = 2 F SIGF),
    with the fixture's free flag written under each label in
    `flag_labels`, or the arrays in `flags` where given."""
    src, a, lab = _source()
    f, s = a[:, lab.index("F")], a[:, lab.index("SIGF")]
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = src.spacegroup
    m.set_cell_for_all(src.cell)
    m.add_dataset("intensities")
    cols = [a[:, 0], a[:, 1], a[:, 2]]
    for i, name in enumerate(flag_labels):
        m.add_column(name, "I")
        cols.append(a[:, lab.index("FreeR_flag")] if flags is None
                    else flags[i])
    m.add_column("IMEAN", "J")
    m.add_column("SIGIMEAN", "Q")
    cols += [f * f, 2.0 * f * s]
    m.set_data(np.column_stack(cols).astype(np.float32))
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    m.write_to_file(str(dest))
    return dest


def _stand_in(monkeypatch):
    """`ccp4.run` replaced by a stand-in that writes the program's input
    back as its output, with F = sqrt(I) and SIGF = 1."""
    def run(argv, timeout=None, cwd=None, **k):
        hin = argv[argv.index("-hklin") + 1]
        hout = argv[argv.index("-hklout") + 1]
        m = gemmi.read_mtz_file(hin)
        a = np.array(m, copy=True)
        lab = [c.label for c in m.columns]
        i = a[:, lab.index("IMEAN")]
        m.add_column("F", "F")
        m.add_column("SIGF", "Q")
        m.set_data(np.column_stack([a, np.sqrt(np.clip(i, 0, None)),
                                    np.ones(len(a))]).astype(np.float32))
        m.write_to_file(hout)

        class P:
            returncode, stdout, stderr = 0, "ctruncate version 0.0", ""
        return P(), "direct"
    monkeypatch.setattr(fw.ccp4, "run", run)
    monkeypatch.setattr(fw.ccp4, "find_program", lambda name: "/bin/true")


def _table(m, lab):
    h = np.asarray(m.make_miller_array(), dtype=int)
    return {tuple(x): v for x, v in zip(h, m.column_with_label(lab).array)}


def _carried(rec, src_flags):
    """(test reflections written, flags differing from the input's)."""
    out = gemmi.read_mtz_file(rec["written"])
    labels = [c.label for c in out.columns]
    assert "FreeR_flag" in labels, (
        f"the converted file carries no free-set flag: {labels}")
    fl = _table(out, "FreeR_flag")
    differ = sum(1 for k, v in fl.items() if v != src_flags[k])
    return int(sum(1 for v in fl.values() if v == 0)), differ


# ------------------------------------------- the same reflections, two labels

@pytest.mark.parametrize("label", ["FreeR_flag", "Rfree"])
def test_the_free_set_is_carried_under_either_label(tmp_path, monkeypatch,
                                                    label):
    src, a, lab = _source()
    n_test = int((a[:, lab.index("FreeR_flag")] == 0).sum())
    assert n_test == 1336 and len(a) == 27192, (n_test, len(a))
    _stand_in(monkeypatch)
    i_mtz = intensities(tmp_path / "in" / "i.mtz", (label,))
    # The refinement's reader takes this column from the input.
    assert refmac.detect_columns(str(i_mtz))["FREE"] == label
    rec = fw.convert(str(i_mtz), str(tmp_path / "fw"))
    assert rec["free_flag"]["label"] == label, rec["free_flag"]
    assert rec["free_flag"]["identical_per_index"] is True
    written, differ = _carried(rec, _table(src, "FreeR_flag"))
    assert written == 1336 and differ == 0, (written, differ)
    # And from the output, the refinement's reader takes the flag.
    assert refmac.detect_columns(rec["written"])["FREE"] == "FreeR_flag"


def test_ctruncate_carries_the_free_set_under_either_label(tmp_path):
    if ccp4.find_program("ctruncate") is None:
        pytest.skip("NOT RUN, not a pass: CCP4 ctruncate is not installed")
    src = _source()[0]
    for label in ("FreeR_flag", "Rfree"):
        i_mtz = intensities(tmp_path / label / "in" / "i.mtz", (label,))
        rec = fw.convert(str(i_mtz), str(tmp_path / label / "fw"))
        written, differ = _carried(rec, _table(src, "FreeR_flag"))
        assert written == 1336 and differ == 0, (label, written, differ)


# ------------------------------------------------------------- one reader

@pytest.mark.parametrize("labels", [
    ("FreeR_flag",), ("FREE",), ("Rfree",), ("rfree",), ("R-free-flags",),
    ("TEST",), ("FreeRflag",), ("FREER",),
    # Two labeled flags: the refinement's preference order decides.
    ("FreeR_flag", "FREE"), ("FREE", "FreeR_flag"),
])
def test_the_conversion_takes_the_column_the_refinement_takes(tmp_path,
                                                              labels):
    i_mtz = intensities(tmp_path / "i.mtz", labels)
    taken = refmac.detect_columns(str(i_mtz))["FREE"]
    cols = fw.columns(gemmi.read_mtz_file(str(i_mtz)))
    assert cols["free"] == taken, (labels, cols["free"], taken)


# --------------------------------------- a flag the reader cannot decide

def _two_unlabeled_flags(dest):
    src, a, lab = _source()
    fl = a[:, lab.index("FreeR_flag")]
    other = np.where(np.arange(len(a)) % 20 == 0, 0, 1).astype(float)
    return intensities(dest, ("SETA", "SETB"), flags=[fl, other])


def test_an_undecidable_flag_is_refused_by_both_readers(tmp_path,
                                                        monkeypatch):
    _stand_in(monkeypatch)
    i_mtz = _two_unlabeled_flags(tmp_path / "in" / "i.mtz")
    with pytest.raises(refmac.RefmacFailed) as e1:
        refmac.detect_columns(str(i_mtz))
    assert "FREE is ambiguous" in str(e1.value)
    with pytest.raises(fw.ConversionFailed) as e2:
        fw.convert(str(i_mtz), str(tmp_path / "fw"))
    assert "could each be its free-set flag" in str(e2.value), e2.value
    assert not (tmp_path / "fw" / "reflections_french_wilson.mtz").exists()
    # What a run records: nothing converted, and why.
    got = fw.for_the_run(str(i_mtz), str(tmp_path / "fw2"))
    assert got["needed"] is True and "could_not_run" in got, got
    assert "could each be its free-set flag" in got["could_not_run"]


# ------------------------------------ the postcondition on the written file

def _converted(tmp_path, monkeypatch):
    _stand_in(monkeypatch)
    i_mtz = intensities(tmp_path / "in" / "i.mtz", ("Rfree",))
    rec = fw.convert(str(i_mtz), str(tmp_path / "fw"))
    src = gemmi.read_mtz_file(str(i_mtz))
    hkl_in = np.asarray(src.make_miller_array(), dtype=int)
    flags_in = np.array(src.column_with_label("Rfree").array, copy=True)
    return rec, hkl_in, flags_in


def test_the_written_file_check_passes_on_the_file_written(tmp_path,
                                                           monkeypatch):
    rec, hkl_in, flags_in = _converted(tmp_path, monkeypatch)
    assert "written_file_checked" in rec["free_flag"], rec["free_flag"]
    back = gemmi.read_mtz_file(rec["written"])
    fw._check_written_free_set(back, hkl_in, flags_in,
                               dict(rec["free_flag"]))


def test_a_written_file_with_one_flag_moved_is_refused(tmp_path,
                                                       monkeypatch):
    rec, hkl_in, flags_in = _converted(tmp_path, monkeypatch)
    back = gemmi.read_mtz_file(rec["written"])
    a = np.array(back, copy=True)
    k = [c.label for c in back.columns].index("FreeR_flag")
    a[0, k] = 1 - a[0, k]
    back.set_data(a)
    with pytest.raises(fw.ConversionFailed) as e:
        fw._check_written_free_set(back, hkl_in, flags_in,
                                   dict(rec["free_flag"]))
    assert "differs from the input's at the same index" in str(e.value)


def test_a_written_file_whose_flag_the_reader_does_not_take_is_refused(
        tmp_path, monkeypatch):
    rec, hkl_in, flags_in = _converted(tmp_path, monkeypatch)
    back = gemmi.read_mtz_file(rec["written"])
    back.column_with_label("FreeR_flag").label = "SETA"
    with pytest.raises(fw.ConversionFailed) as e:
        fw._check_written_free_set(back, hkl_in, flags_in,
                                   dict(rec["free_flag"]))
    assert "where FreeR_flag was written" in str(e.value)


# ------------------------------------------------- no flag still converts

def test_an_input_with_no_flag_is_converted_and_says_so(tmp_path,
                                                        monkeypatch):
    _stand_in(monkeypatch)
    i_mtz = intensities(tmp_path / "in" / "i.mtz", ())
    rec = fw.convert(str(i_mtz), str(tmp_path / "fw"))
    assert rec["converted"] is True
    assert rec["free_flag"]["label"] is None, rec["free_flag"]
    assert rec["written_columns"] == ["H", "K", "L", "F", "SIGF"]
