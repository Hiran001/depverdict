#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the reflection-file reader.

The reader accepts two formats. MTZ is what most refinement programs
write. Structure-factor mmCIF is what the archive distributes and what
OneDep returns, so a depositor is likely to hold one of either.

Two separate properties are controlled here, because a reader can satisfy
one and not the other:

  1. that both formats are read, and that a file which is neither is
     reported as supplied-and-unreadable rather than as absent. The two
     states call for different actions and only one of them is answered by
     supplying data.
  2. that the converted object is usable. `convert_block_to_mtz` returns an
     object whose resolution range is not populated, so `resolution_high()`
     is nan until `update_reso` is called. nan compares false against every
     bound, which makes a resolution comparison against it vacuous, so the
     reader asserts the postcondition and these controls assert it again.

Run: ./.venv/bin/python -I tests/test_reflections.py
"""
from __future__ import annotations

import math
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402
import numpy as np  # noqa: E402

from depverdict.run import read_reflections  # noqa: E402
from depverdict.checks.registry import (  # noqa: E402
    UNCHECKED, Context, _REQUIREMENTS, run_all)

CELL = (70.0, 70.0, 100.0, 90.0, 90.0, 90.0)
SG = "P 21 21 21"


def write_mtz(path):
    mtz = gemmi.Mtz(with_base=True)
    mtz.cell = gemmi.UnitCell(*CELL)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(SG)
    mtz.add_dataset("d")
    for lbl, typ in (("FreeR_flag", "I"), ("FP", "F"), ("SIGFP", "Q")):
        mtz.add_column(lbl, typ)
    rows = []
    for h in range(1, 11):
        for k in range(1, 11):
            rows.append([h, k, 1, (h + k) % 20 == 0, 100.0, 5.0])
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.update_reso()
    mtz.write_to_file(str(path))
    return len(rows)


SF_CIF = """data_test
_cell.length_a      70.0
_cell.length_b      70.0
_cell.length_c     100.0
_cell.angle_alpha   90.0
_cell.angle_beta    90.0
_cell.angle_gamma   90.0
_symmetry.space_group_name_H-M  'P 21 21 21'
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_refln.status
_refln.F_meas_au
_refln.F_meas_sigma_au
%s
"""


def write_sf_cif(path, n=120, free_every=10):
    rows = []
    i = 0
    for h in range(1, 13):
        for k in range(1, 11):
            i += 1
            rows.append(f"{h} {k} 1 {'f' if i % free_every == 0 else 'o'} "
                        f"100.0 5.0")
    path.write_text(SF_CIF % "\n".join(rows))
    return len(rows)


def test_mtz_is_read(tmp_path):
    p = tmp_path / "data.mtz"
    n = write_mtz(p)
    mtz, fmt, errs = read_reflections(p)
    assert mtz is not None, f"an MTZ was not read: {errs}"
    assert fmt == "mtz", f"an MTZ was labelled {fmt!r}"
    assert mtz.nreflections == n, f"{mtz.nreflections} reflections, wrote {n}"
    assert not errs, f"reading an MTZ reported errors: {errs}"
    return "an MTZ is read, and reported as mtz"


def test_sf_mmcif_is_read(tmp_path):
    p = tmp_path / "data-sf.cif"
    n = write_sf_cif(p)
    mtz, fmt, errs = read_reflections(p)
    assert mtz is not None, f"a structure-factor mmCIF was not read: {errs}"
    assert fmt == "sf-mmcif", f"an SF-mmCIF was labelled {fmt!r}"
    assert mtz.nreflections == n, f"{mtz.nreflections} reflections, wrote {n}"
    # The MTZ attempt comes first and fails, as expected, and is recorded.
    assert any("as MTZ" in e for e in errs), \
        "the MTZ attempt was not recorded, so the order cannot be verified"
    return "the archive's structure-factor mmCIF is read"


def test_converted_resolution_is_usable(tmp_path):
    """The postcondition. Without `update_reso` the resolution is nan,
    which compares false against every bound, so a resolution check
    against it cannot fire."""
    p = tmp_path / "data-sf.cif"
    write_sf_cif(p)
    mtz, fmt, errs = read_reflections(p)
    assert mtz is not None, \
        f"the reader refused its own conversion, so the postcondition " \
        f"fired rather than the value being wrong: {errs}"
    r = mtz.resolution_high()
    assert r is not None and not math.isnan(r) and r > 0, \
        f"the converted reflection object has resolution {r}, which " \
        f"compares false against every bound"
    assert mtz.cell.is_crystal(), "the converted object carries no cell"
    assert mtz.spacegroup is not None, "the converted object has no spacegroup"
    return f"the converted object is usable: {r:.2f} A, cell and spacegroup set"


def test_empty_reflection_loop_is_refused(tmp_path):
    """A file that converts but carries nothing is not reflection data.

    `convert_block_to_mtz` succeeds on a refln loop with no rows, returning
    an object with zero reflections. Accepting it would give every `data`
    check an empty comparison reported as a pass, the outcome the
    UNCHECKED severity exists to prevent."""
    p = tmp_path / "empty-sf.cif"
    p.write_text(SF_CIF % "")
    mtz, fmt, errs = read_reflections(p)
    assert mtz is None, \
        f"an empty reflection loop was accepted, carrying " \
        f"{getattr(mtz, 'nreflections', '?')} reflections"
    assert any("no reflections" in e for e in errs), \
        f"the refusal does not say the file was empty: {errs}"
    return "a file that converts but carries no reflections is refused"


def test_missing_cell_is_refused(tmp_path):
    """Without a cell there is no resolution, so there is nothing to
    compare the model's stated resolution against."""
    p = tmp_path / "nocell-sf.cif"
    body = "\n".join(f"{h} 1 1 o 100.0 5.0" for h in range(1, 20))
    text = SF_CIF % body
    for line in ("_cell.length_a      70.0\n", "_cell.length_b      70.0\n",
                 "_cell.length_c     100.0\n"):
        assert line in text, f"the fixture no longer contains {line!r}"
        text = text.replace(line, "")
    p.write_text(text)
    mtz, fmt, errs = read_reflections(p)
    assert mtz is None, "a reflection file with no unit cell was accepted"
    assert any("no unit cell" in e for e in errs), \
        f"the refusal does not name the missing cell: {errs}"
    return "a reflection file carrying no unit cell is refused"


def test_unreadable_is_not_absent(tmp_path):
    p = tmp_path / "not-reflections.txt"
    p.write_text("this is not a reflection file at all\n" * 50)
    mtz, fmt, errs = read_reflections(p)
    assert mtz is None, "a text file was accepted as reflection data"
    assert fmt == "", f"an unreadable file was labelled {fmt!r}"
    assert len(errs) == 2, \
        f"both routes must be reported, got {len(errs)}: {errs}"
    assert any("as MTZ" in e for e in errs)
    assert any("structure-factor mmCIF" in e for e in errs)
    return "a file that is neither format reports BOTH attempts"


def test_report_says_supplied_not_absent():
    """The message a depositor reads does not claim that no file was given."""
    supplied = Context(model_path="m.cif", cif=object(), mtz=None,
                       sf_path="/tmp/x.mtz",
                       sf_unreadable=[{"path": "/tmp/x.mtz",
                                       "errors": ["as MTZ: boom"]}])
    absent = Context(model_path="m.cif", cif=object(), mtz=None)

    def msg(ctx):
        out = [f for f in run_all(ctx)
               if f.severity == UNCHECKED and f.check.startswith("data.")]
        assert out, "no data check reported UNCHECKED without reflections"
        return out[0]

    s, a = msg(supplied), msg(absent)
    assert "WAS supplied" in s.summary, \
        f"a supplied-but-unreadable file reported: {s.summary!r}"
    assert "none was supplied" not in s.summary, \
        f"a supplied file was reported as absent: {s.summary!r}"
    assert "boom" in s.evidence, \
        "the reason the file could not be read is not in the evidence"
    assert "none was supplied" in a.summary, \
        f"a genuinely absent file reported: {a.summary!r}"
    return "supplied-but-unreadable and absent are reported differently"


def test_advice_matches_the_requirement():
    """A check that requires reflection data is not answered with advice to
    convert the model to mmCIF, which would not supply it."""
    fix_mtz = _REQUIREMENTS["mtz"][2]
    fix_cif = _REQUIREMENTS["cif"][2]
    assert "PDBx/mmCIF" not in fix_mtz or "--sf" in fix_mtz, \
        f"the reflection advice reads: {fix_mtz!r}"
    assert "--sf" in fix_mtz, f"the reflection advice names no action: {fix_mtz!r}"
    assert fix_mtz != fix_cif, "both requirements give identical advice"
    ctx = Context(model_path="m.cif", cif=object(), mtz=None)
    for f in run_all(ctx):
        if f.severity == UNCHECKED and f.check.startswith("data."):
            assert "Convert the model" not in f.fix, \
                f"a missing reflection file is answered with: {f.fix!r}"
    return "each requirement carries advice that addresses it"


def main() -> int:
    tmpdir = tempfile.TemporaryDirectory()
    tmp = pathlib.Path(tmpdir.name)
    cases = [
        lambda: test_mtz_is_read(tmp),
        lambda: test_sf_mmcif_is_read(tmp),
        lambda: test_converted_resolution_is_usable(tmp),
        lambda: test_empty_reflection_loop_is_refused(tmp),
        lambda: test_missing_cell_is_refused(tmp),
        lambda: test_unreadable_is_not_absent(tmp),
        test_report_says_supplied_not_absent,
        test_advice_matches_the_requirement,
    ]
    failed = 0
    for c in cases:
        try:
            print(f"  ok    {c()}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {e}")
        except Exception as e:
            # A control that raises has not passed. Catching AssertionError
            # alone would let one control abort the run, leaving the rest
            # unreported and a failure looking like a crash.
            failed += 1
            print(f"  ERROR {type(e).__name__}: {e}")
    print(f"\n  {len(cases) - failed} of {len(cases)} controls pass")
    tmpdir.cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
