#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for reading unmerged observations and a scaling log.

What these constrain:

* A computed CC-half recovers a planted signal profile. The planted
  correlation is set per reflection by the noise added to it, so the value
  each shell should return is known in closed form and is compared against
  it, and the resolution at which the planted series crosses the working
  floor is compared against the interval the reader locates the crossing to.
* The answer does not depend on how the file is written. The same
  observations reordered, written under different symmetry-equivalent
  indices, or written with the intensity and uncertainty columns swapped and
  the header's `!ITEM_` declarations swapped with them, give the same value.
  The negative control for that invariance is a file whose intensities are
  genuinely different, which must give a different value: an implementation
  returning a constant would otherwise pass every invariance case.
* The merge is by asymmetric-unit index. The equivalents fixture writes one
  reflection's observations under four different indices, so merging on the
  index as written would report four reflections of multiplicity one and no
  half-set at all. The control asserts the unique count is the planted one.
* The log reader selects its table by title and columns, not by the string
  `CC(1/2)`, which occurs in three unrelated tables of one AIMLESS log. It
  refuses a log carrying two candidate tables unless one is named, refuses a
  file of neither kind, and refuses a value that is not a correlation, which
  is what reading the wrong column or missing the percentage scale produces.
* Every reader refuses an input it cannot measure rather than returning
  zeroes, and `unmerged_evidence` with no input reports UNDECIDED.

Scope:

* The XDS `CORRECT.LP` arm and the unmerged mmCIF arm are exercised on
  fixtures built from the documented layouts, not on files those programs
  wrote. No file of either kind is held on this machine: 0 of the 174
  cached structure-factor files carry a `_diffrn_refln.` loop.
* The planted fixture fixes what the estimator should return on data with a
  known correlation. Agreement with a processing program's value is not
  assessed, because scaling and outlier rejection differ.
* The item-name control measures the mmCIF item names against released
  entries cached under `bench/cohort_files`, which is evidence that the
  archive uses them and not that the dictionary defines them. With no
  cohort present it is SILENT, because firing there would accuse a correct
  checkout.

Run: ./.venv/bin/python -I tests/test_unmerged.py
Exit 0 every case holds, 1 a case fails.
"""
from __future__ import annotations

import math
import pathlib
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gemmi                                                   # noqa: E402

from depverdict.data import unmerged as U                        # noqa: E402

# A cell and group with real symmetry, so that symmetry-equivalent
# observations can be written under different indices. P 1 2 1 has no
# centring, so no reflection is systematically absent and the equivalence
# classes are {hkl, -h k -l} and their Friedel mates.
CELL = (45.0, 40.0, 35.0, 90.0, 92.0, 90.0)
SGNUM = 3
#: The planted profile's shape. `D_CROSS` is the resolution at which the
#: planted correlation passes the floor the package works to, chosen inside
#: a shell rather than on an edge so the recovered interval has to contain
#: it rather than merely touch it.
D_LIMIT = 2.5
D_CROSS = 2.85
PROFILE_POWER = 3.0
SHELLS = 5
MULTIPLICITY = 4
#: Spread of the true intensities. The planted correlation is set by the
#: noise relative to this, so its value does not matter and it is fixed.
TRUE_SD = 1.0
TRUE_MEAN = 100.0


# ------------------------------------------------------------ the fixtures

def _planted_reflections():
    """Unique ASU indices to `D_LIMIT`, each with its planted correlation.

    The planted correlation falls smoothly with 1/d**3 and passes the floor
    at `D_CROSS`, which fixes the one free parameter.
    """
    cell = gemmi.UnitCell(*CELL)
    sg = gemmi.find_spacegroup_by_number(SGNUM)
    ops = sg.operations()
    asu = gemmi.ReciprocalAsu(sg)
    hmax = int(CELL[0] / D_LIMIT) + 1
    kmax = int(CELL[1] / D_LIMIT) + 1
    lmax = int(CELL[2] / D_LIMIT) + 1
    seen: dict[tuple[int, int, int], float] = {}
    for h in range(-hmax, hmax + 1):
        for k in range(0, kmax + 1):
            for el in range(-lmax, lmax + 1):
                if (h, k, el) == (0, 0, 0):
                    continue
                d = cell.calculate_d((h, k, el))
                if d < D_LIMIT or d > 25.0:
                    continue
                idx = asu.to_asu((h, k, el), ops)[0]
                seen.setdefault(tuple(int(x) for x in idx), d)
    q_cross = 1.0 / D_CROSS ** 3
    q0 = q_cross / (7.0 / 3.0) ** (1.0 / PROFILE_POWER)
    out = []
    for idx, d in sorted(seen.items()):
        q = 1.0 / d ** 3
        r = 1.0 / (1.0 + (q / q0) ** PROFILE_POWER)
        out.append((idx, d, r))
    return cell, sg, out


def _planted_observations(seed: int = 4242):
    """(hkl, I, sigma) rows, `MULTIPLICITY` per unique reflection.

    For a reflection split into two halves of `MULTIPLICITY // 2`
    observations each, the correlation between the half-means is
    `S**2 / (S**2 + N**2 / (MULTIPLICITY // 2))`, so the noise that plants a
    given correlation is fixed by inverting that.
    """
    cell, sg, refl = _planted_reflections()
    rng = np.random.default_rng(seed)
    half = MULTIPLICITY // 2
    rows = []
    for idx, d, r in refl:
        true_i = TRUE_MEAN + TRUE_SD * rng.standard_normal()
        noise_var = half * TRUE_SD ** 2 * (1.0 - r) / r
        noise_sd = math.sqrt(noise_var)
        for _ in range(MULTIPLICITY):
            rows.append((idx, true_i + noise_sd * rng.standard_normal(),
                         noise_sd))
    return cell, sg, refl, rows


def _expected_per_shell(refl, shells: int = SHELLS):
    """The correlation each equal-volume shell should return.

    With the noise variance differing between reflections in a shell, the
    shell's Pearson correlation is `1 / (1 + mean((1 - r_i) / r_i))` over the
    reflections of that shell, which is computed here from the planted values
    rather than assumed equal to their mean.
    """
    q = np.array([1.0 / d ** 3 for _, d, _ in refl])
    r = np.array([x[2] for x in refl])
    edges = np.linspace(q.min(), q.max(), shells + 1)
    out = []
    for i in range(shells):
        lo, hi = edges[i], edges[i + 1]
        sel = ((q >= lo) & (q < hi) if i < shells - 1
               else (q >= lo) & (q <= hi))
        if not sel.any():
            out.append((0, None))
            continue
        ratio = float(np.mean((1.0 - r[sel]) / r[sel]))
        out.append((int(sel.sum()), 1.0 / (1.0 + ratio)))
    return out


_XDS_HEADER = """\
!FORMAT=XDS_ASCII    MERGE=FALSE    FRIEDEL'S_LAW={friedel}
!OUTPUT_FILE=XDS_ASCII.HKL        DATE=10-Nov-2026
!Generated by CORRECT   (VERSION Apr 16, 2026  BUILT=20260610)
!NAME_TEMPLATE_OF_DATA_FRAMES=/data/synthetic/frame_?????.cbf
!DATA_RANGE=       1     900
!OSCILLATION_RANGE=  0.200000
!INCLUDE_RESOLUTION_RANGE=    50.000     {dmax}
!SPACE_GROUP_NUMBER=    {sgnum}
!UNIT_CELL_CONSTANTS=  {cell}
!X-RAY_WAVELENGTH=  0.979500
!DETECTOR=PILATUS
!DETECTOR_DISTANCE=   250.000
!NUMBER_OF_ITEMS_IN_EACH_DATA_RECORD=5
!ITEM_H=1
!ITEM_K=2
!ITEM_L=3
!ITEM_IOBS={i_col}
!ITEM_SIGMA(IOBS)={s_col}
!END_OF_HEADER
"""


def _write_xds(path, rows, *, friedel="TRUE", swap_columns=False,
               declare_items=True, merge="FALSE", extra=""):
    """An XDS_ASCII file holding `rows` as (hkl, I, sigma)."""
    head = _XDS_HEADER.format(
        friedel=friedel, dmax=f"{D_LIMIT:.3f}", sgnum=SGNUM,
        cell=" ".join(f"{c:.3f}" for c in CELL),
        i_col=5 if swap_columns else 4,
        s_col=4 if swap_columns else 5)
    head = head.replace("MERGE=FALSE", f"MERGE={merge}")
    if not declare_items:
        head = "\n".join(ln for ln in head.splitlines()
                         if not ln.startswith("!ITEM_")) + "\n"
    body = []
    for idx, i_obs, sig in rows:
        a, b = (sig, i_obs) if swap_columns else (i_obs, sig)
        body.append(f"{idx[0]:6d}{idx[1]:6d}{idx[2]:6d} "
                    f"{a:11.4E} {b:11.4E}")
    pathlib.Path(path).write_text(head + extra + "\n".join(body)
                                  + "\n!END_OF_DATA\n")
    return pathlib.Path(path)


def _write_unmerged_mmcif(path, rows):
    """The same observations as an unmerged mmCIF `_diffrn_refln.` loop."""
    lines = ["data_synthetic",
             f"_cell.length_a      {CELL[0]:.3f}",
             f"_cell.length_b      {CELL[1]:.3f}",
             f"_cell.length_c      {CELL[2]:.3f}",
             f"_cell.angle_alpha   {CELL[3]:.3f}",
             f"_cell.angle_beta    {CELL[4]:.3f}",
             f"_cell.angle_gamma   {CELL[5]:.3f}",
             f"_symmetry.Int_Tables_number   {SGNUM}",
             "loop_",
             "_diffrn_refln.index_h",
             "_diffrn_refln.index_k",
             "_diffrn_refln.index_l",
             "_diffrn_refln.intensity_net",
             "_diffrn_refln.intensity_sigma"]
    for idx, i_obs, sig in rows:
        lines.append(f"{idx[0]} {idx[1]} {idx[2]} "
                     f"{i_obs:.6f} {sig:.6f}")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")
    return pathlib.Path(path)


#: One planted row per table, so a parser that returns a shape rather than
#: the values fails. The value is not round, so it cannot be confused with a
#: default.
#: Each value is given to the precision its own format prints, three
#: decimals for AIMLESS and one for XDS. A plant finer than the format
#: cannot survive being written and would fail the fixture, not the parser.
PLANTED_AIMLESS = (2.37, 0.643, 1234)
PLANTED_XDS = (2.37, 64.3, 1234)


def _aimless_log(path, *, datasets=("TESTSET",), decoys=True):
    """An AIMLESS log with the planted row, and the decoy tables.

    The decoys matter: a real log carries "Anisotropy analysis of CC(1/2)",
    whose columns are `CC:d1 CC:d2 CC:d3`, and "Cumulative CC(1/2) ... vs.
    Batch", whose columns are resolution ranges. Both contain the string
    CC(1/2) and neither is a resolution series, and the anisotropy table is
    written first here so a reader taking the first match gets it.
    """
    out = [" ### CCP4 9.0.015: AIMLESS            version 0.8.3 : 21/03/26##",
           " User: test  Run date: 10/11/2026"]
    if decoys:
        out += ["$TABLE:  Anisotropy analysis of CC(1/2) and I/sd, DECOY:",
                "$GRAPHS: Anisotropic CC(1/2) v resolution:0|1:2,4:",
                " $$",
                "  N  1/d^2    Dmid    CC:d1   CC:d2   CC:d3   $$ $$",
                "  1  0.0062  12.67    0.996   0.996   0.996",
                "  2  0.1780   2.37    0.111   0.222   0.333",
                "$$"]
    for name in datasets:
        d, cc, n = PLANTED_AIMLESS
        out += [f"$TABLE:  Correlations CC(1/2) within dataset, {name}:",
                "$GRAPHS: CC(1/2) v resolution:0|1:2,4,7,9:",
                " $$",
                "  N  1/d^2    Dmid CCanom    Nanom   RCRanom   CC1/2   "
                "NCC1/2  CC1/2v   Rsplit   $$ $$",
                "  1  0.0062  12.67 -0.339      102     0.708   0.992"
                "      163   0.993    0.050",
                "  2  0.0934   3.27 -0.090      414     0.914   0.901"
                "      744   0.902    0.120",
                f"  3  0.1780   {d:5.2f} -0.073      527     0.930  "
                f"{cc:6.3f}     {n:4d}   0.655    0.338",
                "$$",
                "Overall:           -0.090    15668     0.914   0.985"
                "    28576   0.729    0.136"]
    if decoys:
        out += ["$TABLE:  Cumulative CC(1/2) in resolution ranges vs. Batch:",
                "$GRAPHS:Cumulative CC(1/2):N:1,4,5:",
                " $$",
                "    N  Run   Batch 3.66-2.59 2.59-2.11   $$ $$",
                "   15    1      16      0.18      0.16",
                "$$"]
    out += ["",
            "                                           Overall  InnerShell"
            "  OuterShell",
            "Mn(I) half-set correlation CC(1/2)         0.985     0.992"
            "     0.056",
            "",
            "Estimates of resolution limits: overall",
            "   from half-dataset correlation CC(1/2) >  0.30: limit = "
            " 1.82A ",
            "   from Mn(I/sd) >  2.00:                         limit = "
            " 1.98A ",
            "",
            "Estimates of resolution limits in reciprocal lattice "
            "directions:",
            "  Along k axis",
            "   from half-dataset correlation CC(1/2) >  0.30: limit = "
            " 2.07A ",
            ""]
    pathlib.Path(path).write_text("\n".join(out) + "\n")
    return pathlib.Path(path)


#: The CORRECT.LP column layout, written out so the planted values can be
#: placed under the header words they belong to. Built from the documented
#: layout, as the module docstring states.
_XDS_LP_H1 = ("  RESOLUTION     NUMBER OF REFLECTIONS    COMPLETENESS "
              "R-FACTOR  R-FACTOR COMPARED I/SIGMA   R-meas  CC(1/2)  "
              "Anomal  SigAno   Nano")
_XDS_LP_H2 = ("    LIMIT     OBSERVED  UNIQUE  POSSIBLE     OF DATA   "
              "observed  expected                                      Corr")


def _xds_lp_row(d, n_obs, n_uniq, cc_percent, *, star=True):
    """One table row, each field placed under its header word."""
    row = [" "] * (len(_XDS_LP_H1) + 8)

    def put(word, text, header=_XDS_LP_H1):
        start = header.index(word)
        end = start + len(word)
        at = max(0, end - len(text))
        row[at:at + len(text)] = list(text)

    put("RESOLUTION", f"{d:.2f}")
    put("OBSERVED", str(n_obs), _XDS_LP_H2)
    put("UNIQUE", str(n_uniq), _XDS_LP_H2)
    put("COMPLETENESS", "97.0%")
    put("I/SIGMA", "3.41")
    put("R-meas", "13.6%")
    put("CC(1/2)", f"{cc_percent:.1f}" + ("*" if star else ""))
    put("SigAno", "0.814")
    return "".join(row).rstrip()


def _xds_correct_lp(path, *, cc_percent=None, tables=1):
    d, cc, n = PLANTED_XDS
    cc_percent = cc if cc_percent is None else cc_percent
    out = [" ***** CORRECT ***** (VERSION Apr 16, 2026  BUILT=20260610)",
           ""]
    for t in range(tables):
        out += [f" SUBSET OF INTENSITY DATA WITH SIGNAL/NOISE >= -3.0 AS "
                f"FUNCTION OF RESOLUTION, PASS {t + 1}",
                _XDS_LP_H1, _XDS_LP_H2, "",
                _xds_lp_row(8.03, 3570, 771, 99.9),
                _xds_lp_row(3.27, 2140, 640, 90.1),
                _xds_lp_row(d, 1980, n, cc_percent),
                _xds_lp_row(0.0, 7690, 2051, 95.0).replace(
                    "0.00", "total", 1),
                ""]
    pathlib.Path(path).write_text("\n".join(out) + "\n")
    return pathlib.Path(path)


# ------------------------------------------------- the planted profile

_CACHE: dict = {}


def _fixture():
    """The planted observations, built once for every case that needs them."""
    if "rows" not in _CACHE:
        cell, sg, refl, rows = _planted_observations()
        _CACHE.update(cell=cell, sg=sg, refl=refl, rows=rows,
                      expected=_expected_per_shell(refl))
    return _CACHE


def _computed(path):
    u = U.read_unmerged(path)
    return U.computed_cc_half(u, shells=SHELLS)


def _equivalent_rows(rows, sg):
    """The same observations, spread over the symmetry-equivalent indices.

    Each observation is written under a different member of its reflection's
    equivalence class, which is what an unmerged file looks like and what
    makes the merge and the operation index worth testing. Written at one
    index, every member of a group folds by the same operation and a key
    built from that operation splits nothing.
    """
    sym = list(sg.operations().sym_ops)
    out, written = [], set()
    for n, (idx, i_obs, sig) in enumerate(rows):
        hkl = sym[n % len(sym)].apply_to_hkl(tuple(int(x) for x in idx))
        hkl = tuple(int(x) for x in hkl)
        if n % 2:
            hkl = tuple(-x for x in hkl)
        out.append((hkl, i_obs, sig))
        written.add(hkl)
    return out, written


def test_a_planted_profile_is_recovered_shell_by_shell():
    """The value each shell returns is the value the planted noise implies.

    The tolerance is the sampling error of a correlation over n points,
    `(1 - r**2) / sqrt(n)`, at three and a half of them. It is not fitted to
    the observed values: it is computed from n and from the planted r.
    """
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        c = _computed(_write_xds(pathlib.Path(tmp) / "XDS_ASCII.HKL",
                                 f["rows"]))
    assert c["unique_reflections"] == len(f["refl"]), (
        f"{c['unique_reflections']} unique reflection(s) against "
        f"{len(f['refl'])} planted")
    checked = 0
    for row, (n_expected, r_expected) in zip(c["shells"], f["expected"]):
        assert row["n_unique_with_two_observations"] == n_expected, (
            f"shell {row['shell']} holds "
            f"{row['n_unique_with_two_observations']} reflection(s) against "
            f"{n_expected} planted")
        tol = max(0.04, 3.5 * (1 - r_expected ** 2) / math.sqrt(n_expected))
        assert row["cc_half"] is not None, row["why_no_value"]
        assert abs(row["cc_half"] - r_expected) <= tol, (
            f"shell {row['shell']} returned {row['cc_half']:.4f} against a "
            f"planted {r_expected:.4f}, outside {tol:.4f}")
        checked += 1
    assert checked == SHELLS, f"{checked} shell(s) checked of {SHELLS}"


def test_the_planted_crossover_is_located_to_a_shell_containing_it():
    """The interval the reader reports contains the planted crossing.

    The interval is also asserted to be narrower than the whole resolution
    range. The next case covers series that cross elsewhere or not at all.
    """
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        c = _computed(_write_xds(pathlib.Path(tmp) / "XDS_ASCII.HKL",
                                 f["rows"]))
    bracket = U.crossing(c["shells"])
    assert bracket is not None, (
        f"no crossing located in {[r['cc_half'] for r in c['shells']]}")
    high, low = bracket
    assert low <= D_CROSS <= high, (
        f"the planted crossing at {D_CROSS} A lies outside the located "
        f"interval {high:.2f}-{low:.2f} A")
    # The interval is a bracket and not the whole table.
    assert high - low < (25.0 - D_LIMIT), "the interval is the whole range"


def test_a_series_wholly_above_or_below_the_floor_locates_no_crossing():
    """ON NOTHING for `crossing`: neither case is reported as a value at the
    end of the table."""
    above = [{"d_edge_high": 3.0, "cc_half": 0.9},
             {"d_edge_high": 2.0, "cc_half": 0.8}]
    below = [{"d_edge_high": 3.0, "cc_half": 0.2},
             {"d_edge_high": 2.0, "cc_half": 0.1}]
    assert U.crossing(above) is None
    assert U.crossing(below) is None
    assert U.crossing(above + below) == (2.0, 3.0)


def test_the_answer_does_not_depend_on_the_order_the_rows_are_written():
    """Two orderings of one set of observations give the same value."""
    f = _fixture()
    rng = np.random.default_rng(99)
    shuffled = [f["rows"][i] for i in rng.permutation(len(f["rows"]))]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        a = _computed(_write_xds(tmp / "a.HKL", f["rows"]))
        b = _computed(_write_xds(tmp / "b.HKL", shuffled))
    for ra, rb in zip(a["shells"], b["shells"]):
        assert ra["cc_half"] == rb["cc_half"], (
            f"shell {ra['shell']}: {ra['cc_half']} reordered to "
            f"{rb['cc_half']}")


def test_different_intensities_do_change_the_answer():
    """The negative control for the invariance above. A reader returning a
    constant would pass every ordering case, so one genuinely different file
    must give a different value."""
    f = _fixture()
    changed = list(f["rows"])
    for i in range(0, 400, MULTIPLICITY):
        idx, i_obs, sig = changed[i]
        changed[i] = (idx, i_obs + 50.0 * sig, sig)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        a = _computed(_write_xds(tmp / "a.HKL", f["rows"]))
        b = _computed(_write_xds(tmp / "b.HKL", changed))
    moved = [ra["shell"] for ra, rb in zip(a["shells"], b["shells"])
             if ra["cc_half"] != rb["cc_half"]]
    assert moved, "perturbing 100 reflections moved no shell's value"


def test_observations_written_under_equivalent_indices_merge_as_one():
    """Merging is by asymmetric-unit index, not by the index as written.

    Each reflection's four observations are written under four different
    symmetry-equivalent indices. Merging on the written index would report
    four reflections of multiplicity one and refuse for want of a half-set,
    so this case also demonstrates what the written index would give.
    """
    f = _fixture()
    spread, written = _equivalent_rows(f["rows"], f["sg"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        plain = _computed(_write_xds(tmp / "plain.HKL", f["rows"]))
        equiv = _computed(_write_xds(tmp / "equiv.HKL", spread))
    assert len(written) > plain["unique_reflections"], (
        f"the fixture writes {len(written)} distinct index/indices for "
        f"{plain['unique_reflections']} reflection(s), so it does not "
        f"exercise the merge")
    assert equiv["unique_reflections"] == plain["unique_reflections"]
    assert equiv["mean_multiplicity"] == plain["mean_multiplicity"]
    for ra, rb in zip(plain["shells"], equiv["shells"]):
        assert ra["cc_half"] == rb["cc_half"], (
            f"shell {ra['shell']}: {ra['cc_half']} against {rb['cc_half']} "
            f"when the same observations are written under equivalent "
            f"indices")


def test_the_column_positions_are_read_from_the_header():
    """The intensity and its uncertainty swapped, with the `!ITEM_`
    declarations swapped to match, give the same answer. Reading positions
    four and five regardless would return the uncertainties as intensities.
    """
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        a = _computed(_write_xds(tmp / "a.HKL", f["rows"]))
        b = _computed(_write_xds(tmp / "b.HKL", f["rows"],
                                 swap_columns=True))
    for ra, rb in zip(a["shells"], b["shells"]):
        assert ra["cc_half"] == rb["cc_half"], (
            f"shell {ra['shell']}: {ra['cc_half']} against {rb['cc_half']} "
            f"with the columns declared in the other order")


def test_a_file_declaring_no_column_positions_is_refused():
    """A missing `!ITEM_` declaration is an error, not a default."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_xds(pathlib.Path(tmp) / "x.HKL", f["rows"][:40],
                          declare_items=False)
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.read_unmerged(path)
    assert "ITEM_H" in str(exc.value)


def test_an_unmerged_mmcif_gives_the_same_answer_as_the_xds_file():
    """Two readers, one answer, on one set of observations."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        a = _computed(_write_xds(tmp / "a.HKL", f["rows"]))
        b = _computed(_write_unmerged_mmcif(tmp / "b.cif", f["rows"]))
    assert b["file_kind"] == "unmerged_mmcif"
    for ra, rb in zip(a["shells"], b["shells"]):
        assert ra["n_unique_with_two_observations"] == \
            rb["n_unique_with_two_observations"]
        # The mmCIF fixture writes six decimal places where the XDS fixture
        # writes four significant figures, so the two agree to the precision
        # the files carry rather than exactly.
        assert abs(ra["cc_half"] - rb["cc_half"]) < 1e-3, (
            f"shell {ra['shell']}: {ra['cc_half']} from XDS against "
            f"{rb['cc_half']} from mmCIF")


def test_an_mmcif_with_an_unrecognised_intensity_column_is_refused():
    """A column is never read by position."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_unmerged_mmcif(pathlib.Path(tmp) / "b.cif",
                                     f["rows"][:40])
        text = path.read_text().replace("_diffrn_refln.intensity_net",
                                        "_diffrn_refln.intensity_unknown")
        path.write_text(text)
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.read_unmerged(path)
    assert "intensity_net" in str(exc.value)


def test_a_merged_file_is_refused_rather_than_correlated():
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_xds(pathlib.Path(tmp) / "m.HKL", f["rows"][:40],
                          merge="TRUE")
        with pytest.raises(U.NothingMeasurable) as exc:
            U.read_unmerged(path)
    assert "MERGE=TRUE" in str(exc.value)
    assert "NOT A PASS" in str(exc.value)


def test_bijvoet_mates_are_kept_apart_when_friedels_law_was_not_applied():
    """The merge follows the header.

    With Friedel's law applied, `hkl` and `-h-k-l` are one reflection; with
    it not applied they are two, and averaging them would destroy the
    difference the experiment retained. The same file read under the two
    declarations must therefore report different unique counts.
    """
    f = _fixture()
    # Half of each reflection's observations are written as the mate. With
    # every observation under the asymmetric-unit index there would be no
    # mate in the file, and both readings would group identically.
    rows = []
    for n, (idx, i_obs, sig) in enumerate(f["rows"]):
        hkl = (tuple(-int(x) for x in idx) if n % 2
               else tuple(int(x) for x in idx))
        rows.append((hkl, i_obs, sig))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        merged = U.read_unmerged(_write_xds(tmp / "t.HKL", rows,
                                            friedel="TRUE"))
        apart = U.read_unmerged(_write_xds(tmp / "f.HKL", rows,
                                           friedel="FALSE"))
        a = U.computed_cc_half(merged, shells=SHELLS)
        b = U.computed_cc_half(apart, shells=SHELLS)
    assert a["friedel_merged"] is True
    assert b["friedel_merged"] is False
    assert b["unique_reflections"] == 2 * a["unique_reflections"], (
        f"{b['unique_reflections']} unique with Bijvoet mates apart against "
        f"{a['unique_reflections']} merged, so the header is not followed")
    assert a["mean_multiplicity"] == float(MULTIPLICITY)
    assert b["mean_multiplicity"] == float(MULTIPLICITY) / 2
    assert "separate" in b["merge_key"]


def test_a_sparse_shell_is_reported_with_its_count_and_no_value():
    """A correlation over a handful of reflections describes them.

    This is the branch that fires on a real file whose completeness falls at
    the edge, and it reports the count and the reason rather than a number.
    """
    f = _fixture()
    cell = gemmi.UnitCell(*CELL)
    inner = [r for r in f["rows"]
             if cell.calculate_d(tuple(int(x) for x in r[0])) > 3.2]
    outer = [r for r in f["rows"]
             if cell.calculate_d(tuple(int(x) for x in r[0])) < 2.55][:12]
    assert inner and outer, "the fixture does not split"
    with tempfile.TemporaryDirectory() as tmp:
        c = _computed(_write_xds(pathlib.Path(tmp) / "s.HKL", inner + outer))
    withheld = [r for r in c["shells"] if r["cc_half"] is None]
    assert withheld, (
        f"no shell withheld a value over counts "
        f"{[r['n_unique_with_two_observations'] for r in c['shells']]}")
    for r in withheld:
        assert r["why_no_value"], f"shell {r['shell']} gives no reason"
        assert str(U._SHELL_MIN_N) in r["why_no_value"]


def test_rows_with_a_non_positive_sigma_are_counted_not_dropped_silently():
    """XDS marks a misfit with a negative uncertainty. Dropping those is the
    format's convention; dropping them without a count is not."""
    f = _fixture()
    rows = list(f["rows"][:400])
    for i in range(0, 40, 2):
        idx, i_obs, sig = rows[i]
        rows[i] = (idx, i_obs, -sig)
    with tempfile.TemporaryDirectory() as tmp:
        u = U.read_unmerged(_write_xds(pathlib.Path(tmp) / "n.HKL", rows))
    assert u.read["skipped_sigma_not_positive"] == 20, u.read
    assert u.read["rows_parsed"] == len(rows) - 20
    assert u.read["observations_in_file"] == len(rows)


def test_a_capped_read_refuses_to_report_a_correlation():
    """A cap reads a prefix, which is not a resolution-unbiased sample."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        u = U.read_unmerged(_write_xds(pathlib.Path(tmp) / "c.HKL",
                                       f["rows"]), max_observations=500)
    assert u.read["truncated"] is True
    assert u.read["observations_in_file"] is None, (
        "a capped read reported a total")
    # The annotation half still answers, which is what the cap is for.
    ann = U.header_annotations(u)
    assert ann["items_present"] >= 8
    with pytest.raises(U.NothingMeasurable) as exc:
        U.computed_cc_half(u, shells=SHELLS)
    assert "NOT A PASS" in str(exc.value)


def test_a_file_with_no_reflection_record_is_not_a_pass():
    """ON NOTHING for the reader."""
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_xds(pathlib.Path(tmp) / "e.HKL", [])
        with pytest.raises(U.NothingMeasurable) as exc:
            U.read_unmerged(path)
    assert "NOT A PASS" in str(exc.value)


# ------------------------------------------------------- the annotations

def test_the_header_items_are_reported_present_or_absent_with_their_line():
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        u = U.read_unmerged(_write_xds(pathlib.Path(tmp) / "a.HKL",
                                       f["rows"][:40]))
    ann = U.header_annotations(u)
    assert len(ann["items"]) == len(U.HEADER_ITEMS)
    by_key = {i["key"]: i for i in ann["items"]}
    assert by_key["X-RAY_WAVELENGTH"]["value"] == "0.979500"
    assert by_key["X-RAY_WAVELENGTH"]["line"] == 10
    assert by_key["DETECTOR"]["value"] == "PILATUS"
    # FRIEDEL'S_LAW shares its line with FORMAT and MERGE. A pattern that
    # reads one pair per line reports it absent while it is on disk.
    assert by_key["FRIEDEL'S_LAW"]["value"] == "TRUE"
    assert by_key["FRIEDEL'S_LAW"]["line"] == 1
    # Keys the table does not name are counted rather than dropped.
    assert ann["header_keys_total"] > ann["items_in_table"]
    assert ann["header_keys_not_in_this_table_count"] == len(
        ann["header_keys_not_in_this_table"])


def test_the_collection_temperature_is_reported_absent_and_can_be_present():
    """Both branches. The absence is what a real XDS header gives, and it is
    asserted against the keys parsed from the header."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        u = U.read_unmerged(_write_xds(tmp / "a.HKL", f["rows"][:40]))
        ann = U.header_annotations(u)
        assert ann["collection_temperature"]["stated"] is False
        assert U.TEMPERATURE_ITEM in ann["collection_temperature"]["reading"]
        # NAME_TEMPLATE_OF_DATA_FRAMES contains the substring TEMP and must
        # not be read as a temperature.
        assert "NAME_TEMPLATE_OF_DATA_FRAMES" in u.header
        hot = _write_xds(tmp / "b.HKL", f["rows"][:40],
                         extra="!AMBIENT_TEMPERATURE=  100.0\n")
        ann2 = U.header_annotations(U.read_unmerged(hot))
    assert ann2["collection_temperature"]["stated"] is True
    assert ann2["collection_temperature"]["keys"] == ["AMBIENT_TEMPERATURE"]


def test_a_file_with_no_header_is_not_reported_as_a_searched_header():
    """ON NOTHING for the annotation half. An unmerged mmCIF carries no
    instrument header, which is not the same as a header carrying no
    temperature, and the two readings must differ."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        xds = U.header_annotations(
            U.read_unmerged(_write_xds(tmp / "a.HKL", f["rows"][:40])))
        cif = U.header_annotations(
            U.read_unmerged(_write_unmerged_mmcif(tmp / "b.cif",
                                                  f["rows"][:40])))
    assert cif["header_carries_no_keys"] is True
    assert xds["header_carries_no_keys"] is False
    assert cif["items_present"] == 0
    assert cif["header_keys_total"] == 0
    assert (cif["collection_temperature"]["reading"]
            != xds["collection_temperature"]["reading"]), (
        "a file with no header and a header with no temperature read the "
        "same, so an unsearched header reports as a searched one")
    assert "not searched" in cif["collection_temperature"]["reading"]


def test_the_processing_date_is_not_offered_as_the_collection_date():
    """The `DATE=` in an XDS header is when the program wrote the file."""
    entry = [i for i in U.HEADER_ITEMS if i.key == "DATE"]
    assert len(entry) == 1
    assert entry[0].mmcif_item is None
    assert "pdbx_collection_date" in entry[0].note


def test_the_mmcif_items_named_here_occur_in_released_entries():
    """The item names are measured against released entries.

    ON NOTHING: SILENT. A checkout with no cached cohort cannot answer this,
    and firing there would accuse correct work. Where the cohort is present
    every entry in it is read and the count is printed with its denominator.

    Not assessed: that the dictionary defines the item, or how often it is
    used. A tag is counted where it begins a line, which inside a multi-line
    value would be text rather than a tag.
    """
    cohort = ROOT / "bench" / "cohort_files"
    available = (sorted(p for p in cohort.glob("*.cif")
                        if not p.name.endswith("-sf.cif"))
                 if cohort.is_dir() else [])
    if not available:
        pytest.skip("no cached cohort under bench/cohort_files: the item "
                    "names are not measured in this checkout")
    wanted: set[str] = set()
    for item in U.HEADER_ITEMS:
        if item.mmcif_item:
            wanted.add(item.mmcif_item)
        wanted.update(item.also)
    wanted.add(U.TEMPERATURE_ITEM)
    # Uncapped. Two of these items occur in 5 of 200 released entries, so a
    # sample of the first 40 can find neither. The whole cohort costs about
    # a tenth of a second, the match being a byte scan for the tag at the
    # start of a line.
    patterns = {w: ("\n" + w).encode() for w in wanted}
    found = {w: 0 for w in wanted}
    for path in available:
        blob = path.read_bytes()
        for w, pat in patterns.items():
            if pat in blob:
                found[w] += 1
    print(f"    item names measured over all {len(available)} cached "
          f"released entries")
    for w in sorted(wanted):
        print(f"      {w:48s} {found[w]:4d} of {len(available)}")
    absent = sorted(w for w, n in found.items() if n == 0)
    assert not absent, (
        f"{len(absent)} item name(s) named here occur in none of "
        f"{len(available)} released entries: {absent}")


# ------------------------------------------------------------ the log

def test_the_aimless_table_is_selected_by_title_and_columns():
    """The planted row comes back, and the decoy tables do not."""
    with tempfile.TemporaryDirectory() as tmp:
        rec = U.parse_scaling_log(_aimless_log(pathlib.Path(tmp) / "a.log"))
    assert rec["program"] == "aimless"
    assert rec["program_version"] == "0.8.3"
    assert "Correlations CC(1/2)" in rec["table_used"]["title"]
    assert rec["tables_in_log"] == 3, rec["tables_in_log"]
    d, cc, n = PLANTED_AIMLESS
    row = [r for r in rec["shells"] if abs(r["d_mid"] - d) < 0.01]
    assert len(row) == 1, rec["shells"]
    assert row[0]["cc_half"] == cc
    assert row[0]["n_unique"] == n
    # The variance-based column uses no split and is carried through.
    assert row[0]["cc_half_from_variance"] == 0.655
    # The decoy values must not appear anywhere in the parsed series.
    assert 0.111 not in [r["cc_half"] for r in rec["shells"]]
    assert 0.18 not in [r["cc_half"] for r in rec["shells"]]


def test_the_aimless_summary_and_limit_estimates_carry_their_scope():
    """Three `limit =` lines in one log, each carried with its scope: two
    overall and one directional, whatever order they are written in."""
    with tempfile.TemporaryDirectory() as tmp:
        rec = U.parse_scaling_log(_aimless_log(pathlib.Path(tmp) / "a.log"))
    assert rec["overall"]["outer_shell"] == 0.056
    assert rec["overall"]["overall"] == 0.985
    lims = rec["program_limit_estimates"]
    overall = [x for x in lims if x["scope"] == "overall"]
    directional = [x for x in lims if x["scope"] != "overall"]
    assert len(overall) == 2 and len(directional) == 1, lims
    cc_overall = [x for x in overall if "CC(1/2)" in x["criterion"]]
    assert len(cc_overall) == 1 and cc_overall[0]["limit_a"] == 1.82
    assert directional[0]["limit_a"] == 2.07


def test_two_candidate_tables_are_refused_unless_one_is_named():
    """Which dataset a value came from must not depend on write order."""
    with tempfile.TemporaryDirectory() as tmp:
        path = _aimless_log(pathlib.Path(tmp) / "two.log",
                            datasets=("SETONE", "SETTWO"))
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.parse_scaling_log(path)
        assert "SETONE" in str(exc.value) and "SETTWO" in str(exc.value)
        rec = U.parse_scaling_log(path, dataset="SETTWO")
    assert "SETTWO" in rec["table_used"]["title"]
    assert rec["shells"][0]["cc_half"] == 0.992


def test_the_xds_table_is_read_by_column_span_and_the_percentage_divided():
    with tempfile.TemporaryDirectory() as tmp:
        rec = U.parse_scaling_log(
            _xds_correct_lp(pathlib.Path(tmp) / "CORRECT.LP"))
    assert rec["program"] == "xds_correct"
    d, cc, n = PLANTED_XDS
    row = [r for r in rec["shells"] if abs(r["d_high"] - d) < 0.01]
    assert len(row) == 1, rec["shells"]
    assert abs(row[0]["cc_half"] - cc / 100.0) < 1e-9, (
        f"{row[0]['cc_half']} from a printed {cc}, which is a percentage")
    assert row[0]["n_unique"] == n
    # The total row is kept apart from the shells.
    assert len(rec["shells"]) == 3
    assert rec["overall"]["overall"] == 0.95
    # The low edge of a shell is derived from the row above and labelled.
    assert rec["shells"][0]["d_low_derived"] is None
    assert rec["shells"][1]["d_low_derived"] == 8.03


def test_a_value_that_is_not_a_correlation_is_refused():
    """The negative control for the scale. A column read from the wrong
    place, or a percentage not divided out, lands outside -1 to 1."""
    with tempfile.TemporaryDirectory() as tmp:
        path = _xds_correct_lp(pathlib.Path(tmp) / "CORRECT.LP",
                               cc_percent=9980.0)
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.parse_scaling_log(path)
    assert "outside -1 to 1" in str(exc.value)


def test_two_xds_tables_are_refused_unless_one_is_named():
    with tempfile.TemporaryDirectory() as tmp:
        path = _xds_correct_lp(pathlib.Path(tmp) / "CORRECT.LP", tables=2)
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.parse_scaling_log(path)
        assert "2 CC-half tables" in str(exc.value)
        rec = U.parse_scaling_log(path, dataset="PASS 2")
    assert "PASS 2" in rec["table_used"]["title"]


def test_a_log_of_neither_kind_is_refused_rather_than_parsed_into_zeroes():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        other = tmp / "refmac.log"
        other.write_text("Refmac_5.8 ...\n R factor 0.2345 0.2512\n"
                         " Rfree 0.2812\n")
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.parse_scaling_log(other)
        assert "neither an AIMLESS log" in str(exc.value)
        empty = tmp / "empty.log"
        empty.write_text("")
        with pytest.raises(U.FormatNotRecognised):
            U.parse_scaling_log(empty)


def test_an_aimless_log_with_no_candidate_table_is_refused():
    """A log of the right kind carrying no such table is still a refusal, not
    an empty series."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "a.log"
        path.write_text(
            " ### CCP4 9.0.015: AIMLESS            version 0.8.3 :"
            " 21/03/26##\n"
            "$TABLE:  Completeness & multiplicity v. resolution, X:\n"
            " $$\n  N  1/d^2 Dmid  %poss   $$ $$\n  1 0.006 12.67 99.0\n"
            "$$\n")
        with pytest.raises(U.FormatNotRecognised) as exc:
            U.parse_scaling_log(path)
    assert "Correlations CC(1/2)" in str(exc.value)


# ------------------------------------------------- preference and comparison

def test_a_log_outranks_a_computation_and_the_two_are_compared():
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        rec = U.unmerged_evidence(
            _write_xds(tmp / "x.HKL", f["rows"]),
            scaling_log=_aimless_log(tmp / "a.log"), shells=SHELLS)
    assert rec["cc_half"]["source"] == "scaling_log"
    assert rec["state"] == "MEASURED"
    # The computed table is still in the record, with its own counts.
    assert "computed_from_unmerged" in rec["sources"]
    assert rec["sources"]["computed_from_unmerged"]["source_is_ours"] is True
    assert rec["cc_half"]["source_is_ours"] is False
    assert len(rec["comparisons"]) == 1
    assert rec["comparisons"][0]["against"] == "scaling_log"
    assert rec["comparisons"][0]["state"] in {
        "AGREE ON THE CROSSING", "DIFFER ON THE CROSSING",
        "CROSSING NOT LOCATED BY BOTH", U._UNDECIDED}
    # The annotations come from the observations whichever source wins.
    assert rec["annotations"]["items_present"] >= 8
    text = U.render(rec)
    assert "ALSO READ: computed_from_unmerged" in text
    assert "WHAT THIS DOES NOT ESTABLISH" in text


def test_a_stated_table_outranks_both():
    f = _fixture()
    stated = [{"d_high": 3.0, "cc_half": 0.9},
              {"d_high": 2.6, "cc_half": 0.5}]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        rec = U.unmerged_evidence(
            _write_xds(tmp / "x.HKL", f["rows"]),
            scaling_log=_aimless_log(tmp / "a.log"),
            stated_shells=stated, shells=SHELLS)
    assert rec["cc_half"]["source"] == "model_table"
    ranks = {r["source"]: r["state"] for r in rec["preference"]}
    assert ranks["model_table"] == "used"
    assert ranks["scaling_log"] == "available"
    assert ranks["computed_from_unmerged"] == "available"


def test_no_source_at_all_is_undecided_and_not_a_pass():
    """ON NOTHING for the entry point."""
    rec = U.unmerged_evidence()
    assert rec["state"] == U._UNDECIDED
    assert rec["cc_half"]["source"] is None
    assert rec["cc_half"]["shells"] == []
    assert "none was supplied" in rec["cc_half"]["why"]
    assert all(r["state"] == "not supplied" for r in rec["preference"])
    assert "CC-half source: NONE" in U.render(rec)


def test_a_refused_input_is_named_in_the_record_and_does_not_raise():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        bad = tmp / "notalog.txt"
        bad.write_text("nothing of the kind\n")
        rec = U.unmerged_evidence(scaling_log=bad)
    assert rec["state"] == U._UNDECIDED
    assert len(rec["refusals"]) == 1
    assert rec["refusals"][0]["role"] == "scaling_log"
    ranks = {r["source"]: r["state"] for r in rec["preference"]}
    assert ranks["scaling_log"] == "refused"


def test_a_comparison_with_no_overlapping_shell_is_undecided():
    """ON NOTHING for the comparison: no claim in either direction."""
    computed = {"floor": 0.3,
                "shells": [{"shell": 1, "d_edge_low": 9.0,
                            "d_edge_high": 5.0, "cc_half": 0.9,
                            "cc_half_spread": 0.01}]}
    other = {"source": "scaling_log",
             "shells": [{"d_mid": 2.0, "cc_half": 0.4}]}
    out = U.compare_cc_half(computed, other, label="scaling_log")
    assert out["matched"] == 0
    assert out["state"] == U._UNDECIDED
    assert out["unmatched_count"] == 1
    assert "Nothing is established" in out["text"]


def test_the_readings_branch_on_what_was_measured():
    """A monotonic series and one with an inversion print different things,
    and the inversion carries what does and does not explain it."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        c = _computed(_write_xds(pathlib.Path(tmp) / "x.HKL", f["rows"]))
    topics = {r["topic"]: r for r in U.readings(c)}
    assert set(topics) >= {"coverage", "noise", "monotonicity", "floor"}
    assert topics["monotonicity"]["state"] in {"MONOTONIC", "NOT MONOTONIC"}
    assert topics["floor"]["state"] == "CROSSES"
    assert "lower bound" in topics["noise"]["text"].lower()
    # The other monotonicity branch, on a planted inversion, must report the
    # diagnostics rather than the verdict alone.
    bumped = {"shells_requested": 3, "floor": 0.3, "seeds": [1, 2],
              "shells": [
                  {"shell": 1, "d_edge_low": 9.0, "d_edge_high": 5.0,
                   "cc_half": 0.60, "cc_half_spread": 0.01,
                   "spearman": 0.6, "cc_half_trimmed": 0.60,
                   "leverage_ratio": 10.0},
                  {"shell": 2, "d_edge_low": 5.0, "d_edge_high": 3.0,
                   "cc_half": 0.80, "cc_half_spread": 0.01,
                   "spearman": 0.5, "cc_half_trimmed": 0.55,
                   "leverage_ratio": 300.0},
                  {"shell": 3, "d_edge_low": 3.0, "d_edge_high": 2.0,
                   "cc_half": 0.10, "cc_half_spread": 0.01,
                   "spearman": 0.1, "cc_half_trimmed": 0.10,
                   "leverage_ratio": 12.0}]}
    r = {x["topic"]: x for x in U.readings(bumped)}["monotonicity"]
    assert r["state"] == "NOT MONOTONIC"
    assert len(r["inversions"]) == 1
    diag = " ".join(r["inversions"][0]["diagnostics"])
    assert "exceeds the seed spread" in diag
    assert "does NOT rise" in diag
    assert "removes it" in diag


def test_the_merge_does_not_depend_on_the_asymmetric_unit_convention():
    """What the answer takes from the symmetry tables is the equivalence
    classes, and not which member of a class is the representative.

    gemmi offers two reciprocal-space asymmetric units and they choose
    different representatives for a large share of indices. The partition
    into reflections is the same under both, because an equivalence class is
    a property of the space group and not of the name given to it, and that
    is asserted exactly here.

    The values are held to the seed spread and not to equality. The groups
    are visited in the order of their representatives, so a convention that
    renames a class moves it in that order and the single random stream
    deals it a different draw. That is another draw of the same partition,
    which is the quantity the reported spread across seeds measures. On
    this fixture the largest move is 0.0006 against a reported spread of
    0.0012 in the same shell, so equality would be a stronger claim than
    the method supports.

    What this constrains is the library, not this module. Grouping keys on
    the representative, and any function of the representative is constant
    within a group, so no arrangement of this module's code can make the
    partition depend on which member names a class. This case fails if a
    release of the symmetry library makes its two conventions induce
    different classes, or moves a value by more than another draw would.
    A key built from a convention-dependent quantity is caught by the
    equivalents case above, which measures the partition itself.
    """
    sg = gemmi.find_spacegroup_by_number(SGNUM)
    ops = sg.operations()
    standard = gemmi.ReciprocalAsu(sg, False)
    tnt = gemmi.ReciprocalAsu(sg, True)
    differ = total = 0
    for h in range(-4, 5):
        for k in range(-4, 5):
            for el in range(-4, 5):
                if (h, k, el) == (0, 0, 0):
                    continue
                total += 1
                if (tuple(standard.to_asu((h, k, el), ops)[0])
                        != tuple(tnt.to_asu((h, k, el), ops)[0])):
                    differ += 1
    assert differ > 0, (
        f"the two conventions agree on all {total} index/indices tested, so "
        f"this case does not exercise the choice")
    f = _fixture()
    # The fixture must carry symmetry variety or no key built from the
    # operation index can be exercised: with every observation at one index,
    # every member of a group folds by the same operation.
    spread, written = _equivalent_rows(f["rows"], f["sg"])
    assert len(written) > len(f["refl"]), "the fixture has no variety"
    real = U.gemmi.ReciprocalAsu
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_xds(pathlib.Path(tmp) / "x.HKL", spread)
        a = _computed(path)
        try:
            U.gemmi.ReciprocalAsu = lambda group: real(group, True)
            b = _computed(path)
        finally:
            U.gemmi.ReciprocalAsu = real
    assert b["unique_reflections"] == a["unique_reflections"], (
        f"{b['unique_reflections']} unique reflection(s) against "
        f"{a['unique_reflections']}: the two conventions induce different "
        f"partitions, so the merge depends on the naming and not on the "
        f"equivalence classes")
    assert b["unique_with_two_observations"] == \
        a["unique_with_two_observations"]
    assert b["mean_multiplicity"] == a["mean_multiplicity"]
    for ra, rb in zip(a["shells"], b["shells"]):
        assert (ra["n_unique_with_two_observations"]
                == rb["n_unique_with_two_observations"]), (
            f"shell {ra['shell']} holds different reflections under the two "
            f"conventions")
        tol = max(ra["cc_half_spread"] or 0.0, rb["cc_half_spread"] or 0.0)
        assert abs(ra["cc_half"] - rb["cc_half"]) <= tol, (
            f"shell {ra['shell']}: {ra['cc_half']} against {rb['cc_half']} "
            f"under the other asymmetric-unit convention, which differs on "
            f"{differ} of {total} index/indices. The move is larger than "
            f"the spread of {tol:.4f} across seeds, so it is not another "
            f"draw of the same partition")


def test_the_record_carries_the_library_versions():
    """A computed value reproduces from its seeds only under the generator
    that drew them, and the merge reads the symmetry tables."""
    f = _fixture()
    with tempfile.TemporaryDirectory() as tmp:
        c = _computed(_write_xds(pathlib.Path(tmp) / "x.HKL",
                                 f["rows"][:400]))
    assert c["numpy_version"] == np.__version__
    assert c["gemmi_version"] == gemmi.__version__


def test_the_shell_binning_matches_the_check_it_mirrors():
    """A source-reading control. The shell edges here are the edges
    `data.resolution_supported` uses, and the constants are imported from it,
    but the binning expression is written out in both places. This asserts
    that the expression and the constants are in the source of
    `depverdict/checks/data.py`, so a change there fails here.

    It reads text and not behaviour: it establishes that the mirrored module
    bins this way, not that the two produce the same edges.
    """
    src = (ROOT / "depverdict" / "checks" / "data.py").read_text()
    for fragment in ("inv3 = 1.0 / dd ** 3",
                     "np.linspace(inv3.min(), inv3.max(), _SIGNAL_SHELLS + 1)",
                     "_SHELL_MIN_N = 20",
                     "_CC_HALF_FLOOR = 0.3"):
        assert fragment in src, (
            f"depverdict/checks/data.py no longer contains {fragment!r}; the "
            f"binning or the constants this module mirrors have changed")


def main() -> int:
    """Run every case and print the result, for use outside pytest."""
    cases = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = []
    skipped = 0
    for name, fn in cases:
        try:
            fn()
        except (KeyboardInterrupt, SystemExit):
            raise
        # pytest.skip and pytest.fail raise from BaseException, so a runner
        # catching Exception reports a traceback where a case was skipped.
        except BaseException as exc:                  # noqa: BLE001
            if type(exc).__name__ == "Skipped":
                skipped += 1
                print(f"  skip  {name}   [{exc}]")
                continue
            failures.append((name, exc))
            print(f"  FAIL  {name}")
            print(f"        {type(exc).__name__}: {exc}")
            continue
        print(f"  ok    {name}")
    print(f"\n  {len(cases) - len(failures) - skipped} of {len(cases)} "
          f"case(s) passed, {skipped} silent on this checkout")
    if failures:
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that the XDS CORRECT.LP arm and "
          "the unmerged mmCIF arm read real files of those kinds. Neither "
          "exists on this machine, so both fixtures are built from the "
          "documented layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
