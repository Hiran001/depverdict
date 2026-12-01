# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Three loop behaviours.

No branch weighs a standard-geometry outlier against a library Z score,
so standard geometry is corrected and not weighed. A reflection file
stating both amplitudes and intensities, with no choice given, is refined
against the amplitudes and the record says the default chose them. A
blob's volume against an expected heavy-atom count is reported as a
capacity, not as a refutation. The comparison reaches every blob row the
caller reports, at every contour level, and the readable report prints it.

On nothing: a file stating only one observation kind is chosen by the
file, which is the third arm. Without an expected count no blob row is
annotated.
"""
from __future__ import annotations

import gemmi
import numpy

from depverdict.ligand import density as D
from depverdict.orchestrate import policy as P
from depverdict.refine import refmac


def test_no_branch_weighs_standard_geometry():
    names = set(P.BRANCHES)
    assert not [b for b in names if b.startswith(("R13_", "R17_"))], names


def _mtz(path, with_intensities):
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.SpaceGroup("P 1")
    m.set_cell_for_all(gemmi.UnitCell(30, 30, 30, 90, 90, 90))
    m.add_dataset("d")
    cols = [("F", "F"), ("SIGF", "Q")]
    if with_intensities:
        cols += [("I", "J"), ("SIGI", "Q")]
    cols += [("FreeR_flag", "I")]
    for name, kind in cols:
        m.add_column(name, kind)
    rows = []
    for h in range(1, 4):
        for k in range(1, 4):
            for l in range(1, 4):
                row = [h, k, l, 100.0, 2.0]
                if with_intensities:
                    row += [10000.0, 40.0]
                rows.append(row + [(h + k + l) % 20])
    m.set_data(numpy.array(rows, dtype=numpy.float32))
    m.update_reso()
    m.write_to_file(str(path))
    return str(path)


def test_both_kinds_and_no_choice_use_the_amplitudes(tmp_path):
    got = refmac.detect_columns(_mtz(tmp_path / "both.mtz", True))
    assert got["_observation"] == "amplitude", got
    assert "default" in got["_observation_chosen_by"], got


def test_an_explicit_choice_is_still_the_caller_s(tmp_path):
    got = refmac.detect_columns(_mtz(tmp_path / "both.mtz", True),
                                observation="intensity")
    assert got["_observation"] == "intensity"
    assert got["_observation_chosen_by"] == "the caller"


def test_one_kind_is_chosen_by_the_file(tmp_path):
    got = refmac.detect_columns(_mtz(tmp_path / "one.mtz", False))
    assert got["_observation"] == "amplitude"
    assert got["_observation_chosen_by"] == "the file, which states only one"


def test_capacity_is_reported_and_nothing_is_called_refuted():
    per = D.VOLUME_PER_HEAVY_ATOM_A3
    small = D.room_for(2.0 * per, 20)
    assert small["below_capacity_bar"] is True
    assert small["calibrated"] is False and "refuted" not in small
    assert "not a refutation" in small["note"]


def _blob_rows(rec):
    return [b for lv in ((rec or {}).get("levels") or {}).values()
            for b in (lv or {}).get("blobs") or []]


def test_the_expected_count_reaches_every_blob_the_caller_reports(
        monkeypatch):
    """Caller-level, through `ligand.assess`, which `--ligands --maps
    --expect-heavy-atoms` and the server's ligand density tool both
    reach. The blob record is the real one for the repository's ligand
    fixture with its ATP removed, so the rows have the shape
    `unmodelled_blobs` gives them."""
    import json
    import pathlib

    from depverdict import ligand as L
    from depverdict.ligand import inventory as inv
    from depverdict.ligand import report as R
    from depverdict.ligand.density import Maps

    fix = pathlib.Path(__file__).resolve().parent / "ligand"
    full = gemmi.read_structure(str(fix / "ligand_clean.cif"))
    full.setup_entities()
    ligs = inv.inventory(full)
    partial = full.clone()
    for ch in partial[0]:
        for k in range(len(ch) - 1, -1, -1):
            if ch[k].name == "ATP":
                del ch[k]
    bm = Maps(str(fix / "ligand_blob_maps.mtz"))
    bm.assert_matches_model(partial)
    real = D.unmodelled_blobs(partial, bm, ligands=ligs)
    rows = _blob_rows(real)
    assert rows and "blobs" not in real, sorted(real)
    monkeypatch.setattr(D, "unmodelled_blobs",
                        lambda *a, **k: json.loads(json.dumps(real)))

    out = L.assess(str(fix / "ligand_clean.cif"),
                   str(fix / "ligand_maps.mtz"), expect_heavy_atoms=31)
    got = _blob_rows(out["unmodelled_density"])
    assert len(got) == len(rows)
    annotated = [b for b in got if "room_for_expected" in b]
    assert len(annotated) == len(rows), (len(annotated), len(rows))
    for b in annotated:
        room = b["room_for_expected"]
        assert room["calibrated"] is False and "refuted" not in room
        assert room["blob_volume_A3"] == round(b["volume_A3"], 1)
    text = R.text({"model": "m.cif", "density": out})
    shown = _blob_rows({"levels": {
        "3.0sigma": out["unmodelled_density"]["levels"].get("3.0sigma")
        or {}}})[:6]
    assert shown, "no blob at the contour the readable report prints"
    assert text.count("against the expected compound") == len(shown), text

    none = L.assess(str(fix / "ligand_clean.cif"),
                    str(fix / "ligand_maps.mtz"))
    assert not [b for b in _blob_rows(none["unmodelled_density"])
                if "room_for_expected" in b]
