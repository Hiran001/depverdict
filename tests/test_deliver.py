#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the delivery gate.

The gate places this package's own checks on the path of every delivery,
so a package cannot be built without them. The arms here are about the
gate being unskippable:

  - a BLOCKER refuses, and the refusal names the check;
  - a standard-geometry outlier past the archive's bar refuses;
  - a check that could not run refuses by default, because a check that
    did not run is not a pass, and when overridden it is recorded as
    absent coverage;
  - `build` runs the check first, so a refused model leaves no package
    behind.

The deposition-check and geometry calls are substituted here. What is
under test is the gate's own logic, and a test that ran a real refinement
would be testing Phenix.

Run: ./.venv/bin/python -I -m pytest tests/test_deliver.py -q
"""
from __future__ import annotations

import json
import pathlib
import zipfile

import pytest

from depverdict import deliver
from depverdict.checks.registry import BLOCKER, WARNING


@pytest.fixture
def model(tmp_path):
    p = tmp_path / "model.cif"
    p.write_text("data_test\n_cell.length_a 10.0\n")
    return str(p)


@pytest.fixture
def sf(tmp_path):
    """Observations, because a package without them is not deliverable.

    These are machinery controls: they exercise the manifest, the
    digests and the override over a stub model, and the content of the
    reflections is immaterial. Some have to be supplied, because
    delivery inspects what it is given and a deposition with no
    observations is refused before any check runs. Supplying a stub
    keeps that refusal in force for these callers.
    """
    import gemmi
    import numpy as np
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    m.set_cell_for_all(gemmi.UnitCell(10, 10, 10, 90, 90, 90))
    m.add_dataset("d")
    for lab, typ in (("IMEAN", "J"), ("SIGIMEAN", "Q"),
                     ("FreeR_flag", "I")):
        m.add_column(lab, typ)
    rows = [[h, 1, 1, 10.0, 1.0, h % 20] for h in range(1, 40)]
    m.set_data(np.array(rows, dtype="float32"))
    out = tmp_path / "obs.mtz"
    m.write_to_file(str(out))
    return str(out)


def _dep(blockers=(), warnings=(), intact=True):
    findings = [{"check": c, "severity": BLOCKER, "summary": s}
                for c, s in blockers]
    findings += [{"check": c, "severity": WARNING, "summary": s}
                 for c, s in warnings]
    counts: dict = {}
    for f in findings:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    return {"findings": findings, "counts": counts, "inputs_intact": intact,
            "integrity": {"intact": intact}}


def _patch(monkeypatch, dep=None, geo=None, phenix_usable=True):
    import depverdict.run as _r
    monkeypatch.setattr(_r, "run", lambda *a, **k: dep or _dep())
    monkeypatch.setattr(
        deliver.phenix, "describe",
        lambda: ({"usable": True, "version": "2.2.1", "root": "/opt/x"}
                 if phenix_usable
                 else {"usable": False, "why": "none located"}))
    if geo is not None:
        monkeypatch.setattr(deliver.archive_geometry, "assess",
                            lambda *a, **k: geo)


CLEAN_GEO = {"state": "clean", "above_bar": [], "near_bar_rows": [],
             "clashscore": 2.3, "rows_unparsed": 0}


# ------------------------------------------------------------- blockers

def test_a_blocker_refuses_and_names_the_check(monkeypatch, model, sf):
    _patch(monkeypatch,
           dep=_dep(blockers=[("format.duplicate_category",
                               "mmCIF category _chem_comp has items in 2 "
                               "non-contiguous runs")]),
           geo=CLEAN_GEO)
    with pytest.raises(deliver.DeliveryRefused) as e:
        deliver.check_before_delivery(model, structure_factors=sf)
    assert "format.duplicate_category" in str(e.value)
    assert any("non-contiguous" in r for r in e.value.manifest["refusals"])


def test_a_warning_does_not_refuse(monkeypatch, model, sf):
    """A finding below BLOCKER does not stop a package."""
    _patch(monkeypatch,
           dep=_dep(warnings=[("some.check", "worth tidying")]),
           geo=CLEAN_GEO)
    m = deliver.check_before_delivery(model, structure_factors=sf)
    assert m["refusals"] == []


def test_an_input_that_changed_while_read_refuses(monkeypatch, model, sf):
    _patch(monkeypatch, dep=_dep(intact=False), geo=CLEAN_GEO)
    with pytest.raises(deliver.DeliveryRefused) as e:
        deliver.check_before_delivery(model, structure_factors=sf)
    assert any("digest changed" in r for r in e.value.manifest["refusals"])


# ------------------------------------------------------------- geometry

def test_a_geometry_outlier_past_the_archive_bar_refuses(monkeypatch, model, sf):
    geo = {"state": "outliers", "near_bar_rows": [], "rows_unparsed": 0,
           "above_bar": [{"chain": "A", "resname": "THR", "resnum": 18,
                          "atoms": ["CA", "CB", "OG1"], "sigmas": 7.5}]}
    _patch(monkeypatch, geo=geo)
    with pytest.raises(deliver.DeliveryRefused) as e:
        deliver.check_before_delivery(model, structure_factors=sf)
    r = " ".join(e.value.manifest["refusals"])
    assert "A/THR18" in r and "7.5 sigma" in r


def test_near_bar_alone_does_not_refuse_but_is_recorded(monkeypatch, model, sf):
    """A near-bar restraint is a warning about the next refinement, not a
    defect in this file, so it is reported and does not stop delivery."""
    geo = dict(CLEAN_GEO)
    geo["near_bar_rows"] = [{"chain": "B", "resname": "ARG", "resnum": 14,
                             "atoms": ["CA", "CB", "CG"], "sigmas": 4.8}]
    _patch(monkeypatch, geo=geo)
    m = deliver.check_before_delivery(model, structure_factors=sf)
    assert m["refusals"] == []
    # The bar and the count are different quantities under different
    # names. The producer writes `near_bar` as the sigma bar and
    # `near_bar_rows` as the rows, and the manifest reports the bar under
    # its own name and the count as `n_near_bar`.
    assert m["archive_geometry"]["n_near_bar"] == 1
    assert m["archive_geometry"]["near_bar"] == geo.get("near_bar")


# --------------------------------------------------- could not run arms

def test_geometry_that_could_not_be_assessed_refuses_by_default(
        monkeypatch, model, sf):
    _patch(monkeypatch,
           geo={"state": "not_assessed", "why": "no restraint dictionary"})
    with pytest.raises(deliver.DeliveryRefused) as e:
        deliver.check_before_delivery(model, structure_factors=sf)
    assert any("not a pass" in r for r in e.value.manifest["refusals"])


def test_the_override_records_the_absent_coverage(monkeypatch, model, sf):
    _patch(monkeypatch,
           geo={"state": "not_assessed", "why": "no restraint dictionary"})
    m = deliver.check_before_delivery(model, structure_factors=sf, require_geometry=False)
    assert m["refusals"] == []
    assert any("no restraint dictionary" in s for s in m["not_assessed"])


def test_no_phenix_refuses_by_default_and_says_ccp4_is_not_a_substitute(
        monkeypatch, model, sf):
    _patch(monkeypatch, phenix_usable=False)
    with pytest.raises(deliver.DeliveryRefused) as e:
        deliver.check_before_delivery(model, structure_factors=sf)
    r = " ".join(e.value.manifest["refusals"])
    assert "NOT a substitute" in r


# ------------------------------------------------------------- the build

def test_a_refused_model_leaves_no_package(monkeypatch, model, tmp_path):
    """The check runs before the file is written, so a refused model
    leaves no package."""
    out = tmp_path / "pkg.zip"
    _patch(monkeypatch,
           dep=_dep(blockers=[("format.duplicate_category", "split")]),
           geo=CLEAN_GEO)
    with pytest.raises(deliver.DeliveryRefused):
        deliver.build(model, str(out))
    assert not out.exists(), "a refused delivery must leave no package"


def test_a_clean_model_builds_with_its_manifest_inside(
        monkeypatch, model, tmp_path, sf):
    out = tmp_path / "pkg.zip"
    _patch(monkeypatch, geo=CLEAN_GEO)
    m = deliver.build(model, str(out), structure_factors=sf, what_changed="what changed here")
    assert out.exists()
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert "CHECKED_BEFORE_SENDING.json" in names
        assert "WHAT_CHANGED.txt" in names
        rec = json.loads(z.read("CHECKED_BEFORE_SENDING.json"))
    assert rec["archive_geometry"]["state"] == "clean"
    assert rec["refusals"] == []
    assert m["package_sha256_16"]


def test_every_member_is_digested_in_the_manifest(
        monkeypatch, model, tmp_path, sf):
    extra = tmp_path / "extra.txt"
    extra.write_text("x")
    out = tmp_path / "pkg.zip"
    _patch(monkeypatch, geo=CLEAN_GEO)
    m = deliver.build(model, str(out), structure_factors=sf, extra_files={"extra.txt": str(extra)})
    # The observations are a member of the package, because delivery
    # requires them, and are digested like every other member. The
    # control is that every member carries a digest.
    assert set(m["files"]) == {"model.cif", "extra.txt", "obs.mtz"}
    for name, info in m["files"].items():
        assert len(info["sha256_16"]) == 16, (name, info)


def test_the_manifest_states_what_it_does_not_establish(
        monkeypatch, model, tmp_path, sf):
    _patch(monkeypatch, geo=CLEAN_GEO)
    m = deliver.check_before_delivery(model, structure_factors=sf)
    text = " ".join(m["what_this_does_not_establish"])
    assert "scientifically right" in text
    assert "omit_site" in text, (
        "a removal is a separate question and the manifest must say so")


def test_a_missing_model_raises_before_anything_else(tmp_path):
    with pytest.raises(FileNotFoundError):
        deliver.check_before_delivery(str(tmp_path / "nope.cif"))


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))


# ------------------------------------------------- declared exceptions

def test_an_accepted_blocker_does_not_refuse_but_is_recorded(
        monkeypatch, model, sf):
    """A blocker the depositor resolves outside the coordinate file can
    be accepted, and still appears in the manifest with its reason.
    `entity.seqres_present` is such a case: the sequence is entered in
    the deposition session and is absent from the deposited file too."""
    _patch(monkeypatch,
           dep=_dep(blockers=[("entity.seqres_present", "no SEQRES")]),
           geo=CLEAN_GEO)
    m = deliver.check_before_delivery(
        model, structure_factors=sf,
        accept_blockers={"entity.seqres_present":
                         "the depositor enters sequences in the "
                         "deposition session"})
    assert m["refusals"] == []
    assert len(m["accepted_blockers"]) == 1
    rec = m["accepted_blockers"][0]
    assert rec["check"] == "entity.seqres_present"
    assert "deposition session" in rec["accepted_because"]


def test_accepting_one_blocker_does_not_accept_another(monkeypatch, model):
    """The exception is per check: accepting one blocker leaves every
    other in force."""
    _patch(monkeypatch,
           dep=_dep(blockers=[("entity.seqres_present", "no SEQRES"),
                              ("format.duplicate_category", "split")]),
           geo=CLEAN_GEO)
    with pytest.raises(deliver.DeliveryRefused) as e:
        deliver.check_before_delivery(
            model, accept_blockers={"entity.seqres_present": "supplied "
                                    "in the deposition session"})
    assert any("format.duplicate_category" in r
               for r in e.value.manifest["refusals"])
    assert len(e.value.manifest["accepted_blockers"]) == 1


def test_an_exception_with_no_reason_is_refused(monkeypatch, model):
    """An exception has to carry a reason, so that it can be reviewed."""
    _patch(monkeypatch, geo=CLEAN_GEO)
    with pytest.raises(ValueError) as e:
        deliver.check_before_delivery(
            model, accept_blockers={"entity.seqres_present": "   "})
    assert "no reason" in str(e.value)


def test_the_accepted_blocker_reaches_the_package(
        monkeypatch, model, tmp_path, sf):
    out = tmp_path / "pkg.zip"
    _patch(monkeypatch,
           dep=_dep(blockers=[("entity.seqres_present", "no SEQRES")]),
           geo=CLEAN_GEO)
    deliver.build(model, str(out), structure_factors=sf,
                  accept_blockers={"entity.seqres_present": "session"})
    with zipfile.ZipFile(out) as z:
        rec = json.loads(z.read("CHECKED_BEFORE_SENDING.json"))
    assert rec["accepted_blockers"][0]["check"] == "entity.seqres_present"


def test_a_note_given_to_the_delivery_is_a_member_of_its_zip(
        monkeypatch, model, tmp_path, sf):
    note = tmp_path / "methods_note.txt"
    note.write_text("refined with the depositor's protocol")
    out = tmp_path / "pkg.zip"
    _patch(monkeypatch, geo=CLEAN_GEO)
    m = deliver.build(model, str(out), structure_factors=sf, notes=[str(note)])
    with zipfile.ZipFile(out) as z:
        assert "methods_note.txt" in z.namelist(), z.namelist()
    assert "methods_note.txt" in m["files"], sorted(m["files"])
