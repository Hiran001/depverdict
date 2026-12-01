"""The series promotes a round's model only on the archive's verdict of
that round; an unmeasured required measurement is incomplete, never
saturation; paths are the caller's; a timed-out child leaves a terminal
outcome."""
import importlib.util
import json
import os
import pathlib
import subprocess

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "series_runner_tests", _HERE / "test_case_series_runner.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def _round(verdict, final):
    r = T._judged(final)
    r["verdict"] = verdict
    return r


def test_a_round_the_archive_judged_worse_is_not_kept(tmp_path) -> None:
    plan = {"round": [_round("WORSE_ON_THE_ARCHIVE", "m1.cif")],
            "compare": [T._compared("IMPROVED", False)]}
    rc, series, _ = T._series(tmp_path, plan)
    assert series["series_verdict"] == "WORSE ON THE ARCHIVE", series
    assert series["final_model"] == str(tmp_path / "in.cif"), series
    assert series["rounds"][0]["comparison"]["model_kept"] is False


def test_a_mixed_round_is_left_to_the_depositor(tmp_path) -> None:
    plan = {"round": [_round("MIXED_ON_THE_ARCHIVE", "m1.cif")],
            "compare": [T._compared("IMPROVED", False)]}
    rc, series, _ = T._series(tmp_path, plan)
    assert series["series_verdict"].startswith("MIXED ON THE ARCHIVE"), series
    assert series["final_model"] == str(tmp_path / "in.cif"), series


def test_an_improved_round_is_still_kept(tmp_path) -> None:
    plan = {"round": [_round("IMPROVED_ON_THE_ARCHIVE", "m1.cif"),
                      _round("IMPROVED_ON_THE_ARCHIVE", "m2.cif")],
            "compare": [T._compared("IMPROVED", False),
                        T._compared("NOT IMPROVED", True)]}
    rc, series, _ = T._series(tmp_path, plan)
    assert series["final_model"] == "m1.cif", series


def test_an_unchanged_round_without_r_free_is_incomplete() -> None:
    R = T._runner()
    rec = T._rec(verdict="MODEL_UNCHANGED", exit=0, coordinates_changed=False,
                 local_loop={"ran": True, "operations_failed": [],
                             "r_free_not_measured": [{"model": "in.cif"}]})
    reading, why = R.round_outcome(rec, 0)
    assert reading == R.INCOMPLETE, (reading, why)
    rec["local_loop"]["r_free_not_measured"] = []
    assert R.round_outcome(rec, 0)[0] == R.SATURATED


def test_relative_paths_are_the_callers(tmp_path) -> None:
    os.chdir(tmp_path)
    plan = {"round": [_round("WORSE_ON_THE_ARCHIVE", "m1.cif")],
            "compare": [T._compared("IMPROVED", False)]}
    R = T._runner()
    code = tmp_path / "code"
    (code / "depverdict").mkdir(parents=True)
    (code / "depverdict" / "__init__.py").write_text("")
    (code / "depverdict" / "__main__.py").write_text(T.FAKE_MAIN)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "in.cif").write_text("data_in\n")
    (tmp_path / "in.mtz").write_text("sf\n")
    os.environ["FAKE_STATE"] = str(tmp_path / "state.json")
    os.environ["FAKE_PLAN"] = str(tmp_path / "plan.json")
    try:
        R.main(["--label", "rel", "--model", "in.cif", "--sf", "in.mtz",
                "--code", str(code), "--out", "out",
                "--i-consent-to-send-to-wwpdb"])
    finally:
        os.environ.pop("FAKE_STATE"); os.environ.pop("FAKE_PLAN")
    argv = json.loads((tmp_path / "state.json").read_text())["argv"][0]
    assert argv[0] == str(tmp_path / "in.cif"), argv
    assert str(tmp_path / "out" / "round1") in argv, argv


def test_a_timed_out_round_ends_the_series_incomplete(tmp_path,
                                                      monkeypatch) -> None:
    R = T._runner()
    real = subprocess.run

    def run(argv, *a, **k):
        if "--end-to-end" in argv:
            raise subprocess.TimeoutExpired(argv, 1, output=b"partial")
        return real(argv, *a, **k)
    monkeypatch.setattr(R.subprocess, "run", run)
    code = tmp_path / "code"
    (code / "depverdict").mkdir(parents=True)
    (code / "depverdict" / "__init__.py").write_text("")
    (tmp_path / "in.cif").write_text("data_in\n")
    (tmp_path / "in.mtz").write_text("sf\n")
    rc = R.main(["--label", "t", "--model", str(tmp_path / "in.cif"),
                 "--sf", str(tmp_path / "in.mtz"), "--code", str(code),
                 "--out", str(tmp_path / "out"),
                 "--i-consent-to-send-to-wwpdb"])
    series = json.loads((tmp_path / "out" / "series.json").read_text())
    assert series["series_verdict"] == "INCOMPLETE", series
    assert series["rounds"][0]["reading"] == "INCOMPLETE", series
    assert (tmp_path / "out" / "round1.json.partial").read_text() == "partial"
    assert rc != 0


def test_a_targeted_only_round_is_kept(tmp_path) -> None:
    plan = {"round": [_round("IMPROVED_ON_TARGETED_METRICS_ONLY", "m1.cif"),
                      _round("IMPROVED_ON_THE_ARCHIVE", "m2.cif")],
            "compare": [T._compared("IMPROVED", False),
                        T._compared("NOT IMPROVED", True)]}
    rc, series, _ = T._series(tmp_path, plan)
    assert series["final_model"] == "m1.cif", series


def test_a_round_with_no_measured_verdict_is_not_kept(tmp_path) -> None:
    plan = {"round": [_round("NOT_JUDGED", "m1.cif")],
            "compare": [T._compared("IMPROVED", False)]}
    rc, series, _ = T._series(tmp_path, plan)
    assert series["final_model"] == str(tmp_path / "in.cif"), series
