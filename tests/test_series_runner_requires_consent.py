# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the case-series runner's consent and its record.

Every round of a series sends a model and its reflections to the wwPDB
validation service, so the runner itself refuses without
`--i-consent-to-send-to-wwpdb` (or the package's own consent flag), before
anything is started or written, and passes the package's flag to each
round only when it was given. `series.json` names the depositor's
refinement script with its digest.

The package the rounds run is a stand-in, a `depverdict` that records the
arguments it was called with and sends nothing, in a directory built
here, so no round reaches the network.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "run_case_series.py"


def _stand_in(tmp_path):
    pkg = tmp_path / "code" / "depverdict"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['STAND_IN_LOG'], 'a').write("
        "json.dumps(sys.argv[1:]) + '\\n')\n"
        "print(json.dumps({'verdict': 'MODEL_UNCHANGED', "
        "'status': {'execution': 'completed'}, 'operations_failed': []}))\n")
    (tmp_path / "model.cif").write_text("an invented model\n")
    (tmp_path / "sf.mtz").write_bytes(b"invented reflections")
    (tmp_path / "refine.sh").write_text("refmac5 <<eof\nncyc 5\neof\n")
    return tmp_path / "code"


def _series(tmp_path, tag, *extra):
    code = _stand_in(tmp_path) if not (tmp_path / "code").exists() \
        else tmp_path / "code"
    log = tmp_path / f"{tag}.jsonl"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({"STAND_IN_LOG": str(log),
                "GIT_CEILING_DIRECTORIES": str(tmp_path)})
    out = tmp_path / f"series_{tag}"
    r = subprocess.run(
        [sys.executable, "-B", str(RUNNER), "--label", "stand-in",
         "--model", str(tmp_path / "model.cif"),
         "--sf", str(tmp_path / "sf.mtz"), "--code", str(code),
         "--out", str(out), "--max-rounds", "1",
         "--script", str(tmp_path / "refine.sh"), *extra],
        capture_output=True, text=True, env=env, cwd=str(tmp_path),
        timeout=300)
    calls = [json.loads(x) for x in log.read_text().splitlines()] \
        if log.exists() else []
    return r, calls, out


def test_without_consent_nothing_runs_and_nothing_is_written(tmp_path):
    r, calls, out = _series(tmp_path, "without")
    assert r.returncode == 4, (r.returncode, r.stdout, r.stderr)
    assert calls == [], calls
    assert not out.exists()
    assert "--i-consent-to-send-to-wwpdb" in r.stdout


def test_with_consent_each_round_is_given_the_packages_flag(tmp_path):
    r, calls, out = _series(tmp_path, "with",
                            "--i-consent-to-send-to-wwpdb")
    assert calls, (r.returncode, r.stdout, r.stderr)
    assert "--i-am-sending-this-to-wwpdb" in calls[0], calls[0]
    rec = json.loads((out / "series.json").read_text())
    assert rec["consent_to_send"] is True


def test_the_packages_own_consent_flag_is_accepted(tmp_path):
    r, calls, out = _series(tmp_path, "alias",
                            "--i-am-sending-this-to-wwpdb")
    assert calls and "--i-am-sending-this-to-wwpdb" in calls[0], (
        r.returncode, r.stdout, r.stderr)


def test_the_series_record_names_the_refinement_script_and_its_digest(
        tmp_path):
    r, calls, out = _series(tmp_path, "script",
                            "--i-consent-to-send-to-wwpdb")
    rec = json.loads((out / "series.json").read_text())
    script = tmp_path / "refine.sh"
    assert rec["script"] == str(script)
    assert rec["script_sha256"] == hashlib.sha256(
        script.read_bytes()).hexdigest()
    assert rec["observation"] == "amplitude" and rec["max_rounds"] == 1
    assert "--refinement-script" in calls[0]
