# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the Phenix line of the environment report.

Phenix is entered by sourcing its setup script, as CCP4 is, so an
installation the package uses (for the archive's validation report and
the archive-geometry judge) is not on PATH. The report therefore states
what the package's own locator finds, with the root, the version and
what uses it, in the JSON and in the text. The locator is replaced here
by an invented installation, and the report runs in a scratch directory
because a version probe of one program writes into its working
directory.
"""
from depverdict import phenix, setup_cmd

FOUND = {"root": "/opt/invented/phenix-9.9", "setup_script": None,
         "already_sourced": False, "version": "9.9-invented",
         "usable": True}
ABSENT = {"root": None, "setup_script": None, "already_sourced": False,
          "usable": False, "why": "no Phenix installation was located"}


def test_the_json_reports_the_installation_the_locator_finds(
        monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(phenix, "describe", lambda: dict(FOUND))
    d = setup_cmd.doctor_data()
    assert d["phenix"] is True
    assert d["phenix_environment"]["root"] == FOUND["root"]
    assert d["phenix_environment"]["version"] == FOUND["version"]
    assert "validation report" in d["phenix_environment"]["used_by"]
    assert isinstance(d["phenix_on_path"], bool)


def test_the_text_names_the_installation_and_what_uses_it(monkeypatch,
                                                          tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(phenix, "describe", lambda: dict(FOUND))
    setup_cmd.doctor()
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if "Phenix" in x)
    assert "9.9-invented" in line and FOUND["root"] in line, line
    assert "not required" not in out


def test_an_absent_installation_is_reported_as_absent(monkeypatch,
                                                      tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(phenix, "describe", lambda: dict(ABSENT))
    d = setup_cmd.doctor_data()
    assert d["phenix"] is False
    setup_cmd.doctor()
    out = capsys.readouterr().out
    assert "not usable here" in out and "--end-to-end" in out
