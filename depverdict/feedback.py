# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Write a report the user can choose to share. This module sends nothing.

A tool improves from knowing which checks misfire in practice. A
depositor's unpublished structure, its target, its defects and its stage of
completion are what they cannot disclose, so the report is a local file:

  the tool writes a file, the user reads it, the user decides.

This module opens no connection. It has no address to configure and no
credential to store. The package's one transfer is the validation-report
request made by `--fetch-report` and `--end-to-end`, a separate act that
requires its own consent.

Two levels, both explicit:

  --report        a redacted bundle: which checks fired, and nothing identifying
  --report full   adds the finding text, which may name residues and components

The redacted form is the default. It is enough to identify a misfiring
check.
"""
from __future__ import annotations
import datetime, hashlib, json, pathlib, platform, sys


def _salt(model_path: str) -> str:
    """A stable token for one model path, so that repeated reports about
    one structure can be correlated.

    The token is the first 12 hexadecimal characters of the SHA-256 of the
    resolved path. The file's contents are not read, and the name and the
    path are not carried in readable form. A reader who already knows the
    path can confirm it against the token.
    """
    return hashlib.sha256(str(pathlib.Path(model_path).resolve()).encode()
                          ).hexdigest()[:12]


def build(result: dict, full: bool = False) -> dict:
    """Assemble the shareable report. Redacted unless `full`."""
    findings = []
    for f in result.get("findings", []):
        row = {"check": f["check"], "severity": f["severity"]}
        if full:
            row["summary"] = f["summary"]
            row["evidence"] = f.get("evidence", "")
        findings.append(row)

    return {
        "report_version": 1,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "redacted": not full,
        "structure_token": _salt(result.get("model", "")),
        "environment": {"python": platform.python_version(),
                        "platform": platform.system()},
        "counts": result.get("counts", {}),
        "findings": findings,
        "note": ("Redacted: check names and severities only. No file names, no "
                 "paths, no sequences, no coordinates, no cell, no resolution, "
                 "no ligand identities." if not full else
                 "FULL report: includes finding text, which can name residues, "
                 "chemical components and annotation values. Read it before "
                 "sharing it."),
    }


def write(result: dict, out_path: str = "", full: bool = False) -> str:
    """Write the report and return the notice that tells the user where it
    is, what it contains and how to share it."""
    rep = build(result, full=full)
    p = (pathlib.Path(out_path) if out_path else
         pathlib.Path.cwd() / f"depverdict-report-{rep['structure_token']}.json")
    p.write_text(json.dumps(rep, indent=2))

    kind = "FULL" if full else "redacted"
    lines = [
        "", "=" * 74,
        f"{kind} report written to:",
        f"  {p}",
        "=" * 74, "",
        "NOTHING HAS BEEN SENT. Writing this report opens no connection.",
        "",
        "Open the file and read it. If it is useful to the maintainers, attach",
        "it to an issue yourself:",
        "",
        "  https://github.com/Hiran001/depverdict/issues",
        "",
    ]
    if not full:
        lines += [
            "This redacted report contains check names and severities only:",
            "no file names, paths, sequences, coordinates, cell, resolution or",
            "ligand identities. It is enough to diagnose a misfiring check.",
            "",
            "If a maintainer needs more, they will ask, and `--report full`",
            "adds the finding text. Read that one before sharing it: it can",
            "name residues and chemical components.",
        ]
    else:
        lines += [
            "WARNING: this FULL report includes finding text. That can name",
            "residues, chemical components and annotation values from your",
            "structure. Read every line before sharing it with anyone.",
        ]
    lines += ["", "=" * 74]
    return "\n".join(lines)
