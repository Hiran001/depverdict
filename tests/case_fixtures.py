# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Where the worked structures live on this machine, by logical name.

Some suites run against models, maps and validation reports from
unpublished work. Neither the files nor their names are tracked in this
repository, because a construct identifier in a tracked path discloses
what was studied to anyone who clones it. The paths are held in a local,
untracked map, and a suite asks for a file by a name that describes its
role, such as `full_round5_report`, rather than by a filename.

The map is looked for in this order:

1. `$DEPVERDICT_CASE_FIXTURES`, a path to a JSON file;
2. `tests/case_fixtures.local.json` beside this module.

Without a map, `path()` returns a path that does not exist and `require()`
raises `FixturesAbsent` with a message naming what is missing. A suite
that catches it exits `2`, the status for a control that could not run:
nothing was compared, so nothing was established. The status is distinct
from a pass so that a suite whose inputs are absent is not counted as one
that passed.

The map is a JSON object of name to absolute path. A name this module
does not know raises `KeyError`, so that a mistyped key is not read as
absent data.
"""
from __future__ import annotations

import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
LOCAL = HERE / "case_fixtures.local.json"

#: Every name a suite may ask for, with its role. Any other name raises
#: KeyError, so a mistyped key is not read as missing data and does not
#: turn a control into a skip.
KEYS = {
    "case_root":
        "the working directory of the case project",
    "deliverables_root":
        "where validation packages are assembled",
    "full_maps":
        "map coefficients for the full-length construct",
    "full_prepared_model":
        "the full-length construct as first prepared",
    "full_real_space_model":
        "the full-length construct after the all-atom real-space "
        "route",
    "full_round11_model":
        "the full-length construct at round 11",
    "full_round11_report":
        "the returned validation report for round 11",
    "full_round11_report_pdf":
        "the round 11 report as the service renders it for a reader",
    "full_round2_model":
        "the full-length construct after the covalent geometry "
        "correction",
    "full_round5_model":
        "the full-length construct at round 5",
    "full_round5_report":
        "the returned validation report for round 5",
    "full_round8_report":
        "the returned validation report for round 8",
    "trunc_annotated_model":
        "the truncated construct, B factors annotated and geometry "
        "corrected",
    "trunc_deposited_model":
        "the truncated construct as deposited",
    "trunc_maps":
        "map coefficients for the truncated construct",
    "trunc_round7_model":
        "the truncated construct at round 7",
    "trunc_round7_report":
        "the returned validation report for the truncated construct "
        "at round 7",
}


class FixturesAbsent(RuntimeError):
    """The worked structures are not on this machine."""


def _load() -> dict:
    env = os.environ.get("DEPVERDICT_CASE_FIXTURES")
    for cand in ([pathlib.Path(env)] if env else []) + [LOCAL]:
        if cand.is_file():
            try:
                return json.loads(cand.read_text())
            except ValueError as e:
                raise FixturesAbsent(
                    "%s does not parse as JSON: %s" % (cand, e)) from e
    return {}


_MAP = _load()


def available() -> bool:
    return bool(_MAP)


#: Values measured on the worked structures, by the suite that checks
#: them. They are held in the local map beside the paths, under the key
#: "expected", because a residue number, an observed angle or a
#: validation figure measured on an unpublished structure identifies it
#: as surely as its file name does. The suites carry the checks and the
#: map carries the values. A name not listed here raises KeyError, so a
#: mistyped name is not read as absent data.
EXPECTED = {
    "link_angles":
        "the peptide-link outliers of the full-length construct at "
        "round 5: residues, observed angles, report means and sigmas",
    "sidechain_evidence":
        "side chains of the truncated construct at round 7 and their "
        "2mFo-DFc profiles",
    "real_space":
        "the intra-residue pairs and torsions of the full-length "
        "construct's real-space refit",
    "molprobity_gate":
        "MolProbity figures of the full-length construct before and "
        "after the real-space refit, and the residue the gate refits",
    "local_refine":
        "the residue the local-refinement controls free",
    "valreport_rows":
        "the round 11 report's water triage, EDIAm medians and row "
        "count",
    "prediction":
        "the round 11 prediction's scored figures",
    "attribute":
        "residues and figures of the round 5, 8 and 11 reports",
    "orchestrate_catalogue":
        "figures the catalogue controls read on the full-length "
        "construct",
    "orchestrate_policy":
        "residues the policy controls read on the full-length "
        "construct",
    "tls_join_alignment":
        "residues of the truncated construct as deposited",
}


def expected(name: str):
    """The values the map holds for `name`, or None where it holds none.

    None is the same state as an absent structure: the arm that needs
    the values could not run, and says so, rather than passing over an
    empty table. A name not in `EXPECTED` raises KeyError.
    """
    if name not in EXPECTED:
        raise KeyError(
            "%r is not a known set of expected values. Known: %s"
            % (name, ", ".join(sorted(EXPECTED))))
    got = (_MAP.get("expected") or {}).get(name)
    return got or None


#: Returned where a fixture is not on this machine. It is a path that
#: does not exist rather than None, because every caller guards with
#: `.exists()` and a None would raise at import, before the guard: the
#: suite would then fail to collect instead of reporting that its inputs
#: are absent. No filesystem offers this directory, and the key is
#: appended to it so that a traceback names the fixture that was wanted.
_ABSENT = pathlib.Path("/nonexistent/depverdict-case-fixture-absent")


def missing(key: str) -> pathlib.Path:
    """The non-existent path standing in for an absent `key`."""
    return _ABSENT / key


def path(key: str) -> pathlib.Path:
    """The path for `key`, or a non-existent one where it is absent.

    Never None: a caller tests `.exists()` and gets False.
    """
    if key not in KEYS:
        raise KeyError(
            "%r is not a known fixture. Known: %s"
            % (key, ", ".join(sorted(KEYS))))
    raw = _MAP.get(key)
    if not raw:
        return missing(key)
    p = pathlib.Path(raw).expanduser()
    return p if p.exists() else missing(key)


def require(*keys: str):
    """The paths for `keys`, raising FixturesAbsent naming what is missing.

    A caller catches this and exits 2. No placeholder is returned,
    because a suite run against a path that does not exist measures
    nothing and would report that as a result.
    """
    out, absent = [], []
    for k in keys:
        p = path(k)
        if not p.exists():
            absent.append("%s (%s)" % (k, KEYS[k]))
        out.append(p)
    missing = absent
    if missing:
        raise FixturesAbsent(
            "the worked structures are not available here, so this "
            "control COULD NOT RUN and establishes nothing. Missing: "
            + "; ".join(missing)
            + ". Point DEPVERDICT_CASE_FIXTURES at a JSON map of these "
              "names to absolute paths, or place one at "
            + str(LOCAL.name) + " beside the suites.")
    return out[0] if len(out) == 1 else tuple(out)
