# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Evidence status of a diagnostic classification, returned with the result.

The status is attached to the finding itself and travels with it into the
report, the JSON and whatever reads the output next, so that a limitation is
available at the point of use and not only in the documentation.

Each entry records what was measured: the reference, the result and n. A
reader can then weigh the claim rather than rely on the label. The entries
cover the three classes of `diagnose.ncs.systematic_outliers`. A key with no
entry is returned as `unvalidated`.
"""
from __future__ import annotations

VALIDATED = "validated"
UNVALIDATED = "unvalidated"
REFUTED = "refuted-as-predictor"

STATUS: dict[str, dict] = {
    "ncs.systematic": {
        "status": REFUTED,
        "claim": "an outlier present in most NCS copies, with copies agreeing "
                 "closely, is real and should be left alone",
        "tested_against": "PDB-REDO rebuilding decisions, 96 held-out PDB entries",
        "result": "no discriminating power: 0.925 of 'systematic' positions left "
                  "unchanged versus 0.921 of 'isolated', difference +0.005, "
                  "95% CI [-0.015, +0.024], minimum detectable effect 0.027",
        "n": {"systematic": 2444, "isolated": 1071},
        "how_to_use": "As a pointer to where to LOOK. Never as a reason to leave "
                      "something alone or to change it. Check the density.",
        "caveat": "This does not disprove the underlying idea. The reference "
                  "system leaves ~92% of residues alone in both classes, so it "
                  "is a blunt instrument, and 'left alone' is not the same claim "
                  "as 'geometrically correct'. It is simply the best independent "
                  "test available and it gave no support.",
    },
    "ncs.poorly_determined": {
        "status": UNVALIDATED,
        "claim": "positions where NCS copies disagree are poorly determined by "
                 "the data",
        "tested_against": "the same benchmark, as an UNPLANNED observation",
        "result": "large effect: 0.694 left unchanged versus 0.925 for other "
                  "classes, intervals far apart",
        "n": {"poorly_determined": 1626},
        "how_to_use": "Promising, but this was not the pre-registered hypothesis. "
                      "Treat as a hypothesis awaiting its own test on entries not "
                      "used in that benchmark.",
        "caveat": "Reporting an unplanned pattern as a finding is choosing the "
                  "analysis after seeing the data. It is recorded, not claimed.",
    },
    "ncs.isolated": {
        "status": REFUTED,
        "claim": "an outlier in only some copies is more likely a genuine slip",
        "tested_against": "PDB-REDO rebuilding decisions, 96 held-out PDB entries",
        "result": "indistinguishable from 'systematic' (0.921 vs 0.925)",
        "n": {"isolated": 1071},
        "how_to_use": "Do not weight this above 'systematic'. They did not differ.",
        "caveat": "See ncs.systematic.",
    },
}


def for_key(key: str) -> dict:
    return STATUS.get(key, {
        "status": UNVALIDATED,
        "claim": "(not recorded)",
        "how_to_use": "No benchmark has been run for this. Treat as a hypothesis.",
    })


def banner(keys: list[str]) -> str:
    """A text block that precedes the classifications it qualifies."""
    lines = ["EVIDENCE STATUS OF WHAT FOLLOWS", "-" * 62]
    for k in keys:
        s = for_key(k)
        lines += [f"  {k}: {s['status'].upper()}",
                  f"    claim   : {s.get('claim','')}",
                  f"    tested  : {s.get('tested_against','not tested')}",
                  f"    result  : {s.get('result','-')}",
                  f"    use as  : {s.get('how_to_use','')}", ""]
    lines += ["These classifications are POINTERS, not verdicts. The density and",
              "the experimental record decide. Nothing here has been shown to",
              "predict what should be changed.", "-" * 62]
    return "\n".join(lines)
