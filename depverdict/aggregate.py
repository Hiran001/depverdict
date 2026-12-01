# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Aggregate the reports that users chose to send.

Collection is manual by design. A user runs `--report`, reads the file, and
sends it or does not. This module reads the reports that arrived. Nothing in
this package transmits anything, so a depositor can read the whole of what
would be shared before passing it on.

What it answers, in priority order:

  which checks fire most often      where users spend their time
  which checks never fire           a rare defect, or a check that cannot
                                    trigger
  which fire at BLOCKER level       what is stopping depositions
  which fire suspiciously often     a rate of 90% of structures or more
                                    usually means a false positive, not a
                                    universal problem
  what environments are in use      whether a dependency is missing on
                                    users' machines

A check fires on a structure when the latest report of that structure
carries a finding from it at any level other than INFO. Reports carry no
paths, sequences or coordinates unless the sender chose `--report full`, and
the summary says how many of each kind arrived.
"""
from __future__ import annotations
import collections, json, pathlib, statistics


def load(directory: str) -> tuple[list[dict], list[str]]:
    """Read every report in a directory. Returns (reports, problems)."""
    d = pathlib.Path(directory).expanduser()
    reports, problems = [], []
    if not d.exists():
        return [], [f"no such directory: {d}"]
    for p in sorted(d.rglob("*.json")):
        try:
            j = json.loads(p.read_text())
        except Exception as e:
            problems.append(f"{p.name}: not readable ({type(e).__name__})")
            continue
        if j.get("report_version") is None or "findings" not in j:
            problems.append(f"{p.name}: not a depverdict report")
            continue
        j["_file"] = p.name
        reports.append(j)
    return reports, problems


def aggregate(directory: str) -> dict:
    reports, problems = load(directory)
    if not reports:
        return {"reports": 0, "problems": problems,
                "note": "No depverdict reports found. They are the JSON files "
                        "produced by `depverdict ... --report`."}

    # One structure may be reported repeatedly while it is being worked on.
    # Each structure is counted once for prevalence, from its latest report,
    # and the repeats are kept for a separate view.
    by_structure: dict[str, list[dict]] = collections.defaultdict(list)
    for r in reports:
        by_structure[r.get("structure_token", r["_file"])].append(r)

    fires = collections.Counter()          # structures where a check fired
    severities: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    blockers = collections.Counter()
    seen_checks = set()

    for token, group in by_structure.items():
        latest = max(group, key=lambda r: r.get("generated", ""))
        struct_checks = set()
        for f in latest["findings"]:
            chk, sev = f["check"], f["severity"]
            seen_checks.add(chk)
            severities[chk][sev] += 1
            if sev != "INFO":
                struct_checks.add(chk)
            if sev == "BLOCKER":
                blockers[chk] += 1
        for c in struct_checks:
            fires[c] += 1

    n = len(by_structure)
    rates = {c: fires[c] / n for c in seen_checks}
    never = sorted(c for c in seen_checks if fires[c] == 0)
    suspicious = sorted((c for c in seen_checks if rates[c] >= 0.90),
                        key=lambda c: -rates[c])

    envs = collections.Counter(
        f"python {r.get('environment', {}).get('python', '?')} "
        f"on {r.get('environment', {}).get('platform', '?')}" for r in reports)
    repeats = sorted(((len(g), t) for t, g in by_structure.items() if len(g) > 1),
                     reverse=True)

    return {
        "reports": len(reports),
        "distinct_structures": n,
        "redacted": sum(1 for r in reports if r.get("redacted")),
        "full": sum(1 for r in reports if not r.get("redacted")),
        "problems": problems,
        "fire_rate": {c: round(rates[c], 3) for c in
                      sorted(seen_checks, key=lambda c: -rates[c])},
        "blockers": dict(blockers.most_common()),
        "never_fired": never,
        "suspiciously_common": suspicious,
        "severity_mix": {c: dict(severities[c]) for c in
                         sorted(seen_checks, key=lambda c: -rates[c])},
        "environments": dict(envs.most_common()),
        "repeat_submissions": [{"structure": t, "reports": k} for k, t in repeats[:10]],
        "interpretation": {
            "suspiciously_common": "A check firing on nearly every structure is "
                                   "more often a false positive than a universal "
                                   "problem. Verify against a curated entry "
                                   "before treating it as a finding.",
            "never_fired": "Either the defect is rare, or the check cannot "
                           "trigger. Confirm it still fires on its test case.",
            "repeat_submissions": "A structure reported many times is someone "
                                  "iterating on a problem the tool did not "
                                  "resolve. Worth asking them about.",
        },
    }


def text(a: dict) -> str:
    if not a.get("reports"):
        return a.get("note", "nothing to aggregate")
    BAR = "=" * 74
    L = [BAR, "DEPVERDICT REPORT AGGREGATE", BAR, "",
         f"reports received     {a['reports']}",
         f"distinct structures  {a['distinct_structures']}",
         f"redacted / full      {a['redacted']} / {a['full']}"]
    if a["problems"]:
        L += ["", f"unreadable ({len(a['problems'])}):"] + \
             [f"    {p}" for p in a["problems"][:5]]

    L += ["", BAR, "WHAT USERS ACTUALLY HIT (share of structures)", BAR]
    for c, r in list(a["fire_rate"].items())[:18]:
        mix = a["severity_mix"].get(c, {})
        worst = ("BLOCKER" if mix.get("BLOCKER") else
                 "REQUIRED" if mix.get("REQUIRED") else
                 "WARNING" if mix.get("WARNING") else "INFO")
        bar = "#" * int(round(r * 30))
        L.append(f"  {c:34} {r:5.0%} {bar:<30} worst={worst}")

    if a["blockers"]:
        L += ["", BAR, "BLOCKING DEPOSITIONS (fix these first)", BAR]
        for c, k in a["blockers"].items():
            L.append(f"  {c:34} {k} structure(s)")

    if a["suspiciously_common"]:
        L += ["", BAR, "SUSPICIOUSLY COMMON (likely false positives)", BAR]
        for c in a["suspiciously_common"]:
            L.append(f"  {c:34} {a['fire_rate'][c]:.0%}")
        L.append("  " + a["interpretation"]["suspiciously_common"])

    if a["never_fired"]:
        L += ["", BAR, "NEVER FIRED", BAR]
        L += [f"  {c}" for c in a["never_fired"]]
        L.append("  " + a["interpretation"]["never_fired"])

    if a["repeat_submissions"]:
        L += ["", BAR, "STRUCTURES REPORTED REPEATEDLY", BAR]
        for r in a["repeat_submissions"]:
            L.append(f"  {r['structure']}  {r['reports']} reports")
        L.append("  " + a["interpretation"]["repeat_submissions"])

    L += ["", BAR, "ENVIRONMENTS", BAR]
    for e, k in a["environments"].items():
        L.append(f"  {e:44} {k}")
    L += ["", BAR]
    return "\n".join(L)
