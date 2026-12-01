#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Regenerate every cohort figure quoted in shipped source, and refuse one
the artefacts do not support.

Two questions are kept separate, because they fail separately:

  1. What do the artefacts say? Each figure is recomputed from
     bench/cohort.json, bench/false_positives.json and
     bench/density_vs_geometry.json, and written to bench/cohort_rates.json.

  2. Does shipped source quote those figures? Every `N of M released entries`
     and `N of M deposited entries` claim under the scanned source tree is
     resolved against the cohort its phrase names and checked against the
     values the recount emits. A figure the recount cannot produce is a
     refusal, not a warning, because these figures are the stated
     justification for which items block a deposition.

The two cohorts are of different sizes and the phrase decides which is
meant. `released entries` is the false-positive cohort of bench/cohort.json:
20 entries in each of 10 resolution-by-era cells, 200 in total, recorded as
files_examined in bench/false_positives.json with capped false. `deposited
entries` is the validation-report cohort of bench/density_vs_geometry.json,
220 entries. A denominator above its cohort's size cannot be a count of that
cohort and is refused.

Per-annotation counts are exact where bench/cohort_files is on disk and
lower bounds otherwise, and the record states which under `counts_are`.
With the cohort files present the metadata check is run over every entry
and every finding is counted. Without them the counts come from
bench/false_positives.json, which records one finding per check per entry,
so an entry lacking several annotations is attributed to the first of them
only. The count of entries carrying at least one actionable finding is then
still exact, the split of those entries across the individual annotations
is a lower bound, and the record carries both the attributed and the
unattributed totals. A figure quoted in source from the exact counts
therefore resolves only on a checkout that holds the cohort files.

Scope:

  - Currency. A figure correctly drawn from an artefact that has since been
    regenerated passes here. Only re-running that artefact's generator
    settles it; this script reads the artefacts and writes one file of its
    own.
  - Claims without a number. Only numeric claims in the two scanned forms
    are resolved.
  - Declared subsets. A denominator below the cohort size names a subset of
    it, and no committed artefact enumerates such a subset, so the figure
    is resolved against bench/subset_denominators.json. A declaration
    states what the subset is, where its figure came from, and which counts
    are quotable against it, and every declaration is printed in full on
    each run. A declared count is checked against its declaration and is
    not recomputed, and the output labels it DECLARED. A subset denominator
    that nothing declares is refused, because a figure compared against
    nothing is satisfied by any value, and lowering a denominator by one
    would otherwise remove a figure from this check.
  - Partitions. Whether a partition is complete, or sums to its
    denominator, is not checked. Quantified claims about beam source are
    refused outright, because no committed artefact records a beam source
    for any entry.

Usage:
  ./.venv/bin/python -I bench/recount_cohort_rates.py
  ./.venv/bin/python -I bench/recount_cohort_rates.py --source-dir <dir>
  ./.venv/bin/python -I bench/recount_cohort_rates.py --self-test
  ./.venv/bin/python -I bench/recount_cohort_rates.py --out <file>

Exit status: 0 every quoted figure resolves, 1 a figure is refused, 2 the
check could not run because an input is missing, which is not a pass.

ON NOTHING. The answer depends on whether a subset figure is quoted. With
no subset figure quoted anywhere, an absent bench/subset_denominators.json
is SILENT: there is nothing to resolve, and reporting it would fault a
correct checkout. With a subset figure quoted and that file absent, the run
exits 2, because the figure was compared against nothing and an uncompared
figure is not a passed one.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

COHORT = HERE / "cohort.json"
FALSE_POSITIVES = HERE / "false_positives.json"
DENSITY = HERE / "density_vs_geometry.json"
OUT = HERE / "cohort_rates.json"
# Subset denominators are declared in a tracked file and not in this source.
# A list of values held inside a checker diverges from the document it
# checks the first time the document is edited. This source holds the rule:
# a denominator below the cohort size is resolvable only where a committed
# declaration says what the subset is and where the figure came from. The
# values are read from the file.
SUBSETS = HERE / "subset_denominators.json"
SUBSET_FIELDS = ("cohort", "denominator", "criterion", "provenance")

# A figure in one of these forms is resolved against the named cohort. The
# phrase is load-bearing: the two cohorts are different sizes.
FIGURE = re.compile(
    r"(?:(?:at least|all)\s+)?"
    r"(?:(\d[\d,]*)\s+of\s+)?"
    r"(?:the\s+)?(\d[\d,]*)\s+(released|deposited)\s+(?:X-ray\s+)?entries")

# Beam source is not recorded in any committed artefact, so a count attached
# to a beam-source type cannot be regenerated from one. The phrases are
# listed rather than the vocabulary banned, so that an unquantified
# statement about a home source stays available.
BEAM_PHRASES = ("rotating anode", "sealed tube", "no source stated",
                "collected at a synchrotron")
BEAM_WINDOW = 40

# A count inside the justification for an annotation, tied to that
# annotation. The cohort phrase is not part of the pattern: a count written
# `7 of 200 deposited structures` is the same claim about the same cohort,
# and a pattern requiring the phrase would leave that figure in the document
# and out of this check. Inside a REQUIRED_ITEMS justification every
# `N of M` is therefore read as a count of the cohort. The reading is
# applied only there, because those strings exist to say how often an
# annotation is absent.
ITEM_COUNT = re.compile(
    r"(?:at least\s+)?(\d+)\s+of\s+(?:the\s+)?(\d+)")

# The clause is the text after a figure, up to this many characters and
# bounded by the next figure in the same string. The window is applied
# outside the pattern, because a greedy window inside it would consume the
# text the next match starts in: `16 of 200 ... lack it and 7 of 200 record
# it` would match once and the second count would not be classified.
CLAUSE_WINDOW = 90

# Which recount field a per-annotation figure counts is decided by the
# clause that follows it, from this list, and a clause matching nothing here
# is refused rather than skipped. One fixed phrase would tie the count to
# the right field and leave every other wording to be checked only against
# the union of the values the recount emits, where one annotation's count
# passes under another annotation's name. No phrase at all would compare a
# count of the entries an annotation does not apply to against the count of
# entries that lack it, which are different quantities in different fields.
# The clause is therefore classified. The phrase that starts earliest
# governs, so that `do not record it` is read as lacking rather than as
# recording, and an unmatched clause is quoted in its own refusal, so that
# the remedy is to name the field it means.
CLAUSE_FIELDS = (
    ("not applicable", "annotation_not_applicable"),
    ("does not apply", "annotation_not_applicable"),
    ("lack it", "entries_lacking_each_annotation"),
    ("lacks it", "entries_lacking_each_annotation"),
    ("do not record it", "entries_lacking_each_annotation"),
    ("do not state it", "entries_lacking_each_annotation"),
    ("do not carry it", "entries_lacking_each_annotation"),
    ("do not declare it", "entries_lacking_each_annotation"),
    ("record it", "applicable_and_recorded"),
    ("state it", "applicable_and_recorded"),
    ("carry it", "applicable_and_recorded"),
    ("declare it", "applicable_and_recorded"),
)


def clause_field(clause: str) -> tuple[str | None, str]:
    """(the recount field the clause names, why it is None when it is).

    The earliest match governs, and a tie goes to the longer phrase, so
    that `do not record it` is read as lacking rather than as recording:
    the shorter phrase sits inside the longer one's span and the longer one
    starts first.

    A second match for a different field, on a span that does not overlap
    the winner, is ambiguous and is refused by name. `carry it as not
    applicable` matches `carry it` for applicable_and_recorded and `not
    applicable` for annotation_not_applicable. Deciding between them by
    offset could compare a count against a field the sentence does not
    mean, and where two fields hold the same value for one annotation that
    comparison would pass.
    """
    hits = []
    for phrase, field in CLAUSE_FIELDS:
        at = clause.find(phrase)
        if at >= 0:
            hits.append((at, phrase, field))
    if not hits:
        return None, "names no recount field"
    hits.sort(key=lambda h: (h[0], -len(h[1])))
    at, phrase, field = hits[0]
    lo, hi = at, at + len(phrase)
    for at2, phrase2, field2 in hits[1:]:
        if field2 == field:
            continue
        if at2 >= hi or at2 + len(phrase2) <= lo:
            return None, (f"names two different recount fields, "
                          f"{phrase!r} ({field}) and {phrase2!r} ({field2}), "
                          f"so which one the count is of is not decidable "
                          f"from the wording")
    return field, ""


def load(path: pathlib.Path):
    """The artefact, or None. An absence is reported, never defaulted."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"  {path.name}: unreadable, {type(e).__name__}: {e}")
        return None


def load_subsets() -> dict:
    """The declared subset denominators, with every declaration's own faults.

    Returns {"present": bool, "by_key": {(cohort, denominator): record},
    "faults": [str]}. A declaration missing any of SUBSET_FIELDS, or carrying
    an empty one, is a fault and is not used: a declaration with no stated
    criterion or provenance would allow any figure with that denominator.
    A declaration that names an artefact is also checked against it: the
    file has to exist and hold the denominator as a value. `present` False
    means the file is absent, which is a fact about the checkout rather
    than a count of zero declarations, and the caller reports it as such.
    """
    if not SUBSETS.exists():
        return {"present": False, "by_key": {}, "faults": []}
    try:
        doc = json.loads(SUBSETS.read_text())
    except Exception as e:
        return {"present": True, "by_key": {},
                "faults": [f"{SUBSETS.name}: unreadable, "
                           f"{type(e).__name__}: {e}"]}
    by_key: dict = {}
    faults: list[str] = []
    for i, d in enumerate(doc.get("subsets") or []):
        where = f"{SUBSETS.name}[{i}]"
        bad = [f for f in SUBSET_FIELDS
               if not str((d or {}).get(f) or "").strip()]
        if bad:
            faults.append(f"{where}: declares no {', '.join(bad)}, so it "
                          f"allows any figure with that denominator and is "
                          f"not used")
            continue
        if d["cohort"] not in ("released", "deposited"):
            faults.append(f"{where}: cohort {d['cohort']!r} is neither "
                          f"released nor deposited")
            continue
        try:
            den = int(d["denominator"])
        except Exception:
            faults.append(f"{where}: denominator {d['denominator']!r} is not "
                          f"a whole number")
            continue
        counts = d.get("quotable_counts")
        if counts is not None and not all(isinstance(c, int) for c in counts):
            faults.append(f"{where}: quotable_counts is not a list of whole "
                          f"numbers")
            continue
        art = str(d.get("artefact") or "").strip()
        if art and not (ROOT / art).exists():
            faults.append(f"{where}: names artefact {art}, which is not in "
                          f"this checkout, so the declaration could not be "
                          f"checked against it")
            continue
        if art:
            try:
                blob = json.loads((ROOT / art).read_text())
            except Exception as e:
                faults.append(f"{where}: artefact {art} is unreadable, "
                              f"{type(e).__name__}: {e}")
                continue
            if den not in _ints(blob):
                faults.append(f"{where}: artefact {art} holds no value "
                              f"{den}, so it does not record this subset's "
                              f"size")
                continue
        key = (d["cohort"], den)
        if key in by_key:
            faults.append(f"{where}: a second declaration of {den} "
                          f"{d['cohort']} entries. One denominator, one "
                          f"declaration, or a figure resolves against "
                          f"whichever was read first")
            continue
        by_key[key] = {"criterion": d["criterion"],
                       "provenance": d["provenance"],
                       "artefact": art,
                       "quotable_counts": list(counts or []),
                       "used": 0}
    return {"present": True, "by_key": by_key, "faults": faults}


def _ints(blob) -> set:
    """Every whole number anywhere in a parsed JSON document."""
    out: set = set()
    stack = [blob]
    while stack:
        x = stack.pop()
        if isinstance(x, bool):
            continue
        if isinstance(x, int):
            out.add(x)
        elif isinstance(x, dict):
            stack.extend(x.keys())
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif isinstance(x, str) and x.isdigit():
            out.add(int(x))
    return out


# --------------------------------------------------------------------------
# 1. recount
# --------------------------------------------------------------------------

def cohort_size(cj: dict, fp: dict) -> tuple[int, list[str], list[str]]:
    """The false-positive cohort size, with every count that bears on it.

    Seven counts across the two artefacts carry it. They are compared
    rather than reduced to one, because a single derived figure cannot
    disagree with itself and so could not show that the cohort has changed.
    Returns (size, the counts when they disagree, notes); the size is 0
    when they disagree.
    """
    counts = {
        "cohort.json n_selected": cj.get("n_selected"),
        "cohort.json len(selected)": len(cj.get("selected") or []),
        "cohort.json sum of cell selections":
            sum(len(c.get("selected") or [])
                for c in (cj.get("cells") or {}).values()),
        "cohort.json per_cell x cells":
            (cj.get("per_cell") or 0) * len(cj.get("cells") or {}),
        "false_positives.json files_examined": fp.get("files_examined"),
        "false_positives.json files_available": fp.get("files_available"),
        "false_positives.json len(per_file)": len(fp.get("per_file") or {}),
    }
    distinct = sorted({v for v in counts.values() if v})
    notes = []
    if fp.get("capped"):
        notes.append(f"CAPPED at {fp.get('cap')}: files_examined is a lower "
                     f"bound on the population examined, not a total")
    disagree = ([f"{k} = {v}" for k, v in counts.items()]
                if len(distinct) != 1 else [])
    size = distinct[0] if len(distinct) == 1 else 0
    return size, disagree, notes


def exact_required_fields(cohort_dir: pathlib.Path) -> dict | None:
    """Per-annotation counts obtained by running the check over the cohort.

    The benchmark artefact records one finding per check per entry, so an
    entry lacking several annotations is attributed to one of them and every
    per-item count derived from it is a lower bound. Those bounds understate
    by up to a factor of four: the artefact gives 9 for crystallisation
    conditions where the check finds 16, and 3 for wavelength where it finds
    13. Running the check counts every finding, so these counts are exact.

    Returns None when the cohort files are not on disk, which is a fact about
    the checkout and not a count of zero.
    """
    if not cohort_dir.is_dir():
        return None
    models = sorted(q for q in cohort_dir.glob("*.cif")
                    if not q.name.endswith("-sf.cif"))
    if not models:
        return None
    import sys as _sys
    _sys.path.insert(0, str(HERE.parent))
    from depverdict import run as _run

    lacks: dict = {}
    not_applicable: dict = {}
    entries_actionable = 0
    findings = 0
    examined = 0
    for m in models:
        try:
            res = _run.run(str(m))
        except Exception:
            continue
        examined += 1
        hit = False
        for f in res["findings"]:
            if f["check"] != "metadata.required_fields":
                continue
            summary = f.get("summary") or ""
            if f["severity"] == "INFO":
                mm = re.search(r"not applicable to this experiment \(([^)]*)\)",
                               summary)
                if mm:
                    for label in mm.group(1).split(","):
                        label = label.strip()
                        if label:
                            not_applicable[label] = \
                                not_applicable.get(label, 0) + 1
                continue
            mm = re.match(r"(.+?) is not recorded", summary)
            if mm:
                lacks[mm.group(1)] = lacks.get(mm.group(1), 0) + 1
                findings += 1
                hit = True
        if hit:
            entries_actionable += 1
    applicable = {k: examined - v for k, v in lacks.items()}
    return {"counts_are": "EXACT",
            "method": "the check run over every one of the cohort entries",
            "denominator": examined,
            "entries_examined": examined,
            "entries_lacking_at_least_one": entries_actionable,
            "actionable_findings_recorded": findings,
            "entries_lacking_each_annotation": lacks,
            "annotation_not_applicable": not_applicable,
            "applicable_and_recorded": applicable}


def recount_required_fields(fp: dict) -> dict:
    """Per-annotation counts from the recorded findings, with their coverage.

    `per_file` holds one finding per check per entry, so an entry lacking
    several annotations names the first of them. The per-annotation split is
    therefore a lower bound and the unattributed remainder is reported
    beside it.
    """
    lacks: dict[str, int] = {}
    not_applicable: dict[str, int] = {}
    entries_all_present = 0
    entries_actionable = 0
    for hits in (fp.get("per_file") or {}).values():
        for h in hits:
            if h.get("check") != "metadata.required_fields":
                continue
            summary = h.get("summary") or ""
            if h.get("severity") == "INFO":
                entries_all_present += 1
                m = re.search(r"not applicable to this experiment \(([^)]*)\)",
                              summary)
                if m:
                    for label in m.group(1).split(","):
                        label = label.strip()
                        if label:
                            not_applicable[label] = \
                                not_applicable.get(label, 0) + 1
            else:
                entries_actionable += 1
                m = re.match(r"(.+?) is not recorded", summary)
                if m:
                    lacks[m.group(1)] = lacks.get(m.group(1), 0) + 1

    sev = (fp.get("severities") or {}).get("metadata.required_fields") or {}
    actionable_findings = sum(v for k, v in sev.items()
                              if k in (fp.get("actionable_severities") or
                                       ["BLOCKER", "REQUIRED", "WARNING"]))
    attributed = sum(lacks.values())
    return {
        "denominator": (fp.get("could_run")
                        or {}).get("metadata.required_fields"),
        "entries_with_every_applicable_annotation": entries_all_present,
        "entries_lacking_at_least_one": entries_actionable,
        "actionable_findings_recorded": actionable_findings,
        "actionable_findings_attributed_to_an_annotation": attributed,
        "actionable_findings_not_attributed":
            actionable_findings - attributed,
        "entries_lacking_each_annotation": lacks,
        "annotation_not_applicable": not_applicable,
        "why_lower_bound":
            "per_file records one finding per check per entry, so an entry "
            "lacking several annotations is attributed to the first of them "
            "only. The attributed and unattributed totals are both above.",
        "applicable_and_recorded": {
            label: entries_all_present - n
            for label, n in not_applicable.items()},
    }


def recount_checks(fp: dict) -> dict:
    """Per-check denominators and rates, each against the entries that
    check ran on."""
    out = {}
    could = fp.get("could_run") or {}
    for name in fp.get("checks_run") or []:
        den = could.get(name, 0)
        act = (fp.get("actionable") or {}).get(name, 0)
        out[name] = {
            "could_run": den,
            "not_run": (fp.get("not_run") or {}).get(name, 0),
            "entries_with_any_finding": (fp.get("fired") or {}).get(name, 0),
            "entries_with_an_actionable_finding": act,
            "actionable_rate": (act / den) if den else None,
            "severities": (fp.get("severities") or {}).get(name, {}),
        }
    return out


def recount_density(dvg: dict) -> dict:
    """The validation-report cohort: a different cohort, a different
    denominator."""
    by_flag = dvg.get("by_flag") or {}
    return {
        "denominator": dvg.get("entries"),
        "flagged_residues": dvg.get("flagged"),
        "flagged_residues_in_poor_density": dvg.get("poor"),
        "poor_fraction_of_flagged": dvg.get("rate"),
        "by_flag": {k: {"poor": v[0], "flagged": v[1],
                        "poor_fraction": (v[0] / v[1]) if v[1] else None}
                    for k, v in by_flag.items()},
    }


def emitted_values(rates: dict) -> dict[str, set[int]]:
    """Every integer the recount emits as a count of a cohort, per cohort.

    A figure quoted against a cohort's full denominator must be one of
    these. The set is built from the artefacts rather than listed here, so a
    new figure has to come through the recount to be quotable.
    """
    rel: set[int] = {0}
    rf = rates["released"]["metadata_required_fields"]
    for d in (rf["entries_lacking_each_annotation"],
              rf["annotation_not_applicable"],
              rf["applicable_and_recorded"]):
        rel |= set(d.values())
    for k in ("entries_with_every_applicable_annotation",
              "entries_lacking_at_least_one",
              "actionable_findings_recorded",
              "actionable_findings_attributed_to_an_annotation",
              "actionable_findings_not_attributed", "denominator"):
        if isinstance(rf.get(k), int):
            rel.add(rf[k])
    for c in rates["released"]["per_check"].values():
        for k in ("could_run", "not_run", "entries_with_any_finding",
                  "entries_with_an_actionable_finding"):
            rel.add(c[k])
    dep: set[int] = {0}
    d = rates["deposited"]
    for k in ("denominator", "flagged_residues",
              "flagged_residues_in_poor_density"):
        if isinstance(d.get(k), int):
            dep.add(d[k])
    for v in (d.get("by_flag") or {}).values():
        dep |= {v["poor"], v["flagged"]}
    return {"released": rel, "deposited": dep}


# --------------------------------------------------------------------------
# 2. source check
# --------------------------------------------------------------------------

def normalise(text: str) -> tuple[str, list[int]]:
    """Comment markers stripped and whitespace collapsed, with a line
    number per character.

    A figure in source is split across lines by the comment and string
    wrapping, so a pattern anchored on the raw text cannot see it. The line
    map is kept so a refusal still names a line.

    Adjacent string literals are joined as the interpreter joins them. A
    phrase wrapped across two literals has a closing quote and an opening
    quote in the middle of it, and with those kept a quantified claim that
    spans a line break would not match the pattern.
    """
    buf: list[str] = []
    lines: list[int] = []
    for n, raw in enumerate(text.splitlines(), start=1):
        s = re.sub(r"^\s*#\s?", "", raw)
        s = re.sub(r'^\s*(?:"""|\'\'\')', " ", s)
        s = s.strip()
        if not s:
            continue
        if buf:
            buf.append(" ")
            lines.append(n)
        for ch in s:
            buf.append(ch)
            lines.append(n)
    out: list[str] = []
    out_lines: list[int] = []
    i = 0
    while i < len(buf):
        if buf[i] in "\"'":
            j = i + 1
            while j < len(buf) and buf[j] == " ":
                j += 1
            if j < len(buf) and buf[j] == buf[i]:
                i = j + 1
                continue
        out.append(buf[i])
        out_lines.append(lines[i])
        i += 1
    return "".join(out), out_lines


def item_claims(path: pathlib.Path) -> dict[str, list[tuple]]:
    """label -> [(count, denominator, recount field, the clause, why the
    field is None when it is)] from REQUIRED_ITEMS in a file.

    Read through the syntax tree rather than by matching the text, so a
    count is tied to the annotation whose severity it justifies and a swap
    between two annotations cannot pass.
    """
    out: dict[str, list[tuple]] = {}
    try:
        tree = ast.parse(path.read_text())
    except Exception:
        return out
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "REQUIRED_ITEMS"
                   for t in node.targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        for key, val in zip(node.value.keys, node.value.values):
            if not (isinstance(key, ast.Constant)
                    and isinstance(val, ast.Dict)):
                continue
            for k2, v2 in zip(val.keys, val.values):
                if not (isinstance(k2, ast.Constant) and k2.value == "why"):
                    continue
                if not (isinstance(v2, ast.Constant)
                        and isinstance(v2.value, str)):
                    continue
                ms = list(ITEM_COUNT.finditer(v2.value))
                for i, m in enumerate(ms):
                    stop = (ms[i + 1].start() if i + 1 < len(ms)
                            else len(v2.value))
                    clause = " ".join(
                        v2.value[m.end():
                                 min(m.end() + CLAUSE_WINDOW, stop)].split())
                    field, why = clause_field(clause)
                    out.setdefault(key.value, []).append(
                        (int(m.group(1)), int(m.group(2)), field, clause,
                         why))
    return out


def scan(source_dir: pathlib.Path, sizes: dict[str, int],
         emitted: dict[str, set[int]], subsets: dict) -> dict:
    """Resolve every quoted cohort figure under `source_dir` against the
    recount."""
    files = sorted(p for p in source_dir.rglob("*.py")
                   if "__pycache__" not in p.parts)
    refusals: list[str] = []
    verified: list[str] = []
    declared: list[str] = []
    unresolvable: list[str] = []
    for p in files:
        rel = (p.relative_to(source_dir.parent)
               if source_dir.parent in p.parents else p)
        text, lines = normalise(p.read_text())
        for m in FIGURE.finditer(text):
            n = int(m.group(1).replace(",", "")) if m.group(1) else None
            den = int(m.group(2).replace(",", ""))
            word = m.group(3)
            ln = lines[m.start(2)] if m.start(2) < len(lines) else 0
            where = f"{rel}:{ln}"
            size = sizes.get(word)
            quoted = m.group(0).strip()
            if not size:
                refusals.append(f"{where}: no artefact gives the size of the "
                                f"'{word} entries' cohort, so '{quoted}' "
                                f"cannot be resolved")
                continue
            if den > size:
                refusals.append(
                    f"{where}: '{quoted}' quotes a denominator of {den} "
                    f"against a {word} cohort of {size}")
                continue
            if n is not None and n > den:
                refusals.append(f"{where}: '{quoted}' counts {n} of {den}")
                continue
            if den < size:
                # A subset denominator. No committed artefact enumerates
                # a subset, so the figure is resolved against the
                # declarations rather than reported as unchecked: a figure
                # compared against nothing is satisfied by any value, and a
                # denominator one below the cohort size is already a
                # subset of it.
                if not subsets["present"]:
                    unresolvable.append(
                        f"{where}: '{quoted}' names a subset of the {word} "
                        f"cohort of {size}, and {SUBSETS.name} is not in "
                        f"this checkout, so it was compared against nothing")
                    continue
                dec = subsets["by_key"].get((word, den))
                if dec is None:
                    refusals.append(
                        f"{where}: '{quoted}' names a subset of the {word} "
                        f"cohort of {size}, and no subset is declared in "
                        f"{SUBSETS.name} with that denominator")
                    continue
                dec["used"] += 1
                if n is None:
                    declared.append(
                        f"{where}: denominator {den} = declared {word} "
                        f"subset ({dec['criterion'][:60]})")
                elif n in dec["quotable_counts"]:
                    declared.append(
                        f"{where}: {n} of {den} is a count the declared "
                        f"{word} subset lists")
                else:
                    refusals.append(
                        f"{where}: '{quoted}' quotes {n}, which the declared "
                        f"subset of {den} {word} entries does not list as a "
                        f"quotable count "
                        f"({dec['quotable_counts'] or 'it lists none'})")
                continue
            if n is None:
                verified.append(f"{where}: denominator {den} = {word} cohort")
                continue
            if n in emitted[word]:
                verified.append(f"{where}: {n} of {den} is emitted by "
                                f"the recount")
            else:
                refusals.append(
                    f"{where}: '{quoted}' quotes {n}, which the recount does "
                    f"not emit for the {word} cohort")
        for phrase in BEAM_PHRASES:
            for m in re.finditer(re.escape(phrase), text):
                lo = max(0, m.start() - BEAM_WINDOW)
                hi = min(len(text), m.end() + BEAM_WINDOW)
                if any(ch.isdigit() for ch in text[lo:hi]):
                    ln = lines[m.start()] if m.start() < len(lines) else 0
                    refusals.append(
                        f"{rel}:{ln}: '{phrase}' carries a count, and no "
                        f"committed artefact records a beam source for any "
                        f"entry, so the figure cannot be regenerated")
    return {"files_scanned": len(files), "refusals": refusals,
            "verified": verified, "declared": declared,
            "unresolvable": unresolvable}


def check_item_counts(source_dir: pathlib.Path,
                      rates: dict) -> tuple[list[str], int]:
    """Each annotation's quoted count against the recount field that clause
    names, for that annotation. Returns (refusals, figures checked, figures
    skipped as not being counts of the cohort)."""
    rf = rates["released"]["metadata_required_fields"]
    den = rf["denominator"]
    refusals = []
    checked = 0
    skipped = []
    for p in sorted(source_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        for label, claims in item_claims(p).items():
            for n, d, field, clause, why in claims:
                if field is None and d != den:
                    # Not a count of the cohort: its denominator is not the
                    # cohort's and its wording names no recount field, so it
                    # is a number such as `any 1 of 3 tags`. It is skipped
                    # and listed in the output. A figure quoted against a
                    # cohort noun is still resolved by scan(), and refusing
                    # this one would fault correct prose.
                    skipped.append(f"{p.name}: '{label}' {n} of {d}, which "
                                   f"{why} and whose denominator is not the "
                                   f"cohort's {den}")
                    continue
                checked += 1
                if field is None:
                    refusals.append(
                        f"{p.name}: '{label}' quotes {n} of {d}, the cohort "
                        f"denominator, in a form this check cannot tie to a "
                        f"recount field, so the figure would go unchecked: "
                        f"it {why}: ...{clause[:60]!r}")
                    continue
                want = (rf.get(field) or {}).get(label)
                if want is None:
                    refusals.append(
                        f"{p.name}: '{label}' quotes {n} of {d}, and the "
                        f"recount's {field} has no entry for that annotation")
                elif (n, d) != (want, den):
                    refusals.append(
                        f"{p.name}: '{label}' quotes {n} of {d} against "
                        f"{field}, the recount gives {want} of {den}")
    return refusals, checked, skipped


# --------------------------------------------------------------------------
# 3. control
# --------------------------------------------------------------------------

# (name, substitution applied to a copy of the source, the substring the
# refusal must name). Every case has to be refused.
MUTATIONS = [
    ("a denominator above the cohort size",
     lambda s: s.replace("of 200 released entries",
                         "of 220 released entries"),
     "against a released cohort of 200"),
    ("a count the recount does not emit",
     lambda s: s.replace("16 of 200 released ",
                         "15 of 200 released "),
     "does not emit"),
    ("a count moved to the wrong annotation, both counts being ones the "
     "recount does emit",
     lambda s: s.replace("16 of 200 released ",
                         "7 of 200 released "),
     "the recount gives"),
    ("a quantified beam-source partition",
     lambda s: s.replace(
         "HOW MANY ENTRIES FALL IN EACH IS NOT STATED HERE, ",
         "158 were collected at a synchrotron and 30 on a rotating anode. "),
     "beam source"),
    # A subset denominator that nothing declares. Lowering a denominator by
    # one makes the count a count of a subset, which would otherwise be
    # compared against nothing.
    ("a denominator one below the cohort size, which removes the figure "
     "from every other check here",
     lambda s: s.replace("3 of 200 released entries",
                         "2 of 199 released entries"),
     # Either refusal satisfies this case, the undeclared denominator or
     # the unlisted count, so it still holds where a subset of that size is
     # declared.
     "199 released entries"),
    ("a count against a DECLARED subset that the declaration does not list",
     lambda s: s.replace("3,167 waters in 13 deposited entries",
                         "3,167 waters in 9 of 13 deposited entries"),
     "does not list as a quotable count"),
    # The per-annotation binding, both ways: a count moved under another
    # annotation's name in a reworded sentence, and a clause this check
    # cannot tie to a field at all.
    ("a count moved to the wrong annotation AND the sentence reworded",
     lambda s: s.replace("16 of 200 released ", "7 of 200 released ")
                .replace("entries lack it", "entries do not record it"),
     "the recount gives"),
    ("a per-annotation count in a clause that names no recount field",
     lambda s: s.replace("entries lack it", "entries are involved"),
     "cannot tie to a recount field"),
    ("a per-annotation count whose sentence drops the cohort phrase, so no "
     "pattern anchored on those words can see it",
     lambda s: s.replace("16 of 200 released ", "7 of 200 deposited ")
                .replace("entries lack it", "structures lack it"),
     "the recount gives"),
]


def self_test(source_dir: pathlib.Path, rates: dict, sizes: dict,
              emitted: dict, subsets: dict) -> int:
    """Mutate a copy of the source and require each mutation to be refused.

    Each case in MUTATIONS is a figure the artefacts do not support, so the
    check has to refuse it. A case that is not refused, or whose
    substitution changes nothing in the source, is counted as a failure.
    """
    bad = 0
    ran = 0
    for name, mutate, expect in MUTATIONS:
        with tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / source_dir.name
            shutil.copytree(source_dir, dst,
                            ignore=shutil.ignore_patterns("__pycache__"))
            touched = 0
            for p in dst.rglob("*.py"):
                s = p.read_text()
                m = mutate(s)
                if m != s:
                    p.write_text(m)
                    touched += 1
            if not touched:
                print(f"  NOT RUN  {name}: the mutation changed nothing, so "
                      f"nothing was controlled")
                bad += 1
                continue
            ran += 1
            r = scan(dst, sizes, emitted, subsets)
            r["refusals"] += check_item_counts(dst, rates)[0]
            r["refusals"] += [f"{SUBSETS.name}: {f}"
                              for f in subsets["faults"]]
            hit = [x for x in r["refusals"] if expect in x]
            if hit:
                print(f"  REFUSED  {name}")
                print(f"           {hit[0]}")
            else:
                print(f"  PASSED   {name}: NOT REFUSED, so the check does "
                      f"not cover it")
                bad += 1
    print(f"\n  {ran} of {len(MUTATIONS)} mutations applied, "
          f"{bad} not refused")
    return 1 if bad else 0


def _required_fields_best(fp: dict) -> dict:
    """Exact counts where the cohort is on disk, lower bounds otherwise.

    Which of the two produced a figure is recorded in the result, because a
    lower bound and an exact count are different claims and a consumer that
    cannot tell them apart will quote one as the other.
    """
    bound = recount_required_fields(fp)
    exact = exact_required_fields(HERE / "cohort_files")
    if not exact:
        bound["counts_are"] = "LOWER BOUNDS"
        bound["method"] = ("the benchmark artefact, which records one finding "
                           "per check per entry")
        bound["why_not_exact"] = (
            "bench/cohort_files is not on disk, so the check could not be "
            "run over the cohort. An entry lacking several annotations is "
            "attributed in the artefact to one of them, so these understate: "
            "measured against the cohort they understate by up to a factor "
            "of four.")
        return bound
    for k, v in bound.items():
        exact.setdefault(k, v)
    exact["lower_bounds_from_the_artefact"] = \
        bound.get("entries_lacking_each_annotation")
    return exact


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=str(ROOT / "depverdict"),
                    help="the source tree whose quoted figures are checked")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--self-test", action="store_true",
                    help="require the check to refuse figures the artefacts "
                         "do not support")
    a = ap.parse_args()

    cj, fp, dvg = load(COHORT), load(FALSE_POSITIVES), load(DENSITY)
    missing = [p.name for p, d in ((COHORT, cj), (FALSE_POSITIVES, fp),
                                   (DENSITY, dvg)) if d is None]
    if missing:
        print("missing artefact(s): " + ", ".join(missing))
        print("NOT A PASS: nothing was recomputed, so nothing was "
              "established.")
        return 2

    subsets = load_subsets()
    size, disagree, notes = cohort_size(cj, fp)
    if disagree:
        print("the artefacts disagree on the cohort size:")
        for d in disagree:
            print(f"  {d}")
        print("NOT A PASS: the denominator is not established.")
        return 2

    rates = {
        "inputs": {"cohort": str(COHORT.relative_to(ROOT)),
                   "false_positives": str(FALSE_POSITIVES.relative_to(ROOT)),
                   "density_vs_geometry": str(DENSITY.relative_to(ROOT))},
        "released": {
            "what": "the false-positive cohort: released X-ray entries, "
                    "20 in each of 10 resolution-by-era cells",
            "denominator": size,
            "capped": bool(fp.get("capped")),
            "notes": notes,
            "metadata_required_fields": _required_fields_best(fp),
            "per_check": recount_checks(fp),
        },
        "deposited": recount_density(dvg),
    }
    rates["deposited"]["what"] = ("the validation-report cohort: deposited "
                                 "entries with a wwPDB validation report")
    sizes = {"released": size, "deposited": rates["deposited"]["denominator"]}
    emitted = emitted_values(rates)
    rates["quotable_values"] = {k: sorted(v) for k, v in emitted.items()}
    pathlib.Path(a.out).write_text(json.dumps(rates, indent=1))

    rf = rates["released"]["metadata_required_fields"]
    print(f"artefacts      : {', '.join(rates['inputs'].values())}")
    print(f"released cohort: {size} entries"
          + ("   CAPPED, so every figure is a LOWER BOUND"
             if rates["released"]["capped"] else ""))
    print(f"deposited cohort: {sizes['deposited']} entries   (a DIFFERENT "
          f"cohort with a DIFFERENT denominator)")
    print(f"written        : {a.out}")
    print()
    print(f"metadata.required_fields ran on {rf['denominator']} of {size}")
    print(f"  entries with every applicable annotation : "
          f"{rf['entries_with_every_applicable_annotation']}")
    print(f"  entries lacking at least one             : "
          f"{rf['entries_lacking_at_least_one']}")
    print(f"  actionable findings recorded             : "
          f"{rf['actionable_findings_recorded']}  "
          f"({rf['actionable_findings_attributed_to_an_annotation']} "
          f"attributed to an annotation, "
          f"{rf['actionable_findings_not_attributed']} not attributed)")
    print("  entries lacking each annotation, LOWER BOUND "
          "(one finding per entry is recorded):")
    lacking = rf["entries_lacking_each_annotation"]
    for label, n in sorted(lacking.items(), key=lambda kv: -kv[1]):
        print(f"    {label:28} >= {n:3} of {size}")
    print("  annotation not applicable to the experiment, LOWER BOUND:")
    for label, n in sorted(rf["annotation_not_applicable"].items(),
                           key=lambda kv: -kv[1]):
        print(f"    {label:28} >= {n:3} of {size}")
    print("  BEAM SOURCE: not recorded in any committed artefact. No "
          "partition of the cohort by beam source is regenerable.")
    print()

    if subsets["present"]:
        print(f"subset declarations in {SUBSETS.name}: "
              f"{len(subsets['by_key'])} usable, "
              f"{len(subsets['faults'])} refused")
        for (w, d), dec in sorted(subsets["by_key"].items()):
            src = dec["artefact"] or "NOT COMMITTED: " + dec["provenance"]
            print(f"  {d} {w} entries: {dec['criterion']}")
            print(f"    provenance: {src}")
            print(f"    quotable counts: "
                  f"{dec['quotable_counts'] or 'none declared'}")
    else:
        print(f"subset declarations: {SUBSETS.name} is not in this checkout. "
              f"A subset figure can only be reported, not resolved.")
    print()

    control = 0
    if a.self_test:
        # The control works on a copy of the declarations. It plants
        # figures against the declared denominators and `used` is counted
        # on the record, so a shared copy would mark a declaration the real
        # source never quotes as used and suppress the NOT USED line below.
        subsets_for_control = {
            "present": subsets["present"], "faults": list(subsets["faults"]),
            "by_key": {k: dict(v) for k, v in subsets["by_key"].items()}}
        print("CONTROL: every case below must be REFUSED.")
        control = self_test(pathlib.Path(a.source_dir), rates, sizes, emitted,
                            subsets_for_control)
        print()

    src = pathlib.Path(a.source_dir)
    if not src.is_dir():
        print(f"no such source directory: {src}")
        print("NOT A PASS: no source was checked.")
        return 2
    r = scan(src, sizes, emitted, subsets)
    item_refusals, items_checked, items_skipped = check_item_counts(
        src, rates)
    r["refusals"] += item_refusals
    r["refusals"] += [f"{SUBSETS.name}: {f}" for f in subsets["faults"]]
    print(f"SOURCE CHECK of {src}: {r['files_scanned']} source files scanned")
    for line in r["verified"]:
        print(f"  ok        {line}")
    for line in r["declared"]:
        print(f"  DECLARED  {line}")
    for line in r["unresolvable"]:
        print(f"  NOT A PASS {line}")
    for line in r["refusals"]:
        print(f"  REFUSED   {line}")
    print()
    print(f"  {len(r['verified'])} figures resolved against the artefacts, "
          f"{len(r['declared'])} resolved against a declaration, "
          f"{len(r['unresolvable'])} compared against nothing, "
          f"{len(r['refusals'])} refused.")
    print(f"  {items_checked} per-annotation figures tied to the recount "
          f"field their own clause names.")
    for line in items_skipped:
        print(f"  not a cohort count, so not tied here: {line}")
    unused = [(w, d) for (w, d), dec in subsets["by_key"].items()
              if not dec["used"]]
    for w, d in sorted(unused):
        print(f"  NOT USED  the declaration of {d} {w} entries matched no "
              f"figure in {src.name}, so it is allowing nothing here and "
              f"would allow any figure with that denominator")
    if not r["files_scanned"]:
        print("NOT A PASS: no source file was scanned, so no figure was "
              "checked.")
        return 2
    if not (r["verified"] or r["declared"] or r["unresolvable"]
            or r["refusals"]):
        print("SILENT: the source quotes no cohort figure in either scanned "
              "form. Nothing contradicts the artefacts and nothing was "
              "confirmed.")
    print("  NOT CHECKED HERE: whether a correctly cited figure is still "
          "current, prose claims carrying no number, and any figure "
          "measured outside the three artefacts above. A DECLARED figure is "
          "checked against its declaration and is NOT recomputed, which is "
          "the weaker of the two standards above.")
    if not a.self_test:
        print("  THE CONTROL DID NOT RUN. Pass --self-test and this check "
              "also plants figures the artefacts do not support and requires "
              "each one to be refused.")
    if r["refusals"] or control:
        return 1
    return 2 if r["unresolvable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
