#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the dictionary's reported currency, and for reporting it.

A verdict that a component is absent from the Chemical Component Dictionary
rests entirely on which copy was read. A bundled snapshot can lag the
archive, and a component released after it was built is then reported as
absent, so the copy in use and its age are stated in the output a person
reads, which is `--doctor` without `--json`.

The age is read from the file's content, as the newest
`_chem_comp.pdbx_modified_date` in it, and never from the modification
time: copying or unpacking a file resets the mtime, so a stale dictionary
presents as new. The bound is one-directional, and these controls pin that
direction as well as the number.

The currency warning is tested on a machine holding exactly one dictionary,
because that is the ordinary configuration and a warning that compares two
local copies cannot fire there: with a single candidate the chosen copy is
the fullest by construction. These controls hold `_CCD_CANDIDATES` to one
entry to reproduce that machine, and they include the case where the warning
stays silent, which distinguishes it from a warning that fires on every
copy.

Run: ./.venv/bin/python -I tests/test_ccd_currency.py
"""
from __future__ import annotations

import datetime
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.ligand import ccd as ccdmod                      # noqa: E402
from depverdict.ligand.ccd import _scan_dictionary, build_date   # noqa: E402


def write_dict(path: pathlib.Path, comps: list, pad_to: int = 0) -> None:
    """comps: list of (code, modified_date_or_None). Minimal but real shape.

    `pad_to` pads the file with comment lines up to a byte size, because
    `ccd_candidates` ignores any file under 1 MB as too small to be a
    dictionary. Each padded fixture is given a different size by its caller:
    the content scan is cached under (size, mtime), so two fixtures of equal
    size written in the same second would share a cache entry and one would be
    reported with the other's date.
    """
    out = []
    for code, date in comps:
        out.append(f"data_{code}")
        out.append("#")
        out.append(f"_chem_comp.id                                    {code}")
        if date is not None:
            out.append("_chem_comp.pdbx_modified_date                    "
                       f"{date}")
        out.append("#")
    txt = "\n".join(out) + "\n"
    if len(txt) < pad_to:
        filler = "# padding to a plausible dictionary size\n"
        txt += filler * ((pad_to - len(txt)) // len(filler) + 1)
    path.write_text(txt)


def available_with(copies: list, chosen: pathlib.Path,
                   cache: pathlib.Path) -> dict:
    """`available()` on a machine whose only dictionaries are `copies`.

    The candidate list is held to the paths given, so "one copy on this
    machine" is reproducible on a machine that happens to have several. The
    cache directory is private to each call for the reason in `write_dict`.
    """
    saved_cands = ccdmod._CCD_CANDIDATES
    saved_env = {k: os.environ.get(k) for k in
                 ("DEPVERDICT_CCD", "XDG_CACHE_HOME", "HOME", "CCP4",
                  "CLIBD_MON")}
    try:
        # `{DEPVERDICT_CCD}` has to be in the candidate list for an explicit
        # choice to win, since that is the entry the selection recognises as
        # explicit. Repeated paths collapse, so passing the chosen copy in
        # `copies` as well still describes one dictionary.
        ccdmod._CCD_CANDIDATES = ("{DEPVERDICT_CCD}",) + tuple(
            str(p) for p in copies)
        os.environ["DEPVERDICT_CCD"] = str(chosen)
        os.environ["XDG_CACHE_HOME"] = str(cache)
        for k in ("CCP4", "CLIBD_MON"):
            os.environ.pop(k, None)
        ccdmod._SHARED = None
        return ccdmod.available()
    finally:
        ccdmod._CCD_CANDIDATES = saved_cands
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        ccdmod._SHARED = None


def main() -> int:
    fails, checks, skipped = [], 0, []

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    def skip(name, why):
        """Not run is not passed, and it is counted separately."""
        print(f"  SKIP  {name}")
        skipped.append(f"{name}: {why}")

    today = datetime.date.today().isoformat()

    saved_cache = os.environ.get("XDG_CACHE_HOME")
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        # The content scan is cached on disk. The fixtures get a private cache
        # so a fixture entry cannot be served to the real dictionary or the
        # reverse, and so this run leaves nothing behind.
        os.environ["XDG_CACHE_HOME"] = str(d / "cache")

        # 1. The newest date wins, and it is not the last one in the file.
        f = d / "a.cif"
        write_dict(f, [("AAA", "2020-01-01"), ("BBB", "2026-10-02"),
                       ("CCC", "2011-05-09")])
        s = _scan_dictionary(f)
        check("the NEWEST revision is reported, not the last one read",
              s["newest_revision"] == "2026-10-02",
              f"got {s['newest_revision']!r}")
        check("and the component count is the number of data_ blocks",
              s["components"] == 3, f"got {s['components']}")

        # 2. A dictionary carrying no dates must say so rather than
        #    inventing one or silently reporting a zero that reads as old.
        f = d / "undated.cif"
        write_dict(f, [("AAA", None), ("BBB", None)])
        s = _scan_dictionary(f)
        check("a dictionary with no revision dates reports an empty date, "
              "not a fabricated one",
              s["newest_revision"] == "" and s["components"] == 2,
              f"got {s!r}")

        # 3. A non-ISO date must not win a lexicographic comparison:
        #    '99/12/31' sorts above any ISO date and would otherwise be
        #    reported as the newest revision.
        f = d / "junk.cif"
        write_dict(f, [("AAA", "2015-03-04"), ("BBB", "99/12/31"),
                       ("CCC", "not-a-date")])
        s = _scan_dictionary(f)
        check("a non-ISO date is ignored rather than sorting above real ones",
              s["newest_revision"] == "2015-03-04",
              f"got {s['newest_revision']!r}")

        # 4. The date is not the mtime. A file with old content that is
        #    touched now still reports its content date.
        f = d / "touched.cif"
        write_dict(f, [("AAA", "2019-07-07")])
        os.utime(f, (time.time(), time.time()))
        s = _scan_dictionary(f)
        check("a file touched now still reports its CONTENT date",
              s["newest_revision"] == "2019-07-07",
              f"got {s['newest_revision']!r}")

        # ---- the date a verdict quotes, and where it came from ------------
        # A caller writing "built <date>" beside a BLOCKER has to be handed
        # the content date and a label for it. `build_date` is that single
        # source, so these controls pin the value and the provenance field.

        # 5. Content beats mtime, and the negative control is the mtime value
        #    itself: an implementation reading the filesystem returns
        #    2026-05-09 here. The pair is that of an installed dictionary
        #    copy (content 2026-04-03, modification time 2026-05-09).
        f = d / "pair.cif"
        write_dict(f, [("AAA", "2026-04-03")])
        stamp = time.mktime(time.strptime("2026-05-09", "%Y-%m-%d"))
        os.utime(f, (stamp, stamp))
        bd = build_date(f)
        check("build_date returns the CONTENT date, not the modification "
              "time",
              bd["date"] == "2026-04-03", f"got {bd['date']!r}")
        check("and it is not the modification time, which is the value an "
              "mtime implementation returns here",
              bd["date"] != "2026-05-09", f"got {bd['date']!r}")
        check("the source of the date is named as the component revision",
              bd["source"] == "newest_component_revision"
              and bd["is_fallback"] is False, f"got {bd!r}")
        check("the age is computed from that date",
              bd["days_old"] == (datetime.date.today()
                                 - datetime.date(2026, 4, 3)).days,
              f"got {bd['days_old']!r}")
        check("the quotable text states the limit, that the date bounds the "
              "age and does not establish completeness",
              "does not establish" in bd["text"]
              and "no older than" in bd["text"], bd["text"])

        # 6. The fallback is labelled in the returned value, so that a
        #    caller quoting only `text` still quotes the label.
        f = d / "nodate.cif"
        write_dict(f, [("AAA", None)])
        os.utime(f, (stamp, stamp))
        bd = build_date(f)
        check("with no content date the filesystem time is used",
              bd["date"] == "2026-05-09", f"got {bd['date']!r}")
        check("and it is flagged as a fallback in the structured value",
              bd["source"] == "file_mtime" and bd["is_fallback"] is True,
              f"got {bd!r}")
        check("and the fallback is labelled inside the quotable text itself",
              "FILESYSTEM MODIFICATION TIME" in bd["text"]
              and "UNESTABLISHED" in bd["text"], bd["text"])

        # 7. A file that cannot be read reports no date rather than a date.
        bd = build_date(d / "does_not_exist.cif")
        check("an unreadable copy reports its currency as unavailable, not "
              "as a date",
              bd["date"] == "" and bd["source"] == "unavailable"
              and bd["days_old"] is None, f"got {bd!r}")

        # ---- the warning on a machine holding one dictionary -------------
        # The copy's own age is the only quantity measurable from one file,
        # and these are the controls that fail against a warning gated on a
        # second copy being present.

        # 8. One copy, old content. The warning must fire.
        f = d / "solo_old.cif"
        write_dict(f, [("AAA", "2019-03-11")], pad_to=1_200_000)
        a = available_with([f], f, d / "c8")
        w = a.get("ccd_staleness_warning", "")
        check("ONE old copy on the machine still raises the currency "
              "warning",
              bool(w), "no ccd_staleness_warning with a single stale copy")
        check("the warning states the date it is based on",
              "2019-03-11" in w, w)
        check("the warning names the verdict at risk, which is a BLOCKER",
              "BLOCKER" in w, w)
        check("the warning says the date is a bound and not proof that a "
              "code exists",
              "not proof that any particular code" in w, w)
        check("the warning states the component count it is reporting on",
              str(a["ccd_components"]) in w, w)

        # 9. The negative control for the warning. One copy, content dated
        #    today: the warning stays silent, which distinguishes it from
        #    a sentence printed for every copy.
        f = d / "solo_fresh.cif"
        write_dict(f, [("AAA", today)], pad_to=1_300_000)
        a = available_with([f], f, d / "c9")
        check("a current single copy raises NO currency warning",
              "ccd_staleness_warning" not in a,
              f"got {a.get('ccd_staleness_warning')!r}")
        bd = a.get("ccd_build_date") or {}
        check("and its currency is still reported as a structured value",
              bd.get("date") == today
              and bd.get("source") == "newest_component_revision",
              f"got {a.get('ccd_build_date')!r}")

        # 10. An age that could not be read is not a young age. A copy with
        #     no content date and a modification time of now does not read
        #     as current: nothing was measured, so nothing is established.
        f = d / "solo_nodate.cif"
        write_dict(f, [("AAA", None)], pad_to=1_400_000)
        os.utime(f, (time.time(), time.time()))
        a = available_with([f], f, d / "c10")
        w = a.get("ccd_staleness_warning", "")
        check("a copy whose age cannot be read warns rather than passing",
              bool(w), "no warning for an unestablished age")
        check("and the warning says the age is unestablished rather than "
              "giving a number as if it were measured",
              "UNESTABLISHED" in w, w)

        # 11. The measured deficit between two copies is the stronger
        #     evidence and is reported beside the age. Both copies are
        #     dated today, so only the comparison can fire here.
        small = d / "two_small.cif"
        big = d / "two_big.cif"
        write_dict(small, [("AAA", today)], pad_to=1_500_000)
        write_dict(big, [("AAA", today), ("BBB", today), ("CCC", today)],
                   pad_to=1_600_000)
        a = available_with([small, big], small, d / "c11")
        w = a.get("ccd_staleness_warning", "")
        check("a fuller copy sitting unused still raises the warning, with "
              "both counts",
              "1 components" in w and "3" in w, w)
        check("and that warning names the verdict at risk",
              "BLOCKER" in w, w)

    if saved_cache is None:
        os.environ.pop("XDG_CACHE_HOME", None)
    else:
        os.environ["XDG_CACHE_HOME"] = saved_cache

    # ---- the real dictionaries on this machine ---------------------------
    # One check has to compare against something outside the fixtures, or the
    # fixtures are both the input and the standard. These read the copies
    # actually installed here: the content date must be readable, and the
    # modification time must run no earlier than the content, which is the
    # direction that makes a stale copy look current.
    real = ccdmod.ccd_candidates()
    if not real:
        skip("the real dictionaries report a content date and an mtime no "
             "earlier than it",
             "no Chemical Component Dictionary is installed on this machine")
    else:
        bad = []
        for cand in real:
            bd = build_date(cand["path"])
            mt = datetime.date.fromtimestamp(
                pathlib.Path(cand["path"]).stat().st_mtime).isoformat()
            print(f"        {cand['components']:>6} components  content "
                  f"{bd['date'] or '(none)'}  mtime {mt}  {cand['path']}")
            if bd["source"] != "newest_component_revision" or bd["date"] > mt:
                bad.append(f"{cand['path']}: {bd['source']} "
                           f"{bd['date']!r} vs mtime {mt}")
        check(f"all {len(real)} installed copies report a content date, and "
              f"none has an mtime earlier than its content",
              not bad, "; ".join(bad))

    # 11b. One provenance. A finding's evidence and the environment report
    #      both state how current the dictionary is, and both take it from
    #      the newest component revision through `build_date`. The
    #      filesystem modification time is a fallback only, and is
    #      labelled where it is used: copying or unpacking sets it later
    #      than the content, so a stale copy would look current.
    from depverdict.checks.ligand import _ccd_date
    try:
        live = ccdmod.shared()
    except Exception:                                       # noqa: BLE001
        live = None
    if live is None:
        print("  note  no dictionary is available here, so the finding and "
              "the report could not be compared and this is NOT a pass")
    else:
        bd = live.build_date()
        got = _ccd_date(live)
        check("a finding's date and the environment report's agree",
              bd.get("date") and bd["date"] in got,
              f"finding {got!r}, report {bd.get('date')!r} from "
              f"{bd.get('source')!r}")
        check("and a date taken from the filesystem says so",
              (not bd.get("is_fallback")) or "filesystem" in got,
              f"{got!r}, is_fallback {bd.get('is_fallback')}")

    # 12. The human-readable --doctor names the dictionary and its
    #     currency, because the JSON form is not the one a person reads.
    # The module is run, not the console script. The installed entry point
    # is `Scripts/depverdict.exe` on Windows and `bin/depverdict` elsewhere, so
    # a path built from the interpreter's directory exists on one platform
    # and not on the other. `-m depverdict.cli` is the same program by the
    # one route every platform has.
    cmd = [sys.executable, "-m", "depverdict.cli", "--doctor"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       cwd=str(ROOT))
    txt = r.stdout
    check("--doctor names the reference chemistry section",
          "reference chemistry" in txt)
    # Where no dictionary is reachable, --doctor has no component total
    # to state. The arm is then counted as not run, which is not a pass,
    # and not as a failure of the program.
    if live is None:
        skip("--doctor states the component count of the copy in use",
             "no dictionary is reachable here, so there is no count to "
             "state")
    else:
        check("--doctor states the component count of the copy in use",
              any(w.isdigit() and len(w) >= 4
                  for ln in txt.splitlines() if "components" in ln
                  for w in ln.split()),
              "no component count on any line mentioning components")
    check("--doctor states the currency of the copy in use, or says it "
          "could not be read",
          ("was revised after" in txt
           or "no component revision date could be read" in txt
           or "NOT FOUND" in txt),
          "no currency statement at all")
    check("--doctor states that the date does not establish completeness",
          ("not a guarantee of completeness" in txt
           or "NOT FOUND" in txt),
          "the one-directional limit is not stated")

    print(f"\n  {checks - len(fails)} of {checks} dictionary-currency "
          f"controls passed, {len(skipped)} not run")
    for x in fails:
        print(f"    FAILED: {x}")
    for x in skipped:
        print(f"    NOT RUN: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether the dictionary in use is "
          "COMPLETE. The newest revision in a file bounds its age in one "
          "direction only, so a copy can be current by this measure and "
          "still be missing a component released afterwards. Completeness "
          "cannot be established from the file alone, and an absence is "
          "evidence about this copy before it is evidence about the archive. "
          "These controls reach the date a finding's evidence states, which "
          "is compared against the environment report's above, and they do "
          "not read the rest of any finding's text. A check formatting a "
          "date from somewhere else again is outside them.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
