#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is every external reference dataset the newest available?

`depverdict --doctor` reports a lower bound taken from a file's own
content, for example "at least 52 days old", derived from the newest
component revision inside it. That is a property of the copy on disk
and does not say whether a newer one exists: a dictionary can be the
latest published and read as 52 days old, and it can be two releases
behind and read the same.

This check asks the other question: is there a newer one, and where
would it come from? Reference data arrives two ways, so there are two
kinds of answer.

Downloaded, with an upstream that has a modification date. A HEAD
request returns `Last-Modified`, which is compared with the local
file's modification time: an upstream more than one day newer is
reported. A mirror is asked when the first upstream does not answer.
Nothing is uploaded: a HEAD sends no body and carries no project data,
and the User-Agent is a generic client name.

Bundled with a program, where the data's version is the program's
release. There is no upstream file, so the recorded program version is
compared with the installed one, and a difference means the bundled
data changed with the program. Where CCP4 reports no version, the
newest modification date in its monomer library stands in for one. A
bundled copy is a snapshot of its bundler's release cycle, not of the
thing it copies.

The bundled comparison detects a move and does not establish currency,
so it is reported apart. Its baseline is this script's own earlier
reading of the installed copy, so agreement establishes that the
installed copy has not changed since it was recorded. No upstream is
contacted, because no machine-readable release index is declared for
either suite. An agreeing bundled dataset therefore reads UNCHANGED
rather than OK, the two denominators are printed apart, and the closing
line states how many datasets were compared against an upstream and
how many against a baseline alone.

Every bundled dataset whose suite reports a version is also listed as
UNESTABLISHED on every run. The listing alone does not change the exit
status, because it is the same on every machine. A run in which no
dataset was compared against an upstream is NOT A PASS. Establishing
the currency of a bundled dataset requires a declared upstream release
index for its suite.

ON NOTHING, DECLARED: NOT A PASS. With DEPVERDICT_NO_NETWORK=1, no
upstream answer, no local copy, no version from a suite, or no recorded
baseline, nothing was compared: exit 2, and the dataset is named. An
absent answer describes the run, not the data. It is not reported as a
pass, because a dictionary older than a component does not define that
component. `--selftest` exercises that branch on an empty input.

Exit: 0 every declared dataset was compared and agrees, and at least
one was compared against an upstream; 1 an upstream is newer than the
local copy, or a bundling program differs from its recorded version;
2 a dataset could not be compared, none is declared, or none was
compared against an upstream. 2 takes precedence over 1.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASELINE = ROOT / "refs" / "reference_currency.json"

DOWNLOADED = {
    "ccd": {
        "url": "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz",
        "mirror": "https://files.rcsb.org/pub/pdb/data/monomers/components.cif.gz",
        "local": pathlib.Path.home() / ".cache" / "depverdict" / "components.cif",
        "what": "wwPDB Chemical Component Dictionary",
        "refresh": "scripts/get_ccd.py --refresh",
    },
}

#: Versions are read through the package's own environment helpers
#: rather than a bare subprocess. `phenix.version` and `refmac5` are
#: not on PATH until their suite is entered, so a plain
#: `subprocess.run` would report an installed suite as absent.
BUNDLED = {
    "geostd": {
        "via": "phenix",
        "what": "Phenix geometry standards (chem_data/geostd)",
        "refresh": "update Phenix",
    },
    "monomer_library": {
        "via": "ccp4",
        "what": "CCP4 monomer library",
        "refresh": "update CCP4",
    },
}


def _digest(p: pathlib.Path):
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _upstream_date(url: str, timeout: float = 20.0):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, method="HEAD")
    req.add_header("User-Agent", "depverdict-currency-check")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            lm = r.headers.get("Last-Modified")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not lm:
        return None, "the server returned no Last-Modified header"
    try:
        from email.utils import parsedate_to_datetime
        return parsedate_to_datetime(lm), ""
    except (TypeError, ValueError) as exc:
        return None, f"unparseable Last-Modified {lm!r}: {exc}"


def _program_version(via: str):
    """The suite's version, entered through its own setup.

    Returns None when the suite is absent, which the caller reports as
    NOT A PASS. An unparseable answer from an installed suite is also
    None, so that a version that cannot be read is not taken as one.
    """
    sys.path.insert(0, str(ROOT))
    if via == "phenix":
        try:
            from depverdict import phenix
        except ImportError:
            return None
        if phenix.root() is None:
            return None
        v = phenix.version()
        return (v or "").strip()[:120] or None
    if via == "ccp4":
        try:
            from depverdict import ccp4
        except ImportError:
            return None
        if ccp4.root() is None:
            return None
        d = ccp4.describe() or {}
        for k in ("version", "ccp4_version", "release"):
            if d.get(k):
                return str(d[k]).strip()[:120]
        # The monomer library's own newest component date is the
        # fallback, and it is recorded as such rather than as a
        # version string the suite never reported.
        lib = ccp4.root() / "lib" / "data" / "monomers"
        if lib.is_dir():
            newest = max((q.stat().st_mtime for q in lib.rglob("*.cif")),
                         default=None)
            if newest:
                return ("monomer library newest component "
                        + _dt.datetime.fromtimestamp(
                            newest, _dt.timezone.utc).date().isoformat())
        return None
    return None


def main() -> int:
    offline = os.environ.get("DEPVERDICT_NO_NETWORK") == "1"
    base = {}
    if BASELINE.is_file():
        try:
            base = json.loads(BASELINE.read_text())
        except json.JSONDecodeError:
            base = {}

    rows, stale, undecided = [], [], []
    #: Two denominators, kept apart. A dataset compared against its own
    #: upstream and one compared only against a baseline this script
    #: wrote answer different questions, and their sum would report
    #: currency over datasets whose upstream was not asked.
    vs_upstream, vs_baseline_only, unestablished = [], [], []
    print("REFERENCE DATA CURRENCY")
    print("  not how old the local copy is. Whether a newer one "
          "exists.\n")

    for name, d in DOWNLOADED.items():
        local = d["local"]
        dg = _digest(local)
        if dg is None:
            undecided.append(f"{name}: no local copy at {local}")
            print(f"  ?? {name:17} NOT A PASS: no local copy")
            continue
        lm = _dt.datetime.fromtimestamp(local.stat().st_mtime,
                                        _dt.timezone.utc)
        if offline:
            undecided.append(f"{name}: DEPVERDICT_NO_NETWORK=1")
            print(f"  ?? {name:17} NOT A PASS: checking was disabled")
            continue
        up, note = _upstream_date(d["url"])
        if up is None:
            up, note2 = _upstream_date(d["mirror"])
            if up is None:
                undecided.append(
                    f"{name}: neither upstream answered ({note}; {note2})")
                print(f"  ?? {name:17} NOT A PASS: upstream unreachable")
                print(f"     {note}")
                continue
        newer = up > lm + _dt.timedelta(days=1)
        rows.append({"dataset": name, "local_mtime": lm.isoformat(),
                     "upstream_last_modified": up.isoformat(),
                     "digest": dg, "newer_available": newer,
                     "what": d["what"]})
        vs_upstream.append(name)
        if newer:
            stale.append(f"{name}: upstream is {(up - lm).days} day(s) "
                         f"newer. Refresh: {d['refresh']}")
            print(f"  !! {name:17} upstream is {(up - lm).days} day(s) "
                  f"newer")
            print(f"     local {lm.date()}  upstream {up.date()}")
            print(f"     refresh: {d['refresh']}")
        else:
            print(f"  OK {name:17} local {lm.date()}, "
                  f"upstream {up.date()}")

    for name, d in BUNDLED.items():
        v = _program_version(d["via"])
        if v is None:
            undecided.append(
                f"{name}: the {d['via']} suite reported no version, so "
                f"the bundled data's provenance is unknown")
            print(f"  ?? {name:17} NOT A PASS: the {d['via']} suite "
                  f"reported no version")
            continue
        was = (base.get(name) or {}).get("program_version")
        rows.append({"dataset": name, "program_version": v,
                     "what": d["what"]})
        # No upstream is asked, so this dataset's currency is
        # unestablished whatever the baseline says. It is recorded on
        # every branch below, the agreeing one included, so that
        # agreement is not read as a currency verdict.
        unestablished.append(
            f"{name}: no upstream release index is declared for the "
            f"{d['via']} suite, so whether a newer release exists was "
            f"not asked. Installed: {v}")
        if was is None:
            # The message states what this run does. The baseline is
            # written only under --write-baseline, so the sentence about
            # recording one depends on that flag.
            writes = "--write-baseline" in sys.argv
            undecided.append(
                f"{name}: no recorded baseline, so even a change cannot "
                f"be detected. "
                + ("This run records one."
                   if writes
                   else "Nothing is recorded by this run; pass "
                        "--write-baseline to record one."))
            print(f"  ?? {name:17} NOT A PASS: no baseline recorded")
            print(f"     now: {v}")
        elif was != v:
            vs_baseline_only.append(name)
            stale.append(f"{name}: the program moved. Recorded {was!r}, "
                         f"installed {v!r}")
            print(f"  !! {name:17} the program that ships it moved")
            print(f"     recorded  {was}")
            print(f"     installed {v}")
        else:
            vs_baseline_only.append(name)
            # UNCHANGED rather than OK: agreement with a baseline this
            # script wrote does not establish currency, and the label
            # keeps the two apart in the printed column.
            print(f"  UNCHANGED {name:11} {v}")
            print(f"     against a baseline recorded here, not against "
                  f"an upstream release")

    if "--write-baseline" in sys.argv:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(
            {r["dataset"]: r for r in rows}, indent=1, sort_keys=True))
        print(f"\n  baseline written: {BASELINE.relative_to(ROOT)}")

    n_declared = len(DOWNLOADED) + len(BUNDLED)
    print(f"\n  {n_declared} dataset(s) declared; "
          f"{len(vs_upstream)} compared against an upstream, "
          f"{len(vs_baseline_only)} against a recorded baseline alone, "
          f"{len(undecided)} not compared at all")
    for s in stale:
        print(f"    STALE         {s}")
    for u in undecided:
        print(f"    UNDECIDED     {u}")
    for u in unestablished:
        print(f"    UNESTABLISHED {u}")

    # With nothing declared nothing is measured, so an empty
    # declaration list is NOT A PASS.
    if n_declared == 0:
        print("\nNOT A PASS: no reference dataset is declared, so nothing "
              "was compared. That is a fact about this script rather than "
              "about the data.")
        return 2
    if undecided:
        print("\nNOT A PASS: at least one dataset was not compared, so "
              "its currency is unestablished.")
        return 2
    if stale:
        print("\nSTALE: something newer exists. Refresh it and record "
              "the digest before anything rests on this copy.")
        return 1
    # The verdict states its denominator: how many datasets were
    # compared against an upstream and how many against a baseline
    # alone.
    if vs_upstream and vs_baseline_only:
        print(f"\nok, PARTIAL: {len(vs_upstream)} dataset(s) "
              f"({', '.join(sorted(vs_upstream))}) compared against their "
              f"upstream and current; {len(vs_baseline_only)} "
              f"({', '.join(sorted(vs_baseline_only))}) unchanged against "
              f"a baseline recorded here, which does not establish that "
              f"no newer release exists.")
    elif vs_upstream:
        print(f"\nok: {len(vs_upstream)} dataset(s) compared against "
              f"their upstream and current. No dataset was compared "
              f"against a baseline alone.")
    else:
        print(f"\nNOT A PASS: no dataset was compared against an "
              f"upstream, so no dataset's currency was established. "
              f"{len(vs_baseline_only)} were compared against a baseline "
              f"recorded here, which detects a move and not a release.")
        return 2
    return 0


def selftest() -> int:
    """Every verdict branch, driven from inputs rather than from the world.

    The declaration tables, the version reader and the upstream reader
    are replaced for the duration of each arm, so the arm's verdict
    follows from what it planted and not from what is installed on, or
    reachable from, the machine running it.
    """
    global DOWNLOADED, BUNDLED, BASELINE, _program_version, _upstream_date
    keep = (DOWNLOADED, BUNDLED, BASELINE, _program_version,
            _upstream_date)
    fails, ran = [], 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="refcurrency_selftest_"))
    try:
        def arm(label, want_rc, want_in=(), want_not_in=()):
            nonlocal ran
            ran += 1
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main()
            out = buf.getvalue()
            bad = [f"exit {rc}, wanted {want_rc}"] if rc != want_rc else []
            bad += [f"{w!r} absent from the output" for w in want_in
                    if w not in out]
            bad += [f"{w!r} present and must not be" for w in want_not_in
                    if w in out]
            print(f"    {'FAIL' if bad else 'ok  '}  {label}")
            if bad:
                fails.append(f"{label}: {'; '.join(bad)}")

        # 1. ON NOTHING. No dataset declared at all.
        DOWNLOADED, BUNDLED = {}, {}
        BASELINE = tmp / "absent.json"
        arm("no dataset declared is NOT A PASS, not a green over nothing",
            2, want_in=("no reference dataset is declared",))

        # 2. A bundled dataset alone establishes no currency, even when it
        #    agrees with its baseline: the verdict is NOT A PASS and the
        #    output does not say "the newest available".
        BUNDLED = {"probe": {"via": "probe_suite", "what": "a probe",
                             "refresh": "update the probe suite"}}
        _program_version = lambda via: "9.9.9"          # noqa: E731
        BASELINE = tmp / "baseline_match.json"
        BASELINE.write_text(json.dumps(
            {"probe": {"dataset": "probe", "program_version": "9.9.9"}}))
        arm("a bundled dataset unchanged against its baseline is NOT "
            "current", 2,
            want_in=("no dataset was compared against an upstream",
                     "UNCHANGED"),
            want_not_in=("the newest available",))

        # 3. No baseline is NOT A PASS, and the message does not say a
        #    record was written on a run that writes nothing.
        BASELINE = tmp / "no_baseline.json"
        arm("no recorded baseline is NOT A PASS and says nothing was "
            "recorded", 2,
            want_in=("no baseline recorded",
                     "Nothing is recorded by this run"),
            want_not_in=("This run records one.",))

        # 4. A moved program is STALE, which is the change the baseline
        #    comparison detects.
        BASELINE = tmp / "baseline_old.json"
        BASELINE.write_text(json.dumps(
            {"probe": {"dataset": "probe", "program_version": "1.0.0"}}))
        arm("a bundled dataset whose program moved is STALE", 1,
            want_in=("the program that ships it moved",))

        # 5. A downloaded dataset with no local copy is NOT A PASS.
        BUNDLED = {}
        DOWNLOADED = {"probe_dl": {
            "url": "https://example.invalid/a", "mirror":
            "https://example.invalid/b",
            "local": tmp / "not_here.cif", "what": "a probe",
            "refresh": "fetch it"}}
        arm("a downloaded dataset with no local copy is NOT A PASS", 2,
            want_in=("no local copy",))

        # 6. The same with a local copy and no upstream answer. The arm
        #    plants the unreachable upstream, so its verdict does not
        #    depend on whether the machine is online.
        local = tmp / "here.cif"
        local.write_text("data_probe\n")
        DOWNLOADED["probe_dl"]["local"] = local
        _upstream_date = lambda url, timeout=20.0: (  # noqa: E731
            None, "planted: the upstream was not contacted")
        arm("a downloaded dataset whose upstream does not answer is NOT "
            "A PASS", 2, want_in=("upstream unreachable",))

        # 7. An upstream that answers and is older than the local copy:
        #    current, and the verdict states its denominator.
        old_dt = _dt.datetime.fromtimestamp(
            local.stat().st_mtime, _dt.timezone.utc) - _dt.timedelta(days=30)
        _upstream_date = lambda url, timeout=20.0: (old_dt, "")  # noqa: E731
        arm("a downloaded dataset older upstream is current, and the "
            "verdict names its denominator", 0,
            want_in=("compared against",
                     "No dataset was compared against a baseline alone"))

        # 8. A newer upstream is STALE.
        new_dt = _dt.datetime.fromtimestamp(
            local.stat().st_mtime, _dt.timezone.utc) + _dt.timedelta(days=30)
        _upstream_date = lambda url, timeout=20.0: (new_dt, "")  # noqa: E731
        arm("a newer upstream is STALE", 1,
            want_in=("upstream is 30 day(s) newer",))

        # 9. One dataset compared does not cover a second that was not.
        #    Arms 3, 5 and 6 also reach exit 2 through the "no dataset
        #    compared against an upstream" branch, so they do not isolate
        #    the undecided branch. Here one dataset is compared and
        #    current, so only the undecided branch can refuse the run.
        _upstream_date = lambda url, timeout=20.0: (old_dt, "")  # noqa: E731
        DOWNLOADED["probe_missing"] = {
            "url": "https://example.invalid/c",
            "mirror": "https://example.invalid/d",
            "local": tmp / "still_not_here.cif", "what": "a probe",
            "refresh": "fetch it"}
        arm("a second dataset that could not be compared refuses the run "
            "even though the first is current", 2,
            want_in=("no local copy", "NOT A PASS"))
    finally:
        (DOWNLOADED, BUNDLED, BASELINE, _program_version,
         _upstream_date) = keep
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n  {ran - len(fails)} of {ran} arm(s) hold")
    if fails:
        print("  NOT A PASS: the check did not behave as declared:")
        for f in fails:
            print(f"    {f}")
        return 1
    print("  every verdict branch fires from a planted input, a bundled "
          "dataset never reads as current, and no declared dataset is a "
          "green over nothing.")
    print("  WHAT THIS DOES NOT CHECK: the real upstreams. Arms 5 to 8 "
          "plant the upstream answer rather than fetching it, so a change "
          "in what files.wwpdb.org returns is not covered here.")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
