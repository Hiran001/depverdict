#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Fetch the released PDB entries the refinement and water suites run on.

`tests/refine_fixture.json` records which released entries the end-to-end
suites use and where they expect to find them. The files themselves are kept
out of the repository by a blanket `*.cif` rule, so on a fresh clone the
suites report NOT RUN. This command fetches the data they need.

It downloads model and structure-factor files for entries that are public
and released, from the PDB. The download sends no user file and uses no
credential. It is a separate setup step that the user runs deliberately, as
`scripts/get_ccd.py` is. The installed package imports no network library,
which tests/test_suite.py asserts.

Each file is checked before it is kept, because a download that returns an
error page, a redirect or a truncated file is still a file. A file smaller
than MIN_BYTES is refused. Each model is then parsed, its entry identifier
is compared with the one requested, and its atom count is compared with the
count the fixture recorded when the entry was chosen. A mismatch is refused
and the file deleted, so that no suite reads a structure the record does not
describe. The model check needs gemmi: without it the file is kept and
reported as not verified. The content of a structure-factor file is checked
by the suites that read it.

Usage:
  python3 scripts/get_fixture.py             fetch what is missing
  python3 scripts/get_fixture.py --refresh   fetch again and replace
  python3 scripts/get_fixture.py --check     report only, download nothing
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "refine_fixture.json"
MODEL_URL = "https://files.rcsb.org/download/{entry}.cif"
SF_URL = "https://files.rcsb.org/download/{entry}-sf.cif"
MIN_BYTES = 20_000
TIMEOUT = 120


def entries() -> list:
    """(entry, model path, sf path, recorded atom count) from the fixture."""
    import json
    if not FIXTURE.exists():
        raise SystemExit(
            f"{FIXTURE} is absent, so there is no record of which entries the "
            f"suites use. Run tests/pick_refine_fixture.py first, which states "
            f"the selection rule and records the choice. Nothing was fetched.")
    rec = json.loads(FIXTURE.read_text())
    out = []
    for key in ("chosen", "chosen_for_waters"):
        if key not in rec:
            raise SystemExit(f"{FIXTURE} carries no {key!r} entry. Keys "
                             f"present: {sorted(rec)}. Nothing was fetched.")
        e = rec[key]
        out.append((e["entry"], ROOT / e["model"], ROOT / e["sf"],
                    int(e["n_atoms"])))
    # The two fixtures may name the same entry; fetch it once.
    seen, unique = set(), []
    for row in out:
        if row[0] in seen:
            continue
        seen.add(row[0])
        unique.append(row)
    return unique


def fetch(url: str, dest: pathlib.Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r, \
                open(tmp, "wb") as f:
            n = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                n += len(chunk)
    except urllib.error.URLError as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"could not fetch {url}: {exc}. Nothing was kept.")
    if n < MIN_BYTES:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"{url} returned {n} bytes, below the {MIN_BYTES} a model or "
            f"reflection file takes, so it is an error page or a truncated "
            f"download rather than data. Nothing was kept.")
    tmp.replace(dest)
    return n


def verify_model(path: pathlib.Path, entry: str, n_atoms: int) -> str:
    """Refuse a file that is not the entry asked for, or not its size."""
    try:
        import gemmi
    except ImportError:
        return (f"gemmi is not installed, so {path.name} was downloaded and "
                f"NOT VERIFIED: its identity and atom count were not checked")
    st = gemmi.read_structure(str(path))
    got_id = (st.name or "").strip().upper()
    if got_id and got_id != entry.upper():
        path.unlink(missing_ok=True)
        raise SystemExit(
            f"{path.name} declares entry {got_id!r} and {entry!r} was "
            f"requested. The file has been deleted.")
    got = sum(len(r) for ch in st[0] for r in ch)
    if got != n_atoms:
        path.unlink(missing_ok=True)
        raise SystemExit(
            f"{path.name} holds {got} atoms and the fixture recorded "
            f"{n_atoms} for entry {entry}. Either the entry was revised or "
            f"the download is wrong, and in both cases a suite reading it "
            f"would report on a structure the record does not describe. The "
            f"file has been deleted. Re-run tests/pick_refine_fixture.py if "
            f"the entry has genuinely been revised.")
    return f"verified: entry {entry}, {got} atoms, matching the fixture"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true",
                    help="download again and replace what is there")
    ap.add_argument("--check", action="store_true",
                    help="report what is present and download nothing")
    args = ap.parse_args(argv)

    rows = entries()
    missing, fetched = 0, 0
    for entry, model, sf, n_atoms in rows:
        for path, url in ((model, MODEL_URL.format(entry=entry)),
                          (sf, SF_URL.format(entry=entry))):
            here = path.exists()
            if here and not args.refresh:
                print(f"  {path.name:16s} present, {path.stat().st_size:>9,} "
                      f"bytes")
                continue
            if args.check:
                missing += 1
                print(f"  {path.name:16s} ABSENT, would fetch from {url}")
                continue
            n = fetch(url, path)
            fetched += 1
            print(f"  {path.name:16s} fetched {n:>9,} bytes from {url}")
        if not args.check and model.exists():
            print(f"    {verify_model(model, entry, n_atoms)}")

    if args.check:
        print(f"\n  {len(rows) * 2} file(s) named by the fixture, "
              f"{missing} absent")
        if missing:
            print("  NOT A PASS: the end-to-end suites will report NOT RUN "
                  "until these are fetched.")
        return 1 if missing else 0

    print(f"\n  {len(rows)} entry(ies), {fetched} file(s) fetched. The "
          f"refinement and water end-to-end suites can now run.")
    print("  WHAT THIS DOES NOT CHECK: the structure-factor files, which are "
          "checked by the suites that read them rather than here, and whether "
          "the entry has been revised since the fixture was chosen, which the "
          "atom-count comparison above would catch only if the revision "
          "changed the atom count.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
