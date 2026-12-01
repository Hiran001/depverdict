# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every route-evidence row is carried by an artefact or says it is not.

`ROUTE_EVIDENCE_DEFAULT` is a hand-written table whose counts decide
how a route is described, and the package prints them to a user. A row
whose counts no tracked record under `bench/` carries cannot be
recomputed by a reader, and an unlabelled row reads exactly like a
sourced one. Such a row therefore declares it: `tracked_artefact` is
None and `why_no_artefact` gives the reason.

A row may have no artefact. These are development records, and the
paired reports behind them are held elsewhere.

ON NOTHING. With no `bench/` directory the search finds no carrier for
any row, so every row requires a label. A checkout without the records
cannot recompute any figure in the table, so each is unsourced there.

Not established: that a row's counts are correct, or that an artefact
found carrying them was produced by the run the row describes. The
test establishes that a reader is told which rows can be recomputed.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict.orchestrate import policy as P            # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The fields that make a row a quantitative claim. A row carrying
#: none of these states no counts and needs no artefact.
COUNT_KEYS = ("offered", "applied", "cleared", "introduced", "improved")


def _records() -> list:
    out = []
    bench = ROOT / "bench"
    if not bench.is_dir():
        return out
    for q in sorted(bench.rglob("*.json")):
        try:
            out.append((q, json.loads(q.read_text())))
        except Exception:                                  # noqa: BLE001
            continue
    return out


def _carried(figs: dict, records: list) -> list:
    """Records holding these fields with these values together, in one object.

    A substring search would not do: a count such as `132` occurs
    incidentally in records that say nothing about the route.

    Not distinguished: a count of `None` and an absent field. A row whose
    counts are all `None` is matched by any object that lacks those
    fields.
    """
    hits = []

    def walk(o, path):
        if isinstance(o, dict):
            if figs and all(o.get(k) == v for k, v in figs.items()):
                hits.append(str(path.relative_to(ROOT)))
            for v in o.values():
                walk(v, path)
        elif isinstance(o, list):
            for v in o:
                walk(v, path)

    for q, d in records:
        walk(d, q)
    return sorted(set(hits))


def test_every_quantitative_row_is_sourced_or_declared() -> None:
    records = _records()
    rows = P.ROUTE_EVIDENCE_DEFAULT
    assert rows, "the route-evidence table is empty"

    unlabelled, sourced, declared, no_counts = [], [], [], []
    for name, row in sorted(rows.items()):
        figs = {k: row[k] for k in COUNT_KEYS if k in row}
        if not figs:
            no_counts.append(name)
            continue
        hits = _carried(figs, records)
        if hits:
            sourced.append((name, hits[0]))
        elif "tracked_artefact" in row:
            assert row["tracked_artefact"] is None, (
                f"{name} names an artefact {row['tracked_artefact']!r} "
                f"that does not carry its counts")
            assert str(row.get("why_no_artefact", "")).strip(), (
                f"{name} is declared unsourced with no reason, and a "
                f"declaration with no reason is a place to put a row "
                f"nobody looked at")
            declared.append(name)
        else:
            unlabelled.append(name)

    print(f"  {len(rows)} route(s) over {len(records)} bench record(s): "
          f"{len(sourced)} sourced, {len(declared)} declared unsourced, "
          f"{len(no_counts)} state no counts")
    for n, h in sourced:
        print(f"    sourced  {n} -> {h}")
    assert not unlabelled, (
        "these rows quote counts, no tracked record carries them, and "
        "they do not say so. Add tracked_artefact and why_no_artefact, "
        "or generate a record that carries the counts: "
        + ", ".join(unlabelled))
    print("  ok   every quantitative row is sourced or declares it is not")


def test_a_declared_row_cannot_claim_an_artefact_it_lacks() -> None:
    """The negative half: a named artefact is among the records that carry
    the counts.

    The arm above does not compare the name where some record carries
    the counts, so a row naming a different file would pass it.
    """
    records = _records()
    for name, row in sorted(P.ROUTE_EVIDENCE_DEFAULT.items()):
        named = row.get("tracked_artefact")
        if not named:
            continue
        figs = {k: row[k] for k in COUNT_KEYS if k in row}
        hits = _carried(figs, records)
        assert named in hits, (
            f"{name} names {named} as its artefact and that file does "
            f"not carry its counts; carriers found: {hits or 'none'}")
    print("  ok   no row names an artefact that does not carry its counts")


if __name__ == "__main__":
    test_every_quantitative_row_is_sourced_or_declared()
    test_a_declared_row_cannot_claim_an_artefact_it_lacks()
    print("route evidence is sourced or declared unsourced, with reasons")
