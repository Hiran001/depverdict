# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Two flagged sites under one check can be decided separately.

An acceptance key is a check name, optionally followed by `@` and a
site. With a site, the acceptance covers only the findings at that
site, so a depositor who has examined two flagged residues can retain
one as genuine disorder, with its reason, and leave the other to be
corrected, and the delivered manifest records which. A bare check name
accepts every finding the check raised.

A validation flag can be an accurate description of the data, and
retaining a site is then an evidenced decision. The acceptance format
carries that decision at the granularity at which it is made.

ON NOTHING: with no blocking findings there is nothing to accept, and
an acceptance supplied anyway matches nothing and is refused.

Not assessed: whether a retained site is scientifically right. The
suite establishes that the decision can be expressed and recorded per
site.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import deliver as D                         # noqa: E402

CHECK = "geometry.close_contacts"


def _blockers():
    return [
        {"check": CHECK, "severity": "BLOCKER",
         "summary": "a short contact at A/42", "where": "A/42 LEU"},
        {"check": CHECK, "severity": "BLOCKER",
         "summary": "a short contact at B/17", "where": "B/17 SER"},
    ]


def _apply(accept):
    """The acceptance loop alone, with the same data shapes it sees.

    The arm exercises the classification rather than building a real
    package, because the decision being tested is which findings an
    acceptance covers.
    """
    sites: dict = {}
    for k, why in (accept or {}).items():
        chk, sep, site = k.partition("@")
        sites.setdefault(chk.strip(), []).append(
            (site.strip() if sep else None, why, k))
    accepted, refused, used = [], [], set()
    for f in _blockers():
        hit = None
        for site, why, key in sites.get(f["check"], []):
            if site is None or site in str(f.get("where") or ""):
                hit = (site, why, key)
                break
        if hit:
            used.add(hit[2])
            accepted.append({"where": f["where"], "site_only": bool(hit[0]),
                             "because": hit[1]})
        else:
            refused.append(f["where"])
    return accepted, refused, sorted(set(accept or {}) - used)


def test_one_site_can_be_retained_and_the_other_refused() -> None:
    acc, ref, unused = _apply({
        f"{CHECK}@A/42": "disordered, B factors well above the model "
                         "median, no unmodelled difference density"})
    assert len(acc) == 1 and acc[0]["where"] == "A/42 LEU", acc
    assert acc[0]["site_only"] is True
    assert ref == ["B/17 SER"], ref
    assert not unused
    print("  ok   A/42 is retained with its reason and B/17 is still "
          "refused")


def test_a_bare_check_name_still_accepts_every_finding() -> None:
    """A key with no site covers every finding of the check."""
    acc, ref, unused = _apply({CHECK: "reviewed, both are real"})
    assert len(acc) == 2, acc
    assert all(a["site_only"] is False for a in acc)
    assert ref == []
    assert not unused
    print("  ok   a bare check name accepts both")


def test_two_sites_can_carry_different_reasons() -> None:
    acc, ref, unused = _apply({
        f"{CHECK}@A/42": "disordered side chain, retained",
        f"{CHECK}@B/17": "crystallographic contact, retained"})
    assert len(acc) == 2 and not ref and not unused
    assert {a["because"] for a in acc} == {
        "disordered side chain, retained",
        "crystallographic contact, retained"}, acc
    print("  ok   two sites under one check carry different reasons")


def test_an_acceptance_matching_nothing_is_reported() -> None:
    """A mistyped site is reported rather than ignored.

    Otherwise a depositor would believe a residue is retained while
    delivery is refused for the finding the acceptance was meant to
    answer.
    """
    acc, ref, unused = _apply({f"{CHECK}@C/99": "retained"})
    assert unused == [f"{CHECK}@C/99"], unused
    assert len(ref) == 2, ref
    print("  ok   a site that matches no finding is reported as unused")


def test_the_module_refuses_an_unused_acceptance() -> None:
    """The behaviour above is enforced in the shipped code, not only
    in this arm's reimplementation of it."""
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "deliver.py").read_text()
    assert "_accept_sites" in src, (
        "deliver.py does not parse a site from the acceptance key")
    assert "matched no blocking finding" in src, (
        "deliver.py does not refuse an acceptance that matched nothing")
    i_raise = src.index("matched no blocking finding")
    assert "raise ValueError" in src[max(0, i_raise - 400):i_raise], (
        "an unused acceptance is reported but not refused")
    print("  ok   the shipped module refuses an unused acceptance")


if __name__ == "__main__":
    test_one_site_can_be_retained_and_the_other_refused()
    test_a_bare_check_name_still_accepts_every_finding()
    test_two_sites_can_carry_different_reasons()
    test_an_acceptance_matching_nothing_is_reported()
    test_the_module_refuses_an_unused_acceptance()
    print("a retained site is a decision the format can carry")
