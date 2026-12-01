# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One rule for whether a cohort record may carry a claim about the cohort.

A record whose generator capped its input set is a lower bound. It cannot
support a false-positive rate, a miss list, a coverage fraction or any count
a reader would take as a total. A check compared against a capped record
appears to miss every entry the record did not measure, so a control given
one reports NOT A PASS rather than a failure: the check under test has not
been measured over the cohort.

The rule is defined once, here, so that every suite reading a cohort record
applies the same one. It returns a reason string rather than raising, so
each suite raises its own `NotRun` and its existing `except` clauses catch
it.
"""
from __future__ import annotations

#: Keys a generator in this project uses to declare that it capped its input.
#: `capped` is the explicit flag and `limit` carries the value. A record with
#: neither is treated as uncapped, and `missing_declaration_reason` returns a
#: sentence stating that assumption so that a suite can print it.
CAP_KEYS = ("capped", "limit")


def capped_reason(record: dict, path=None) -> str | None:
    """Why this record cannot carry a cohort claim, or None if it can.

    Returns a string naming the cap and what it means. Callers raise their
    own NotRun with it.
    """
    where = f" ({path})" if path else ""
    if not isinstance(record, dict):
        return (f"the cohort record{where} is not an object, so its scope "
                f"cannot be read. Nothing was compared.")
    if record.get("capped"):
        lim = record.get("limit")
        n = len(record.get("entries") or ())
        return (f"the cohort record{where} is a CAPPED run: capped=true, "
                f"limit={lim}, {n} entry/entries. A capped record is a lower "
                f"bound and cannot support a claim about the cohort. "
                f"Re-run the generator with no --limit.")
    if record.get("limit"):
        return (f"the cohort record{where} declares limit="
                f"{record['limit']} without capped=true. The two disagree, "
                f"so the scope is unknown and no count may be quoted.")
    return None


def missing_declaration_reason(record: dict, path=None) -> str | None:
    """Flag a record that declares neither key, so the assumption is visible.

    Not used to refuse: a record that carries neither key is readable, and
    treating its silence as a cap would fail correct work. A suite calls
    this to print the assumption it is making.
    """
    if any(k in record for k in CAP_KEYS):
        return None
    return (f"the cohort record{f' ({path})' if path else ''} declares "
            f"neither 'capped' nor 'limit'; it is READ AS UNCAPPED and that "
            f"assumption is not checked here")


def selftest() -> int:
    """Every branch of both functions, the refusals and the acceptances."""
    ok = True

    def expect(what, got, want):
        nonlocal ok
        hit = (got is None) == (want is None) and (
            want is None or want in got)
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'}  {what}: "
              f"{'None' if got is None else got[:70]}")

    expect("a capped record is REFUSED and names its limit",
           capped_reason({"capped": True, "limit": 2, "entries": [1, 2]}),
           "limit=2")
    expect("an uncapped record passes",
           capped_reason({"capped": False, "limit": None,
                          "entries": list(range(200))}), None)
    expect("limit without capped is REFUSED as a disagreement",
           capped_reason({"limit": 5}), "disagree")
    expect("a non-object is REFUSED",
           capped_reason([1, 2, 3]), "not an object")
    expect("a record with neither key passes, with the assumption named",
           capped_reason({"entries": []}), None)
    expect("and that assumption is reportable",
           missing_declaration_reason({"entries": []}), "READ AS UNCAPPED")
    expect("a record declaring capped=false does not report the assumption",
           missing_declaration_reason({"capped": False}), None)

    print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
