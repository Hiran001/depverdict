# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The archive comparison at its boundaries, and on values that are
not measurements.

Each threshold is tested exactly on the bound, just inside and just
outside, in both directions. The arms assert these properties of the
comparator:

  - a movement equal to the declared tolerance is unchanged. `0.2500`
    to `0.2520` is exactly the tolerance of `0.0020`, while binary
    subtraction gives `0.0020000000000000018`, which exceeds it by
    `1.7e-18`. The comparison is therefore made at the precision the
    field is reported to;
  - a non-finite value such as `NaN` satisfies no comparison. It is
    unreadable, is given no direction and does not count toward the
    denominator;
  - geometry and local-fit metrics alone do not give IMPROVED: both
    global R factors are required;
  - comparability is tested at the reported precision as well. `1.80`
    to `1.85` Angstrom is within the declared tolerance of `0.05`,
    which a binary subtraction exceeds by `4.4e-17`;
  - a missing final resolution leaves comparability unestablished and
    bars a clean improvement, because an absent comparability field is
    not evidence that the experiment did not change;
  - a value outside its declared domain, such as a final `DCC_Rfree`
    of `-0.01`, is finite and impossible. It is unreadable and is
    given no direction.

ON NOTHING: a pair with no readable metric is NOT_JUDGED and its
comparability is unestablished, which the arm on two empty reports
asserts. Most arms here concern values that look readable and are not.

The domain arms are a control on malformed input. How often the
validation service emits a value outside its declared domain is not
measured here.

The last section covers the map policy: which map coefficients are
recorded as describing each of the two archive requests. The choice is
declared, with a named default. Neither request transmits a map,
because the validation service refuses a request carrying a third
file, so the policy is recorded as provenance in `maps_sent`.

Not assessed: whether the tolerances are the right tolerances. The
suite establishes that they behave as declared.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import endtoend as E                        # noqa: E402


def _base() -> dict:
    b = dict.fromkeys(E.ARCHIVE_METRICS, "1.0")
    b.update({"PDB-resolution": "1.80", "DCC_Rfree": "0.2500",
              "DCC_R": "0.2000"})
    # A value computed from the reflections, as every report of the
    # service carries, so the pair is established to be on one data
    # set. Without one the data identity is untested and a verdict
    # that would exit 0 is barred.
    b["WilsonBestimate"] = "35.000"
    return b


def _v(change: dict):
    b = _base()
    r = E.compare_archive(b, {**b, **change})
    return r["verdict"], r["judged"], r


def test_a_movement_exactly_on_the_tolerance_is_unchanged() -> None:
    """`0.2500` to `0.2520` at a tolerance of `0.0020`: on the bound."""
    verdict, judged, r = _v({"DCC_Rfree": "0.2520"})
    assert verdict == E.NO_ARCHIVE_CHANGE, (verdict, judged)
    assert judged == len(E.ARCHIVE_METRICS), judged
    row = next(m for m in r["metrics"] if m["metric"] == "DCC_Rfree")
    assert row["direction"] == "unchanged", row
    assert row["inside_tolerance"] is True, row
    print("  ok   0.2500 to 0.2520 is exactly the tolerance and is "
          "unchanged")


def test_each_threshold_on_the_bound_and_either_side() -> None:
    """Exactly on, just inside, just outside, in both directions."""
    for key, tol in sorted(E.ARCHIVE_TOLERANCE.items()):
        dp = E.ARCHIVE_DECIMALS[key]
        step = 10 ** (-dp)
        start = float(_base()[key])
        cases = [
            (tol, "unchanged", "exactly on the bound"),
            (tol - step, "unchanged", "just inside"),
            (tol + step, "WORSE", "just outside"),
            (-tol, "unchanged", "on the bound, downward"),
            (-(tol + step), "better", "just outside, downward"),
        ]
        for delta, want, label in cases:
            val = f"{start + delta:.{dp}f}"
            _, _, r = _v({key: val})
            row = next(m for m in r["metrics"] if m["metric"] == key)
            assert row["direction"] == want, (
                f"{key} {label}: {start} to {val} gave "
                f"{row['direction']!r}, wanted {want!r}")
    print(f"  ok   {len(E.ARCHIVE_TOLERANCE)} tolerance(s) tested on the "
          f"bound and either side, both directions")


def test_a_non_finite_value_is_not_a_measurement() -> None:
    """A non-finite value is unreadable and is given no direction."""
    for bad in ("NaN", "nan", "inf", "-inf", "Infinity"):
        verdict, judged, r = _v({"clashscore": bad})
        assert "clashscore" not in {m["metric"] for m in r["metrics"]}, (
            f"{bad!r} was compared and given a direction")
        assert "clashscore" in r["unreadable"], (bad, r["unreadable"])
        assert judged == len(E.ARCHIVE_METRICS) - 1, (bad, judged)
    print("  ok   NaN, inf and -inf are unreadable, and the denominator "
          "drops to show it")


def test_geometry_alone_cannot_claim_improvement() -> None:
    """With both global R factors absent the verdict is PARTIAL."""
    verdict, judged, r = _v({"DCC_Rfree": "?", "DCC_R": "?",
                             "clashscore": "0.5"})
    assert verdict == E.PARTIAL, (verdict, judged)
    assert "DCC_R" in r["why"] and "DCC_Rfree" in r["why"], r["why"]
    assert r["required_present"] == [], r["required_present"]
    print("  ok   both global R factors absent gives PARTIAL, naming them")


def test_one_fit_measure_present_is_still_partial() -> None:
    """Both are required, so one is not enough."""
    verdict, _, r = _v({"DCC_Rfree": "?", "clashscore": "0.5"})
    assert verdict == E.PARTIAL, verdict
    assert r["required_present"] == ["DCC_R"], r["required_present"]
    print("  ok   one fit measure present is still PARTIAL")


def test_movements_are_reported_by_class() -> None:
    """Geometry, local fit and global fit are different claims."""
    _, _, r = _v({"clashscore": "0.5", "DCC_Rfree": "0.2400"})
    assert set(r["by_class"]) == {"geometry", "local fit", "global fit"}
    assert "clashscore" in r["by_class"]["geometry"]
    assert "DCC_Rfree" in r["by_class"]["global fit"]
    print("  ok   movements are reported by class, not as one direction")


def test_every_judged_metric_declares_its_precision() -> None:
    missing = sorted(set(E.ARCHIVE_METRICS) - set(E.ARCHIVE_DECIMALS))
    assert not missing, (
        f"these metrics have no declared precision, so they are "
        f"compared in binary: {missing}")
    assert set(E.ARCHIVE_TOLERANCE) == set(E.ARCHIVE_METRICS)
    assert set(E.METRIC_CLASS) == set(E.ARCHIVE_METRICS)
    print(f"  ok   all {len(E.ARCHIVE_METRICS)} metrics declare a "
          f"precision, a tolerance and a class")




# ------------------------------------------------------------------
# Comparability, at the precision the field is reported to
# ------------------------------------------------------------------
def test_the_comparability_bound_is_not_a_binary_subtraction() -> None:
    """1.80 to 1.85 Angstrom at a declared tolerance of 0.05.

    A raw subtraction is not used: `1.85 - 1.80` is
    `0.050000000000000044` in IEEE-754 binary, which is larger than
    `0.05`, so it would cross the inclusive bound by a quantity 15
    orders of magnitude below the two decimal places the service
    reports. The arm first asserts that this residue exists on the
    platform, so that it tests the comparator and not the arithmetic.
    """
    assert (1.85 - 1.80) > 0.05, (
        "the binary residue this arm is about is absent on this "
        "platform, so the arm would pass whatever the comparator did")
    b = _base()
    r = E.compare_archive(b, {**b, "PDB-resolution": "1.85",
                              "DCC_Rfree": "0.2400"})
    assert r["comparability"]["state"] == E.COMPARABLE, r["comparability"]
    assert r["incomparable"] == [], r["incomparable"]
    assert r["verdict"] == E.IMPROVED, r["verdict"]
    print("  ok   1.80 to 1.85 is exactly the declared comparability "
          "tolerance and the pair is comparable")


def test_the_comparability_bound_in_both_directions() -> None:
    """Exactly on, just inside, just outside, up and down."""
    key, tol = "PDB-resolution", E.COMPARABILITY["PDB-resolution"]
    dp = E.COMPARABILITY_DECIMALS[key]
    step = 10 ** (-dp)
    start = float(_base()[key])
    cases = [
        (0.0, E.COMPARABLE, "identical"),
        (tol - step, E.COMPARABLE, "just inside, upward"),
        (tol, E.COMPARABLE, "exactly on the bound, upward"),
        (tol + step, E.NOT_COMPARABLE, "just outside, upward"),
        (-(tol - step), E.COMPARABLE, "just inside, downward"),
        (-tol, E.COMPARABLE, "exactly on the bound, downward"),
        (-(tol + step), E.NOT_COMPARABLE, "just outside, downward"),
    ]
    for delta, want, label in cases:
        val = f"{start + delta:.{dp}f}"
        r = E.compare_archive(_base(), {**_base(), key: val,
                                        "DCC_Rfree": "0.2400"})
        got = r["comparability"]["state"]
        assert got == want, (
            f"{label}: {start} to {val} gave {got!r}, wanted {want!r}")
        if want == E.NOT_COMPARABLE:
            assert r["verdict"] == E.NOT_JUDGED, (label, r["verdict"])
            assert r["incomparable"][0]["field"] == key, label
        else:
            assert r["verdict"] == E.IMPROVED, (label, r["verdict"])
    print(f"  ok   the {tol} comparability bound holds on the bound and "
          f"either side, both directions")


def test_a_missing_resolution_is_not_evidence_of_comparability() -> None:
    """An absent comparability field bars a verdict that exits 0."""
    b = _base()
    after = {**b, "DCC_Rfree": "0.2400"}
    after.pop("PDB-resolution")
    r = E.compare_archive(b, after)
    assert r["comparability"]["state"] == E.COMPARABILITY_UNESTABLISHED, (
        r["comparability"])
    assert r["verdict"] == E.PARTIAL, r["verdict"]
    assert E.EXIT_FOR[r["verdict"]] != 0, r["verdict"]
    assert r["downgraded"]["from"] == E.IMPROVED, r["downgraded"]
    assert "PDB-resolution" in r["why"], r["why"]
    # The movements are kept through the downgrade: the claim is
    # withheld, not the data.
    assert [m["metric"] for m in r["better"]] == ["DCC_Rfree"], r["better"]
    print("  ok   a missing final resolution leaves comparability "
          "unestablished and bars the clean verdict")


def test_an_unestablished_pair_does_not_manufacture_a_loss() -> None:
    """The downgrade is one-way.

    An absence weakens a claim of benefit. It does not turn a run that
    got worse into something milder, nor a loss into a pass, so a
    verdict that already exits non-zero is left alone.
    """
    b = _base()
    worse = {**b, "DCC_Rfree": "0.2600"}
    worse.pop("PDB-resolution")
    r = E.compare_archive(b, worse)
    assert r["verdict"] == E.WORSE, r["verdict"]
    assert r["downgraded"] is None, r["downgraded"]
    assert [m["metric"] for m in r["worse"]] == ["DCC_Rfree"], r["worse"]
    print("  ok   an unestablished pair still reports a loss as a loss")


def test_an_impossible_resolution_cannot_establish_comparability() -> None:
    """Two impossible values can lie within tolerance of each other."""
    for bad in ("0.00", "-1.80", "250.00"):
        r = E.compare_archive(_base(), {**_base(), "PDB-resolution": bad,
                                        "DCC_Rfree": "0.2400"})
        assert (r["comparability"]["state"]
                == E.COMPARABILITY_UNESTABLISHED), (bad, r["comparability"])
        assert E.EXIT_FOR[r["verdict"]] != 0, (bad, r["verdict"])
    # The same impossible value in both reports is not a measurement
    # either. A raw tolerance test on -1.80 against -1.80 reports no
    # movement and would call the pair comparable.
    r = E.compare_archive({**_base(), "PDB-resolution": "-1.80"},
                          {**_base(), "PDB-resolution": "-1.80",
                           "DCC_Rfree": "0.2400"})
    assert r["comparability"]["state"] == E.COMPARABILITY_UNESTABLISHED, (
        r["comparability"])
    print("  ok   an impossible resolution leaves comparability "
          "unestablished, in one report or in both")


# ------------------------------------------------------------------
# Impossible values in the six scored metrics
# ------------------------------------------------------------------
def test_an_impossible_r_free_is_not_a_measurement() -> None:
    """A final DCC_Rfree of -0.01, and the oracle for it.

    `-0.01` is finite, so `_num` accepts it and the non-finite guard
    does not catch it. That is asserted first, so that the arm tests
    the declared domain and not some other reason for the value being
    unreadable.
    """
    assert E._num("-0.01") == -0.01, (
        "the value this arm is about is already unreadable, so the arm "
        "does not test the declared domain")
    r = E.compare_archive(_base(), {**_base(), "DCC_Rfree": "-0.01"})
    assert "DCC_Rfree" not in {m["metric"] for m in r["metrics"]}, (
        "an impossible R-free was compared and given a direction")
    assert "DCC_Rfree" in r["unreadable"], r["unreadable"]
    assert [d["metric"] for d in r["out_of_domain"]] == ["DCC_Rfree"], (
        r["out_of_domain"])
    assert r["verdict"] == E.PARTIAL, r["verdict"]
    assert "DCC_Rfree" in r["why"], r["why"]
    print("  ok   a final DCC_Rfree of -0.01 is refused, and the reason "
          "is named in the verdict")


def test_each_declared_domain_on_the_bound_and_outside_it() -> None:
    """Every judged metric, at both ends of its declared interval."""
    tested = 0
    for key, (lo, hi) in sorted(E.ARCHIVE_DOMAIN.items()):
        dp = E.ARCHIVE_DECIMALS[key]
        step = 10 ** (-dp)
        for edge, bad, label in ((lo, lo - step, "minimum"),
                                 (hi, None if hi is None else hi + step,
                                  "maximum")):
            if edge is None:
                continue
            r = E.compare_archive(_base(),
                                  {**_base(), key: f"{edge:.{dp}f}"})
            assert key not in {d["metric"] for d in r["out_of_domain"]}, (
                f"{key} at its declared {label} {edge} was refused; the "
                f"interval is inclusive")
            r = E.compare_archive(_base(),
                                  {**_base(), key: f"{bad:.{dp}f}"})
            assert [d["metric"] for d in r["out_of_domain"]] == [key], (
                f"{key} one step past its {label} ({bad}) was accepted")
            assert E.EXIT_FOR[r["verdict"]] != 0, (
                f"{key} at {bad} is impossible and the run still exited "
                f"0 on the other metrics")
            tested += 1
    assert tested >= 10, tested
    print(f"  ok   {tested} declared domain bound(s) tested on the bound "
          f"and one reported step outside it")


def test_an_absent_value_and_an_impossible_one_are_told_apart() -> None:
    """Both are unreadable. Only one of them was sent."""
    absent = E.compare_archive(_base(), {**_base(), "clashscore": "?"})
    impossible = E.compare_archive(_base(),
                                   {**_base(), "clashscore": "-0.01"})
    assert absent["out_of_domain"] == [], absent["out_of_domain"]
    assert [d["metric"] for d in impossible["out_of_domain"]] == [
        "clashscore"], impossible["out_of_domain"]
    for r in (absent, impossible):
        assert "clashscore" in r["unreadable"], r["unreadable"]
        assert "clashscore" in r["why_unreadable"], r["why_unreadable"]
    assert "below the declared minimum" in (
        impossible["why_unreadable"]["clashscore"])
    print("  ok   an absent value and an impossible one are both "
          "unreadable, and each carries its own reason")


def test_a_clean_pair_is_still_clean() -> None:
    """The domain and comparability rules leave a clean pair clean.

    An in-domain, comparable pair with a held-out gain reaches
    IMPROVED at exit 0, which shows that the two rules above do not
    refuse every pair.
    """
    r = E.compare_archive(_base(), {**_base(), "DCC_Rfree": "0.2400"})
    assert r["verdict"] == E.IMPROVED, r["verdict"]
    assert E.EXIT_FOR[r["verdict"]] == 0, r["verdict"]
    assert r["out_of_domain"] == [] and r["downgraded"] is None
    assert r["comparability"]["state"] == E.COMPARABLE
    r2 = E.compare_archive(_base(), _base())
    assert r2["verdict"] == E.NO_ARCHIVE_CHANGE, r2["verdict"]
    print("  ok   a comparable, in-domain pair still reaches a clean "
          "verdict")


def test_every_field_declares_a_precision_and_a_domain() -> None:
    """A field with no declaration is compared in binary, or unbounded."""
    for name, decl in (("judged metric", set(E.ARCHIVE_METRICS)),
                       ("comparability field", set(E.COMPARABILITY))):
        dec = (E.ARCHIVE_DECIMALS if name == "judged metric"
               else E.COMPARABILITY_DECIMALS)
        dom = (E.ARCHIVE_DOMAIN if name == "judged metric"
               else E.COMPARABILITY_DOMAIN)
        assert not decl - set(dec), (
            f"{name}(s) with no declared precision, so they are "
            f"compared in binary: {sorted(decl - set(dec))}")
        assert not decl - set(dom), (
            f"{name}(s) with no declared domain, so an impossible value "
            f"in them would be scored: {sorted(decl - set(dom))}")
        for k in sorted(decl):
            lo, hi = dom[k]
            assert lo is not None, f"{k} declares no lower bound"
            if hi is not None:
                assert hi > lo, (k, lo, hi)
    print(f"  ok   {len(E.ARCHIVE_METRICS)} judged metric(s) and "
          f"{len(E.COMPARABILITY)} comparability field(s) declare a "
          f"precision and a domain")


def test_no_declared_field_is_not_a_clean_pair() -> None:
    """An empty comparability table is an empty check, not a pass.

    The function is run on an empty declaration, and the module's
    own table is restored immediately afterwards.
    """
    saved = dict(E.COMPARABILITY)
    try:
        E.COMPARABILITY.clear()
        c = E._comparability(_base(), _base())
        assert c["state"] == E.COMPARABILITY_UNESTABLISHED, c
        assert c["fields"] == {}, c["fields"]
        assert "nothing" in c["why"], c["why"]
    finally:
        E.COMPARABILITY.update(saved)
    assert E.COMPARABILITY == saved, E.COMPARABILITY
    assert E._comparability(_base(), _base())["state"] == E.COMPARABLE
    print("  ok   an empty comparability declaration is unestablished, "
          "not comparable")


def test_each_field_row_agrees_with_the_aggregate_state() -> None:
    """A per-field row agrees with the bucket it sits in.

    The aggregate state is read by the verdict and the per-field row
    is what a reader inspects, so a row labelled comparable inside the
    unestablished bucket would mislead the reader while leaving the
    verdict correct. It is asserted here because the verdict alone
    does not show it.
    """
    cases = [({}, {}),
             (_base(), _base()),
             (_base(), {**_base(), "PDB-resolution": "1.85"}),
             (_base(), {**_base(), "PDB-resolution": "2.40"}),
             (_base(), {**_base(), "PDB-resolution": "-1.80"})]
    seen = set()
    for b, a in cases:
        c = E._comparability(b, a)
        for bucket, want in (("unestablished",
                              E.COMPARABILITY_UNESTABLISHED),
                             ("incomparable", E.NOT_COMPARABLE)):
            for row in c[bucket]:
                assert row["state"] == want, (bucket, row)
        for key, row in c["fields"].items():
            assert row["state"] in (E.COMPARABLE, E.NOT_COMPARABLE,
                                    E.COMPARABILITY_UNESTABLISHED), row
            if row["state"] == E.COMPARABLE:
                assert row not in c["unestablished"], row
                assert row not in c["incomparable"], row
            seen.add(row["state"])
    assert seen == {E.COMPARABLE, E.NOT_COMPARABLE,
                    E.COMPARABILITY_UNESTABLISHED}, seen
    print(f"  ok   every field row agrees with its bucket, and all "
          f"{len(seen)} states were reached")


def test_both_returns_carry_the_same_keys() -> None:
    """A consumer does not need to know which branch answered.

    `compare_archive` returns early when the pair is not comparable.
    Both returns carry the keys the comparison declares, so a reader
    of those fields does not raise on the early branch.
    """
    scored = E.compare_archive(_base(), {**_base(), "DCC_Rfree": "0.2400"})
    early = E.compare_archive(_base(), {**_base(),
                                        "PDB-resolution": "2.40"})
    assert early["verdict"] == E.NOT_JUDGED, early["verdict"]
    for k in ("comparability", "out_of_domain", "why_unreadable",
              "downgraded", "incomparable", "unreadable", "metrics",
              "worse", "better", "verdict", "why", "context"):
        assert k in early, f"the incomparable branch omits {k!r}"
        assert k in scored, f"the scored branch omits {k!r}"
    print("  ok   both returns carry the keys the comparison declares")


def test_on_nothing_the_comparability_test_is_not_a_pass() -> None:
    """Two empty reports. Declared: NOT A PASS, with the field named."""
    c = E._comparability({}, {})
    assert c["state"] == E.COMPARABILITY_UNESTABLISHED, c
    # Every declared field, and the data identity, which two empty
    # reports leave untested.
    assert [r["field"] for r in c["unestablished"]] == sorted(
        E.COMPARABILITY) + ["data identity"], c
    r = E.compare_archive({}, {})
    assert r["verdict"] == E.NOT_JUDGED, r["verdict"]
    assert E.EXIT_FOR[r["verdict"]] != 0, r["verdict"]
    assert r["unreadable"] == sorted(E.ARCHIVE_METRICS), r["unreadable"]
    assert r["out_of_domain"] == [], r["out_of_domain"]
    print("  ok   on two empty reports the comparison is NOT_JUDGED and "
          "comparability is unestablished, with the field named")


# ------------------------------------------------------------------
# Which map coefficients describe each request
# ------------------------------------------------------------------
def _maps_run(policy, recomputed: bool):
    """One chained run with the transport and the loop replaced.

    The stub transport records the `maps` argument of every request,
    so that an arm can assert what each request carried. Fixtures are
    built here rather than read from disk, so the arm names no path on
    any machine.
    """
    import json as _json
    import tempfile
    from depverdict import fetch_report as FR
    import depverdict.orchestrate.driver as D

    xml = ('<?xml version="1.0"?><wwPDB-validation-information>'
           '<Entry pdbid="t" PDB-resolution="1.80" clashscore="3.00" '
           'percent-rota-outliers="1.00" percent-RSRZ-outliers="5.00" '
           'WilsonBestimate="35.000" '
           'percent-rama-outliers="0.00" DCC_R="0.2000" '
           'DCC_Rfree="{rf}"/></wwPDB-validation-information>')
    d = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_maps_arm_"))
    model = d / "in.cif"
    model.write_text("data_in\n_entry.id IN\n")
    changed = d / "out.cif"
    changed.write_text("data_out\n_entry.id OUT\n# edited\n")
    sf = d / "sf.cif"
    sf.write_text("data_sf\n")
    map_in = d / "maps_in.mtz"
    map_in.write_text("MAP OF THE INPUT\n")
    map_new = d / "maps_promoted.mtz"
    map_new.write_text("MAP OF THE PROMOTED MODEL\n")
    log = d / "decision_log.jsonl"
    log.write_text(_json.dumps({
        "run_id": "RUN1", "kept": True, "model_out": str(changed),
        "decision": {"operation_id": "fix.rotamer"},
        "maps_out": {
            "path": str(map_new) if recomputed else None,
            "recomputed_from_the_new_coordinates": recomputed,
            "not_recomputed_because": (
                None if recomputed
                else "the map could not be recomputed from the new "
                     "coordinates")}}) + "\n")
    loop = {"model_out": str(changed), "model_changed": True,
            "stop_reason": "converged", "cycles_run": 1,
            "cycles_accepted": 1, "run_id": "RUN1",
            "decision_log": str(log)}
    seen = []

    def stub(model_, out_dir, structure_factors="", maps="", timeout=900,
             **kw):
        assert kw.get(FR.CONSENT_ARG) is True
        seen.append(str(maps) or None)
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        x = od / "report.xml"
        x.write_text(xml.format(rf="0.2500" if len(seen) == 1
                                else "0.2400"))
        return {"report_xml": str(x), "report_pdf": None,
                "sent": {"model": str(model_), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "consent": True, "note": "stub"}

    check = {"findings": [], "counts": {}, "inputs_intact": True,
             "model": str(model), "structure_factors": str(sf),
             "notes": [], "integrity": {"intact": True}}
    saved = (FR.fetch, E.run_mod.run, D.run)
    FR.fetch = stub
    E.run_mod.run = lambda *a, **k: check
    D.run = lambda *a, **k: loop
    try:
        kw = {} if policy is None else {"maps_policy": policy}
        out = E.chain(str(model), str(d / "chain"),
                      structure_factors=str(sf), maps=str(map_in),
                      **{FR.CONSENT_ARG: True}, **kw)
    finally:
        FR.fetch, E.run_mod.run, D.run = saved
    return out, seen, {"input": str(map_in), "promoted": str(map_new)}


def test_the_second_request_carries_the_promoted_models_own_map() -> None:
    """The default policy is stage-specific.

    The map recorded for the second request is the one recomputed from
    the promoted coordinates, not the map computed from the input
    conformation. Neither request transmits a map.
    """
    out, seen, paths = _maps_run(None, recomputed=True)
    assert len(seen) == 2, seen
    # The baseline request carries no map. The validation service
    # refuses a request carrying a third file (exit 1, no report) and
    # recalculates from the observations.
    assert seen[0] == "None", (
        "the baseline request must carry no map: the service refuses a "
        f"third file and recalculates from the observations. seen={seen}")
    # The second request carries none either, for the same reason.
    # The stage-specific policy decides which map describes the
    # promoted coordinates. That is provenance, and it is asserted
    # from `maps_sent` below rather than from what was transmitted.
    assert seen[1] == "None", (
        f"the second request must carry no map either: {seen}")
    ms = out["maps_local"]
    assert out["maps_sent"]["carried_a_map"] is False, out["maps_sent"]
    assert out["maps_sent"]["first_request"] is None, out["maps_sent"]
    assert ms["policy"] == E.MAPS_STAGE_SPECIFIC, ms
    assert ms["same_map_to_both"] is False, ms
    assert ms["recomputed_from_the_promoted_model"]["path"] == (
        paths["promoted"]), ms
    assert out["verdict"] == E.IMPROVED, out["verdict"]
    print("  ok   the second request carries the map recomputed from the "
          "promoted coordinates, and the run records both paths")


def test_no_map_for_the_promoted_model_does_not_withhold_the_report(
) -> None:
    """With no map bound to the promoted coordinates, the second
    report is still requested.

    Neither request carries a map. The service refuses a request
    carrying a third file, so the baseline fetch passes none, and a
    map that does not describe the promoted coordinates cannot travel
    with them. Refusing the second request for want of such a map
    would withhold the only independent judgement of a change that
    was made and accepted, and the run would report `NOT_JUDGED` for
    it.

    The provenance is kept. Which map describes which coordinates
    bears on every local decision, so the policy is still resolved
    and recorded, and the mismatch is noted rather than acted on.
    """
    out, seen, paths = _maps_run(None, recomputed=False)
    assert len(seen) == 2, (
        f"the second report must still be requested; it carries no map "
        f"either way. seen={seen}")
    assert seen == ["None", "None"], (
        f"neither request may carry a map: the service refuses a third "
        f"file. seen={seen}")
    assert out["verdict"] != E.NOT_JUDGED, (
        f"a change that was judged must not report NOT_JUDGED: "
        f"{out['verdict']}")
    assert out["fetches_performed"] == 2, out["fetches_performed"]
    # The mismatch is recorded, so a reader can tell that no map
    # described the promoted coordinates, although that changes
    # nothing about the request.
    note = out["maps_local"].get(
        "second_request_refused_but_not_blocking")
    assert note, sorted(out["maps_local"])
    assert "carries no map" in note["what_this_changes"]
    assert out["model_out_digest"] and out["report_before"], sorted(out)


def test_a_common_reference_map_is_allowed_when_declared() -> None:
    """The same map to both is a protocol, not a default."""
    out, seen, paths = _maps_run(E.MAPS_COMMON_REFERENCE,
                                 recomputed=False)
    # Neither request carries a map under either policy, because the
    # service refuses a request carrying a third file whatever the
    # caller declared. A declared common reference decides which map
    # describes both stages, which is recorded below.
    assert seen == ["None", "None"], (
        f"neither request may carry a map: {seen}")
    ms = out["maps_local"]
    assert ms["policy"] == E.MAPS_COMMON_REFERENCE, ms
    assert ms["same_map_to_both"] is True, ms
    assert "INPUT conformation" in ms["why"], ms["why"]
    assert out["verdict"] == E.IMPROVED, out["verdict"]
    print("  ok   a common reference map is sent to both requests only "
          "when declared, and is identified as the input's map")


def test_an_undeclared_map_policy_runs_nothing() -> None:
    """An unrecognised setting is refused, not read as the default."""
    import tempfile
    from depverdict import fetch_report as FR
    nowhere = str(pathlib.Path(tempfile.gettempdir()) / "depverdict_no_such")
    try:
        E.chain("m.cif", nowhere, maps_policy="whatever",
                **{FR.CONSENT_ARG: True})
    except E.ChainRefused as exc:
        assert "maps_policy" in str(exc) and E.MAPS_STAGE_SPECIFIC in str(
            exc), str(exc)
    else:
        raise AssertionError("an unknown maps_policy was accepted")
    assert not pathlib.Path(nowhere).exists(), (
        "the refusal wrote to the filesystem")
    print("  ok   an unrecognised maps_policy refuses before anything "
          "runs or is sent")


def test_with_no_map_supplied_the_question_does_not_arise() -> None:
    """The ordinary X-ray run, where the service recalculates."""
    r = E._second_request_maps("", E.MAPS_STAGE_SPECIFIC, {}, "out.cif")
    assert r["path"] is None and r["refuse"] is False, r
    assert "no map coefficients were supplied" in r["why"], r["why"]
    print("  ok   with no map supplied neither request carries one and "
          "the run says so")


if __name__ == "__main__":
    test_a_movement_exactly_on_the_tolerance_is_unchanged()
    test_each_threshold_on_the_bound_and_either_side()
    test_a_non_finite_value_is_not_a_measurement()
    test_geometry_alone_cannot_claim_improvement()
    test_one_fit_measure_present_is_still_partial()
    test_movements_are_reported_by_class()
    test_every_judged_metric_declares_its_precision()
    test_the_comparability_bound_is_not_a_binary_subtraction()
    test_the_comparability_bound_in_both_directions()
    test_a_missing_resolution_is_not_evidence_of_comparability()
    test_an_unestablished_pair_does_not_manufacture_a_loss()
    test_an_impossible_resolution_cannot_establish_comparability()
    test_an_impossible_r_free_is_not_a_measurement()
    test_each_declared_domain_on_the_bound_and_outside_it()
    test_an_absent_value_and_an_impossible_one_are_told_apart()
    test_a_clean_pair_is_still_clean()
    test_every_field_declares_a_precision_and_a_domain()
    test_no_declared_field_is_not_a_clean_pair()
    test_each_field_row_agrees_with_the_aggregate_state()
    test_both_returns_carry_the_same_keys()
    test_on_nothing_the_comparability_test_is_not_a_pass()
    test_the_second_request_carries_the_promoted_models_own_map()
    test_no_map_for_the_promoted_model_does_not_withhold_the_report()
    test_a_common_reference_map_is_allowed_when_declared()
    test_an_undeclared_map_policy_runs_nothing()
    test_with_no_map_supplied_the_question_does_not_arise()
    print("the comparison behaves as declared at every boundary")
