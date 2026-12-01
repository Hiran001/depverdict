#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""`sf` carries what the operation declares, not what its signature implies.

Three operations take `sf`, over two callables, and none takes `maps`:

  * `geometry.apply` and `geometry.idealise` share one callable, which
    builds its own density from `sf`, so `sf` must be map coefficients;
  * `refine.external.solve` hands `sf` to a refinement program as
    HKLIN, so `sf` must be the observations.

The signature cannot distinguish them. A driver rule keyed on "takes
`sf` and no `maps`" would give the map coefficients to refmac as HKLIN,
which runs and writes a wrong model rather than refusing. The driver
therefore routes by each operation's `sf_is` declaration.

The default is observations. A density builder handed amplitudes with
no phases raises with the file named, while a refinement handed
coefficients produces a model that does not show the error.

Arms of `main()`, which run when the file is run as a script:
  1. every operation taking `sf` declares `sf_is`;
  2. the declaration matches what the function does with it, read from
     the function's own source;
  3. the driver routes by the declaration, for both values;
  4. an unknown operation gets the default, observations;
  5. an invalid declaration is refused at construction.

The pytest functions below `main()` cover what else the driver passes to
an operation: the refusal for a missing map or missing operations, the
`purpose` parameter of the served transport, the validation report, and
the choice of observation.
"""
import importlib
import inspect
import textwrap
import ast
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
# This suite's own directory is added as well, for `cannot_run`, a
# sibling module rather than a package module. Without it the import
# resolves only when the working directory supplies it, which holds in
# the repository and not in the coverage scan's sandbox.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from cannot_run import not_run                                # noqa: E402
from depverdict.orchestrate import driver                        # noqa: E402
from depverdict.orchestrate import policy as P                   # noqa: E402


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def main():
    takes_sf = []
    for op in P.OPERATIONS:
        try:
            f = getattr(importlib.import_module(op.module), op.func)
            params = list(inspect.signature(f).parameters)
        except Exception as e:                                # noqa: BLE001
            check(f"{op.name} imports", False, f"{type(e).__name__}: {e}")
            continue
        if "sf" in params:
            takes_sf.append((op, f, params))

    check("at least one operation takes sf", bool(takes_sf),
          "nothing to route, so this control proves nothing")

    # 1 and 2. the declaration matches the body
    for op, f, params in takes_sf:
        check(f"{op.name} declares sf_is",
              op.sf_is in (P.SF_OBSERVATIONS, P.SF_COEFFICIENTS),
              f"got {op.sf_is!r}")
        src = inspect.getsource(f)
        # One level of same-module helpers the body calls by name, so an
        # operation that builds its maps in a helper is read as doing so.
        _mod = importlib.import_module(op.module)
        for _n in ast.walk(ast.parse(textwrap.dedent(src))):
            if isinstance(_n, ast.Call) and isinstance(_n.func, ast.Name):
                _g = getattr(_mod, _n.func.id, None)
                if inspect.isfunction(_g) and _g.__module__ == _mod.__name__:
                    src += "\n" + inspect.getsource(_g)
        hands_to_refinement = ("refmac.run" in src or "HKLIN" in src
                               or "solve(" in src)
        builds_density = ("Maps(" in src or "DensityEvidence(" in src
                          or "D.Maps" in src)
        if op.sf_is == P.SF_COEFFICIENTS:
            check(f"{op.name} declaring coefficients does build density",
                  builds_density,
                  "the source shows no density construction")
        else:
            # An operation declaring observations is not a pure density
            # builder: one that builds density and hands nothing to a
            # refinement would be given amplitudes.
            check(f"{op.name} declaring observations is not a pure "
                  f"density builder",
                  hands_to_refinement or not builds_density,
                  "the source builds density but declares observations")

    # 3. the driver routes by the declaration
    routed = {}
    for oid in ("geometry.bond", "geometry.angle",
                "real_space.torsion_refit"):
        try:
            r = driver.resolve(oid)
        except Exception:                                     # noqa: BLE001
            continue
        routed[oid] = driver._sf_kind(r)
    check("a density-building row is routed the coefficients",
          routed.get("geometry.bond") == P.SF_COEFFICIENTS,
          f"got {routed.get('geometry.bond')!r}")
    check("two rows sharing one callable agree",
          routed.get("geometry.bond") == routed.get("geometry.angle"),
          f"got {routed}")
    check("a row whose callable takes maps is routed the observations",
          routed.get("real_space.torsion_refit") == P.SF_OBSERVATIONS,
          f"got {routed.get('real_space.torsion_refit')!r}")

    # 4. an operation the table does not carry gets the default, which
    #    is observations and not coefficients
    check("an unresolvable operation gets the OBSERVATIONS default",
          driver._sf_kind({}) == P.SF_OBSERVATIONS,
          f"got {driver._sf_kind({})!r}")
    check("and so does one whose callable is not in the table",
          driver._sf_kind({"call": {"module": "nowhere",
                                    "function": "nothing"}})
          == P.SF_OBSERVATIONS,
          "an unknown callable did not get the safe default")

    # 5. an invalid declaration is refused, so a typo cannot silently
    #    become the default
    try:
        P.Operation("x", "m", "f", ("model",), True,
                    P.CLAIMS_RESTRAINT, "r", "what", sf_is="maps")
        check("an invalid sf_is is refused at construction", False,
              "a bad value was accepted")
    except ValueError as e:
        check("an invalid sf_is is refused at construction",
              "sf_is" in str(e), f"wrong error: {e}")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print(f"  all sf-routing controls passed over {len(takes_sf)} "
          f"operation(s) that take sf")
    print("  WHAT THIS DOES NOT ESTABLISH: that a file passed as "
          "coefficients really carries phases. It establishes which "
          "file each operation is given.")
    return 0




def test_the_declarations_match_the_bodies():
    """The checks in main(), run by the ordinary suite."""
    assert main() == 0

if __name__ == "__main__":
    sys.exit(main())


def test_the_refusal_names_the_file_the_operation_wants():
    """A maps-only run is not refused for a missing reflection file.

    An operation declaring `sf_is=coefficients` builds its own density
    from the map and does not open the reflection file, so the
    declaration is read before any file is required.

    Two cases are compared. With neither file the refusal names the map
    coefficients and asks for `maps`. With `maps` alone no refusal about
    a missing file follows.
    """
    import pathlib
    import tempfile

    rows = []
    for oid in ("geometry.bond",):
        try:
            r = driver.resolve(oid)
        except Exception:                                     # noqa: BLE001
            continue
        kind = driver._sf_kind(r)
        if kind != P.SF_COEFFICIENTS:
            continue
        with tempfile.TemporaryDirectory() as d:
            model = pathlib.Path(d) / "m.cif"
            model.write_text("data_x\n_entry.id X\n")
            fake_map = pathlib.Path(d) / "maps.mtz"
            fake_map.write_text("not a real mtz\n")
            ops = [{"chain": "A", "seqid": 1, "icode": "",
                    "atoms": ["CA", "CB"], "kind": "bond"}]

            # Neither file: refused, and the text names coefficients.
            try:
                driver._build_kwargs(r, {"operations": ops},
                                     model=str(model), out_dir=d,
                                     maps=None, reflections=None)
                rows.append((oid, "neither", "built"))
            except Exception as e:                            # noqa: BLE001
                rows.append((oid, "neither", str(e)))

            # Maps only: the `sf` requirement is satisfied, so any
            # refusal that follows is about something else.
            try:
                driver._build_kwargs(r, {"operations": ops},
                                     model=str(model), out_dir=d,
                                     maps=str(fake_map), reflections=None)
                rows.append((oid, "maps", "built"))
            except Exception as e:                            # noqa: BLE001
                rows.append((oid, "maps", str(e)))

    assert rows, "no coefficients-wanting operation was found to test"
    by = {k: v for _, k, v in rows}
    assert "map coefficient" in by["neither"], by["neither"]
    assert "Supply `maps`" in by["neither"], by["neither"]
    # With maps supplied, no refusal about a missing file remains.
    assert "was given none" not in by["maps"], by["maps"]
    assert "Supply `maps`" not in by["maps"], by["maps"]


def test_the_server_can_choose_a_purpose():
    """`purpose` reaches `inspect` from the MCP transport.

    `check_deposition` declares `purpose` and passes it to
    `inputs.inspect`, so the input scoping runs on this transport as it
    does from the command line.

    Arms:
      1. the parameter exists and defaults to the same purpose the
         library does, so the transports agree;
      2. two purposes produce different output. Without this arm a
         parameter that nothing reads would satisfy the control;
      3. an unknown purpose reaches the caller as a declared NOT RUN
         naming the known ones, rather than as an empty result.

    Arms 2 and 3 require `bench/cohort_files/1DUH.cif`. Where it is
    absent the function prints a note and returns after arm 1.
    """
    import inspect as _i

    from depverdict import inputs as _in

    # The served transport is not present everywhere. `mcp` is an
    # optional dependency, and a runner without it cannot import the
    # server module. That is the route being unavailable rather than a
    # fault in the package, so the test reports NOT RUN with the reason
    # and nothing below this point runs.
    try:
        from depverdict import server as _srv
    except ModuleNotFoundError as exc:
        not_run(f"the served transport is unavailable here: {exc}. The "
                f"command line declares the same purpose and its arms "
                f"still run.", NotRunHere)
        return

    sig = _i.signature(_srv.check_deposition)
    assert "purpose" in sig.parameters, sorted(sig.parameters)
    lib = _i.signature(_in.inspect).parameters["purpose"].default
    assert sig.parameters["purpose"].default == lib, (
        f"the transports disagree on the default: server "
        f"{sig.parameters['purpose'].default!r} against library {lib!r}")

    # The purposes are read from the library's own table rather than
    # listed here. This loop asserts only that each key of the table is
    # in the table. Each purpose is required by name in the refusal
    # checked at the end of the function.
    for name in _in.PURPOSES:
        assert name in _in.PURPOSES, name

    model = str(pathlib.Path(__file__).resolve().parent.parent
                / "bench" / "cohort_files" / "1DUH.cif")
    if not pathlib.Path(model).is_file():
        # NOT A PASS: nothing was compared. The signature arms above
        # still ran and are what this control mainly asserts.
        print("  NOTE: the released cohort is absent, so the "
              "behavioural arm did not run")
        return

    a = _srv.check_deposition(model=model, purpose="deposit")
    b = _srv.check_deposition(model=model, purpose="fit_ligand")
    assert a != b, ("two purposes produced identical output, so the "
                    "parameter reaches nothing")

    bad = _srv.check_deposition(model=model, purpose="nonsense")
    assert "not a known purpose" in bad, bad[:300]
    for name in _in.PURPOSES:
        assert name in bad, f"{name} is not named in the refusal"


def test_the_operations_refusal_still_fires_when_the_map_is_present():
    """The negative half of the refusal ordering.

    The rule is to report the input the driver cannot supply before the
    one it can build. The driver builds `operations` from the state's
    own outlier rows and cannot supply a map, so when both are missing
    the map is reported.

    That deferral is conditional on the density being absent. If it
    applied whenever the build failed, a decision with a map and no
    buildable operations would pass without a refusal, and the caller
    would not learn what to fix. This arm supplies a map and requires
    the refusal to be about `operations`.
    """
    import pathlib
    import tempfile

    r = driver.resolve("geometry.bond")
    assert driver._sf_kind(r) == P.SF_COEFFICIENTS

    with tempfile.TemporaryDirectory() as d:
        model = pathlib.Path(d) / "m.cif"
        model.write_text("data_x\n_entry.id X\n")
        fake_map = pathlib.Path(d) / "maps.mtz"
        fake_map.write_text("not a real mtz\n")

        # A map is present and no operations can be built, because the
        # decision carries no kwargs and no state is supplied.
        try:
            driver._build_kwargs(r, {}, model=str(model), out_dir=d,
                                 maps=str(fake_map), reflections=None)
            raise AssertionError(
                "a decision with no operations and no state was "
                "accepted, so nothing refused it")
        except driver.DecisionRefused as e:
            msg = str(e)
        assert "operations" in msg, msg
        # It is not the map refusal, because the map was supplied.
        assert "Supply `maps`" not in msg, msg


def test_the_validation_report_reaches_an_operation_that_wants_it():
    """The validation report reaches an operation that declares it.

    `solvent.prune` reads its clash and weak-density evidence from the
    validation report's own residue rows and its refuting evidence from
    the map. The driver passes the report with `model`, `out_dir`,
    `maps` and `sf`. Without the report only the map arm could fire, and
    the rule in a loop run would reduce to "delete a water below -3
    sigma mFo-DFc", with a clash playing no part.

    Three arms. The report is passed when one exists and is recorded as
    driver-supplied, so that the verdict names its source. It is absent
    when none exists, so that a run with no report does not claim one.
    A report the caller passed is kept.
    """
    import pathlib
    import tempfile

    r = driver.resolve("solvent.prune")
    assert "validation_report" in (r["call"].get("optional") or {}), (
        "this control depends on the operation declaring the report; "
        "without that it cannot exhibit the defect")

    with tempfile.TemporaryDirectory() as d:
        model = pathlib.Path(d) / "m.cif"
        model.write_text("data_x\n_entry.id X\n")
        rep = pathlib.Path(d) / "r.xml"
        rep.write_text("<x/>")
        mp = pathlib.Path(d) / "m.mtz"
        mp.write_text("x")

        got = driver._build_kwargs(
            r, {}, model=str(model), out_dir=d, maps=str(mp),
            reflections=None, report=str(rep))
        kw = got.get("kwargs") or {}
        assert kw.get("validation_report") == str(rep), got
        assert "validation_report" in (
            got.get("supplied_by_driver") or []), got

        # No report means no claim of one.
        none = driver._build_kwargs(
            r, {}, model=str(model), out_dir=d, maps=str(mp),
            reflections=None, report=None)
        assert "validation_report" not in (none.get("kwargs") or {}), none

        # A caller's own report is not overwritten, so the argument is
        # not in DRIVER_SUPPLIES: that tuple names what the driver owns
        # and refuses a caller for passing.
        mine = pathlib.Path(d) / "mine.xml"
        mine.write_text("<y/>")
        kept = driver._build_kwargs(
            r, {"kwargs": {"validation_report": str(mine)}},
            model=str(model), out_dir=d, maps=str(mp),
            reflections=None, report=str(rep))
        assert (kept.get("kwargs") or {}).get(
            "validation_report") == str(mine), kept


def test_the_observation_choice_reaches_an_operation_that_takes_MTZ():
    """One fact under two argument names.

    The run's reflection file reaches most operations as `sf` and three
    refinement operations as `mtz`. The caller's choice between
    amplitudes and intensities is passed on in both branches, so a
    refinement driven by the loop on a file stating both receives the
    choice the caller made and does not refuse for want of it.
    """
    import pathlib
    import tempfile

    r = driver.resolve("refine.refmac")
    assert "mtz" in (r["call"].get("required") or []), r["call"]
    assert "observation" in (r["call"].get("optional") or {}), (
        "this control depends on the refinement accepting the choice; "
        "without that it cannot exhibit the defect")

    with tempfile.TemporaryDirectory() as d:
        model = pathlib.Path(d) / "m.cif"
        model.write_text("data_x\n_entry.id X\n")
        data = pathlib.Path(d) / "d.mtz"
        data.write_text("x")

        got = driver._build_kwargs(
            r, {}, model=str(model), out_dir=d, maps=None,
            reflections=str(data), observation="amplitude")
        kw = got.get("kwargs") or {}
        assert kw.get("mtz") == str(data), got
        assert kw.get("observation") == "amplitude", (
            f"the refinement was given the file and not the choice: "
            f"{sorted(kw)}")
        assert "observation" in (got.get("supplied_by_driver") or []), got

        # No choice means no argument, so the operation's own refusal
        # still fires on a file that states both.
        none = driver._build_kwargs(
            r, {}, model=str(model), out_dir=d, maps=None,
            reflections=str(data), observation=None)
        assert "observation" not in (none.get("kwargs") or {}), none
