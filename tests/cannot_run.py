# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One way to say a control could not run, understood by both runners.

A control that cannot run is neither a pass nor a failure. Each suite that
imports this module is run two ways: directly as a script, where its own
`main` catches a local exception and reports NOT RUN, and under pytest,
where a raised exception is a failure. A continuous-integration runner
installs the package's own requirements and nothing else, so it has no
Chemical Component Dictionary, no CCP4 and no served-transport dependency.
Raising under both runners would fail a suite there on correct code.

`pytest.skip` is the only signal pytest reads as "not run". `not_run`
therefore skips under pytest and raises the caller's own exception
otherwise. The caller keeps its own class, so its `except` clauses and its
NOT RUN reporting are unaffected.

The helper is defined once and imported by every suite that needs it, so
that all of them agree on what counts as not having run.

The caller's class must not be one that a failed `assert` raises.
`AssertionError`, `Exception` and `BaseException` are refused with a
TypeError: passed as the not-run signal, each makes a failing arm read
as not run in script mode, and the suite then exits 0 over the failure.

`run_script_arms` is the script-mode runner a suite's `__main__` block
calls, so that a failed arm exits 1 and a closing sentence is printed
only when every arm ran and passed.
"""
from __future__ import annotations


def _refuse_an_assertion_class(fallback) -> None:
    """Raise TypeError when `fallback` would also catch a failed assert."""
    if isinstance(fallback, type) and issubclass(AssertionError, fallback):
        raise TypeError(
            f"{fallback.__name__} is raised by, or is a base of what is "
            f"raised by, every failed assert, so as the not-run signal it "
            f"would report a failing arm as not run. Pass the suite's own "
            f"class, derived from Exception.")


def not_run(reason: str, fallback: type[BaseException]):
    """Skip under pytest; otherwise raise `fallback(reason)`.

    `fallback` is the calling suite's own exception class, passed in rather
    than imported, so this module does not need to know about any suite and
    a suite does not change how it reports to its own runner.
    """
    _refuse_an_assertion_class(fallback)
    try:
        import pytest
    except ImportError:
        raise fallback(reason)
    pytest.skip(reason)


def skip_types(fallback: type[BaseException]) -> tuple:
    """The exception types a caller's own runner must catch.

    A suite that signals through `not_run` catches through these types.
    Under pytest the signal is `_pytest.outcomes.Skipped`, which derives
    from BaseException, so an `except` clause naming only the suite's own
    class does not catch it and the suite would exit with a traceback
    rather than report NOT RUN. The difference shows only on a machine
    where a control actually skips, for example one without the bulk
    report directories.
    """
    _refuse_an_assertion_class(fallback)
    out = [fallback]
    try:
        import _pytest.outcomes
        out.append(_pytest.outcomes.Skipped)
    except Exception:                                        # noqa: BLE001
        pass
    return tuple(out)


def run_script_arms(arms, fallback: type[BaseException],
                    conclusion: str) -> int:
    """Run a suite's arms as its `__main__` block does; return the status.

    Each arm is called once. One that raises a type in
    `skip_types(fallback)` did not run and is reported NOT RUN. One that
    raises anything else, a failed assert included, failed. The status
    follows this project's convention: 1 when any arm failed, 2 when no
    arm ran, otherwise 0.

    `conclusion` is printed only when every arm ran and passed, so a run
    in which an arm failed or could not run does not end on a sentence
    stating that all is well.
    """
    skips = skip_types(fallback)
    passed, failed, notrun = [], [], []
    for arm in arms:
        name = getattr(arm, "__name__", repr(arm))
        try:
            arm()
        except skips as e:
            notrun.append(name)
            print(f"  NOT RUN  {name}: {e}")
        except Exception as e:                               # noqa: BLE001
            failed.append(name)
            how = ("" if isinstance(e, AssertionError)
                   else f"raised {type(e).__name__}: ")
            print(f"  FAIL     {name}: {how}{e}")
        else:
            passed.append(name)
    print(f"\n  {len(passed)} of {len(passed) + len(failed) + len(notrun)} "
          f"arm(s) passed, {len(failed)} failed, {len(notrun)} could not "
          f"run")
    if failed:
        print("  FAILED: " + "; ".join(failed))
        return 1
    if not passed:
        print("  NOT A PASS: no arm ran, so nothing was established.")
        return 2
    if notrun:
        print(f"  NOT ESTABLISHED: {len(notrun)} arm(s) could not run, so "
              f"what the suite states when every arm passes is not "
              f"stated here.")
        return 0
    print(conclusion)
    return 0


#: Why an arm that reads a ligand's hand or stereoisomer, or resolves a
#: SMILES, cannot run on an installation without RDKit. RDKit is the
#: package's optional `ligand` dependency; without it the package reports
#: such a reading as not assessed, with the reason, and the arm that
#: checks the reading itself has nothing to check.
RDKIT_ABSENT = ("NOT RUN, not a pass: RDKit is not installed here, and this "
                "arm reads a ligand's hand or stereoisomer through it "
                "(pip install -e '.[ligand]')")


def rdkit_absent() -> bool:
    """Whether RDKit cannot be imported in this interpreter."""
    import importlib.util
    return importlib.util.find_spec("rdkit") is None


def needs_rdkit(fn):
    """Skip a pytest arm, with `RDKIT_ABSENT` as the reason, where RDKit is
    absent. Where it is installed the arm runs unchanged."""
    import pytest
    return pytest.mark.skipif(rdkit_absent(), reason=RDKIT_ABSENT)(fn)


def selftest() -> int:
    """Both arms: with pytest it skips, without it raises the caller's class."""
    import sys

    class _Mine(Exception):
        pass

    ok = True

    try:
        not_run("a reason", _Mine)
        print("  FAIL  under pytest it returned instead of skipping")
        ok = False
    except BaseException as exc:                             # noqa: BLE001
        # pytest's Skipped derives from BaseException, not Exception, so it
        # is caught here as BaseException. A suite's own `except Exception`
        # does not catch it, which is why `skip_types` exists.
        name = type(exc).__name__
        hit = name == "Skipped"
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'}  under pytest it raises "
              f"{name}, pytest's own skip signal, which derives from "
              f"BaseException")

    real = sys.modules.pop("pytest", None)
    sys.modules["pytest"] = None                             # blocks import
    try:
        not_run("a reason", _Mine)
        print("  FAIL  with no pytest it returned instead of raising")
        ok = False
    except _Mine as exc:
        print(f"  ok    with no pytest it raises the caller's class, "
              f"carrying {str(exc)!r}")
    except Exception as exc:                                 # noqa: BLE001
        print(f"  FAIL  with no pytest it raised {type(exc).__name__}")
        ok = False
    finally:
        del sys.modules["pytest"]
        if real is not None:
            sys.modules["pytest"] = real

    types = skip_types(_Mine)
    hit = _Mine in types and any(t.__name__ == "Skipped" for t in types)
    ok &= hit
    print(f"  {'ok  ' if hit else 'FAIL'}  skip_types names both the "
          f"caller's class and pytest's Skipped: "
          f"{[t.__name__ for t in types]}")

    try:
        not_run("a reason", _Mine)
        ok = False
        print("  FAIL  the signal did not fire at all")
    except skip_types(_Mine):
        print("  ok    and a signal raised under pytest IS caught by them")
    except BaseException as exc:                             # noqa: BLE001
        ok = False
        print(f"  FAIL  the signal escaped skip_types: {type(exc).__name__}")

    # A class a failed assert raises is refused, under both runners.
    for refused in (AssertionError, Exception):
        try:
            not_run("a reason", refused)
            hit = False
        except TypeError:
            hit = True
        except BaseException:                                # noqa: BLE001
            hit = False
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'}  {refused.__name__} as the "
              f"not-run signal is refused")

    # The script runner: a failed arm exits 1 and suppresses the closing
    # sentence; an arm that could not run is not a failure.
    import io
    from contextlib import redirect_stdout

    def _pass():
        pass

    def _fail():
        assert False, "planted"

    def _absent():
        raise _Mine("absent")

    for arms, want in (((_pass, _fail), 1), ((_absent,), 2),
                       ((_pass, _absent), 0), ((_pass,), 0)):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_script_arms(arms, _Mine, "CLOSING")
        closes = "CLOSING" in buf.getvalue()
        hit = rc == want and closes == (arms == (_pass,))
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'}  run_script_arms on "
              f"{[a.__name__ for a in arms]} returned {rc}"
              f"{' and closed' if closes else ''}")

    print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
