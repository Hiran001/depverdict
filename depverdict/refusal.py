# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a refusal is about: one site, one route, the run's evidence, or the
machine.

An operation that cannot do what it was asked raises. What the decision
loop should do next depends on how far the reason reaches, and the type of
the exception does not say: one zone-refinement failure can be a declared
metal link at that site, a defect of the engine's input that recurs at
every site of the model, or an engine that is not installed. So a refusal
names its SCOPE, and `orchestrate.driver` acts on the scope.

  SITE          this site cannot be attempted, for a named property of the
                site. The site is declined and the run continues.
  ROUTE         this operation cannot be attempted anywhere in this model.
                The operation is closed for the rest of the run, and the
                run continues with the others.
  RUN_EVIDENCE  the run's map or reflections cannot serve as evidence. The
                operations that read the map are closed, and the run
                continues with the others.
  ENVIRONMENT   a tool is absent, cannot start, or fails on a known-good
                input. The run stops, because nothing it would do next can
                be trusted to run either.
  UNDECLARED    a raise that names no scope. The run continues, the
                operation is closed after its first such raise, and the
                cycle is listed as a failure: the run reads
                `completed_with_failures`, never as a decline.

A scope is carried as the `scope` attribute of the exception, or of the
exception it was raised from (`raise ... from exc`), so a wrapper that
re-raises keeps it. An exception merely raised while another was being
handled does not inherit that one's scope.
"""
from __future__ import annotations

import errno

SITE = "SITE"
ROUTE = "ROUTE"
RUN_EVIDENCE = "RUN_EVIDENCE"
ENVIRONMENT = "ENVIRONMENT"
UNDECLARED = "UNDECLARED"

SCOPES = (SITE, ROUTE, RUN_EVIDENCE, ENVIRONMENT, UNDECLARED)

#: How far each scope reaches, for combining several reasons into one:
#: the widest wins. UNDECLARED sits below ENVIRONMENT and above the
#: declared scopes, because a reason nobody declared may reach further
#: than the declared ones beside it.
_WIDTH = {SITE: 0, ROUTE: 1, RUN_EVIDENCE: 2, UNDECLARED: 3, ENVIRONMENT: 4}

MEANS = {
    SITE: ("this site cannot be attempted, for a named property of the "
           "site; the site is declined and the run continues"),
    ROUTE: ("this operation cannot be attempted anywhere in this model; it "
            "is closed for the rest of the run and the run continues"),
    RUN_EVIDENCE: ("the run's map or reflections cannot serve as evidence; "
                   "the operations that read the map are closed and the run "
                   "continues"),
    ENVIRONMENT: ("a tool is absent, cannot start, or fails on a known-good "
                  "input; the run stops"),
    UNDECLARED: ("the raise names no scope; the run continues, the operation "
                 "is closed, and the cycle is listed as a failure"),
}


def valid(scope) -> bool:
    return scope in SCOPES


#: Operating-system errors that are the machine's and not the model's: a
#: full disk or quota, a refused permission, a read-only filesystem.
_ENVIRONMENT_ERRNOS = frozenset(
    getattr(errno, n) for n in ("ENOSPC", "EDQUOT", "EACCES", "EPERM",
                                "EROFS") if hasattr(errno, n))


def scope_of(exc) -> str:
    """The scope `exc` declares, or one an exception it was explicitly
    raised from declares; ENVIRONMENT for an operating-system error that is
    the machine's (`_ENVIRONMENT_ERRNOS`); UNDECLARED otherwise."""
    seen = set()
    e = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        s = getattr(e, "scope", None)
        if s in SCOPES:
            return s
        if isinstance(e, OSError) and e.errno in _ENVIRONMENT_ERRNOS:
            return ENVIRONMENT
        e = e.__cause__
    return UNDECLARED


def widest(scopes) -> str:
    """The widest of `scopes`; UNDECLARED for an empty or unknown one."""
    got = [s if s in SCOPES else UNDECLARED for s in scopes]
    if not got:
        return UNDECLARED
    return max(got, key=lambda s: _WIDTH[s])
