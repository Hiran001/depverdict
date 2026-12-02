#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Moving coordinates requires density evidence, and the evidence decides.

The geometry writer measures each coordinate edit against the experimental
density, or records that the run was not measured against it. The controls
here cover each condition:

  * a run that moves atoms with no map and no declaration is refused;
  * `geometry_only=True` declares a run without a map, and the record
    says `density_assessed: false` so a consumer can refuse it;
  * a map of another crystal is refused rather than sampled;
  * the candidate is evaluated at its new coordinates and before the
    geometric conditions, so an operation whose atoms land in empty
    density is declined on the density, whatever it does to the
    restraint it targets;
  * with ordered density no operation is declined on the density;
  * the fall in support is measured per atom, so one atom leaving its
    density is not hidden by another that holds the minimum;
  * the candidate is staged and published only once the final pass is
    clean, so no staged file remains in the output directory.

The map is synthetic and the structure is real. Density values are
controlled so that each arm can be exercised deterministically. The
operations, the restraint measurements, the acceptance conditions and the
writer are the package's own. The controls establish the gate's behaviour.
They do not estimate an error rate on real depositions.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                 # noqa: E402
from depverdict.geometry import evidence as E                   # noqa: E402
from depverdict.geometry import fix                             # noqa: E402

MODEL = ROOT / "tests" / "synthetic" / "synthetic.cif"
MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


class FlatMap:
    """A controlled map: one sigma value everywhere, or per-region.

    `assert_matches_model` is the real refusal path in `Maps` and is
    reproduced here so the binding arm can be exercised; `at` returns the
    controlled value. Nothing else of `Maps` is used by the gate.
    """

    def __init__(self, sigma=2.0, diff=0.0, of_this_crystal=True,
                 path="controlled.mtz"):
        self.sigma, self.diff = sigma, diff
        self.of_this_crystal = of_this_crystal
        self.path = path

    def assert_matches_model(self, st, tol: float = 0.02, model_path=None) -> dict:
        if not self.of_this_crystal:
            raise ValueError(
                "the map is not of this crystal: a 10.00 against 99.00. "
                "Nothing was sampled.")
        return {"controlled": True}

    def at(self, pos):
        s = self.sigma(pos) if callable(self.sigma) else self.sigma
        d = self.diff(pos) if callable(self.diff) else self.diff
        return s, d


def ops_for(model: pathlib.Path) -> list:
    """The operations the package itself proposes for this model."""
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    from depverdict.geometry import measure as M
    return fix.propose(M.measure(st)["outliers"])


def run_apply(tmp: pathlib.Path, ops, **kw):
    """Apply into a sibling directory, returning (record, exception).

    The output sits beside the input tree rather than inside it, as the
    package's input guard requires: an output directory under a directory
    holding a registered input is refused before anything here is
    exercised.
    """
    try:
        return fix.apply(str(tmp / "in" / "model.cif"), ops,
                         str(tmp / "out"), **kw), None
    except Exception as exc:                                  # noqa: BLE001
        return None, exc


def stage(tmp: pathlib.Path) -> pathlib.Path:
    (tmp / "in").mkdir(parents=True, exist_ok=True)
    (tmp / "out").mkdir(parents=True, exist_ok=True)
    shutil.copy(MODEL, tmp / "in" / "model.cif")
    shutil.copy(MTZ, tmp / "in" / "data.mtz")
    return tmp


def unit_arms() -> None:
    """The arms that need no restraint library, so they run anywhere.

    The outcome vocabulary and the fall arm are measured against
    `DensityEvidence` directly. The writer arms need a library to
    propose an operation at all, and on a machine without one they
    declare that they did not run rather than reporting a pass.
    """
    # 6. The outcome vocabulary is exercised directly, because the
    #    fixture's operations are all declined on geometry and cannot
    #    reach every branch through the writer.
    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    atoms = [a for ch in st[0] for r in ch for a in r
             if a.element.name != "H"][:4]
    here = [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in atoms]
    cases = [
        ("ordered density is supported", FlatMap(sigma=2.5, path=""),
         E.SUPPORTED, None),
        ("density between weak and ordered needs review",
         FlatMap(sigma=0.9, path=""), E.NEEDS_REVIEW, None),
        ("density below weak is not supported", FlatMap(sigma=0.3, path=""),
         E.NOT_SUPPORTED, None),
        ("an atom in strong negative difference density is not "
         "supported", FlatMap(sigma=2.5, diff=-4.0, path=""),
         E.NOT_SUPPORTED, None),
    ]
    for name, m, want, _ in cases:
        ev = E.DensityEvidence(m, st, str(MODEL), "")
        got = ev.support(atoms)["outcome"]
        check(name, got == want, f"got {got}, expected {want}")

    # The fall arm needs a before as well as an after. The same atoms,
    # sampled where they were in stronger density than where they are,
    # read as needing review even though they are still ordered.
    class Falling:
        path = ""

        def assert_matches_model(self, st, tol=0.02, model_path=None):
            return {"controlled": True}

        def at(self, pos):
            # the saved positions are offset below, so a sample at the
            # offset position reads high and one at the atom reads low
            return (3.0 if pos.x > 1e5 else 1.3), 0.0

    far = [gemmi.Position(p.x + 1e6, p.y, p.z) for p in here]
    ev = E.DensityEvidence(Falling(), st, str(MODEL), "")
    v = ev.support(atoms, far)
    check("a large fall into still-ordered density needs review",
          v["outcome"] == E.NEEDS_REVIEW and v["fall_measured"],
          f"{v['outcome']}, fell {v['fell_sigma']}")
    v2 = ev.support(atoms)
    check("with no before the fall arm cannot fire and says so",
          v2["fall_measured"] is False, f"{v2}")

    # The fall is measured per atom. Two atoms at 1.4 and 10.0 sigma
    # moving to 1.4 and 1.5 leave the minimum at 1.4, so a rule on the
    # minimum over the set would report no fall while one atom loses
    # 8.5 sigma of support.
    class PerAtom:
        path = ""

        def assert_matches_model(self, st, tol=0.02, model_path=None):
            return {"controlled": True}

        def at(self, pos):
            if pos.x == 0.0:
                return 1.4, 0.0          # the atom that holds
            if pos.x == 1.0:
                return 1.5, 0.0          # the atom that collapses
            if pos.x == 100.0:
                return 1.4, 0.0          # where the first one was
            return 10.0, 0.0             # where the second one was

    two = gemmi.Structure()
    mm, cc, rr = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    rr.name, rr.seqid = "LEU", gemmi.SeqId(1, " ")
    for i, nm in enumerate(("CB", "CG")):
        at = gemmi.Atom()
        at.name, at.element = nm, gemmi.Element("C")
        at.pos = gemmi.Position(float(i), 0.0, 0.0)
        at.occ, at.b_iso = 1.0, 20.0
        rr.add_atom(at)
    cc.add_residue(rr)
    mm.add_chain(cc)
    two.add_model(mm)
    pair = [a for r in cc for a in r]
    was = [gemmi.Position(100.0, 0, 0), gemmi.Position(101.0, 0, 0)]
    ev2 = E.DensityEvidence(PerAtom(), two, str(MODEL), "")
    v3 = ev2.support(pair, was)
    check("one atom collapsing while another holds the minimum is caught",
          v3["outcome"] == E.NEEDS_REVIEW,
          f"{v3['outcome']}, fell {v3['fell_sigma']}")
    check("the fall is reported per atom and names the atom",
          v3["fell_sigma"] == 8.5 and v3["fell_at_atom"] == "CG",
          f"fell {v3['fell_sigma']} at {v3['fell_at_atom']}")


def main() -> int:
    for f in (MODEL, MTZ):
        if not f.exists():
            print(f"{f} is absent, so nothing was exercised. NOT A PASS.")
            return 2
    # The unit arms run first, because they need no restraint library
    # and so run everywhere. The writer arms need one: without it
    # `measure` has no ideal value and no standard deviation, proposes
    # nothing, and the gate cannot be exercised through `apply`.
    unit_arms()

    try:
        ops = ops_for(MODEL)
    except Exception as exc:                                  # noqa: BLE001
        print(f"\n  the restraint library could not be consulted: "
              f"{type(exc).__name__}: {exc}")
        print(f"  {len(results)} outcome control(s) above did run and are "
              f"reported, and the arms that drive the writer DID NOT RUN. "
              f"NOT A PASS: without a restraint library the package "
              f"proposes no operation, so nothing here establishes that a "
              f"coordinate edit is refused without evidence. Set CLIBD_MON "
              f"or source a CCP4 setup script.")
        return 2
    if not ops:
        print("the package proposes no operation on this model, so the "
              "gate could not be exercised through the writer. NOT A PASS.")
        return 2
    print(f"\n  the package proposes {len(ops)} operation(s) on the "
          f"fixture\n")

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)

        # 1. No evidence and no declaration is a refusal.
        t = stage(root / "bare")
        rec, exc = run_apply(t, ops)
        check("a coordinate edit with no map and no declaration is refused",
              isinstance(exc, E.EvidenceMissing),
              f"{type(exc).__name__ if exc else 'returned a record'}")
        check("nothing was written when it was refused",
              not any((t / "out").iterdir()),
              f"{[p.name for p in (t / 'out').iterdir()]}")

        # 2. A declared geometry-only run is not refused for lack of
        #    evidence, and its record marks it.
        t = stage(root / "geomonly")
        rec, exc = run_apply(t, ops, geometry_only=True)
        # Every operation on this fixture is declined on geometry, so the
        # record travels on the exception. The evidence state is read from
        # whichever shape is returned, as a consumer has to read it.
        got = rec if rec is not None else getattr(exc, "record", {}) or {}
        check("a declared geometry-only run is not refused for lack of "
              "evidence", not isinstance(exc, E.EvidenceError),
              f"{type(exc).__name__ if exc else 'returned a record'}")
        check("a geometry-only run records that the data was not consulted",
              got.get("density_assessed") is False
              and bool(got.get("density_not_assessed_because")),
              f"density_assessed={got.get('density_assessed')}")

        # 3. Both at once is a contradiction and is refused. Neither
        #    argument takes precedence.
        t = stage(root / "both")
        rec, exc = run_apply(t, ops, sf=str(t / "in" / "data.mtz"),
                             geometry_only=True)
        check("asking for both evidence and no evidence is refused",
              isinstance(exc, E.EvidenceError),
              f"{type(exc).__name__ if exc else 'returned a record'}")

        # 4. A map of another crystal is refused rather than sampled.
        t = stage(root / "wrongxtal")
        import depverdict.geometry.fix as F
        real_maps = F.D.Maps
        F.D.Maps = lambda path, **kw: FlatMap(of_this_crystal=False,
                                              path=path)
        try:
            rec, exc = run_apply(t, ops, sf=str(t / "in" / "data.mtz"))
        finally:
            F.D.Maps = real_maps
        check("a map of another crystal is refused before anything is "
              "sampled", isinstance(exc, E.EvidenceError),
              f"{type(exc).__name__ if exc else 'returned a record'}")

        # 5. The density condition is reached and decides. The same model
        #    and the same operations are run against two controlled maps.
        #    Every operation on this fixture is declined either way, so
        #    what differs is the reason, because the density condition is
        #    evaluated before the geometric ones. With ordered density no
        #    decline names the density. With empty density every decline
        #    that reaches the condition does.
        def reasons(exc, rec):
            r = rec if rec is not None else (getattr(exc, "record", {}) or {})
            rows = r.get("operations_declined") or r.get("declined") or []
            return [str(d.get("declined", "")) for d in rows] or [str(exc)]

        t = stage(root / "ordered")
        F.D.Maps = lambda path, **kw: FlatMap(sigma=2.5, path=path)
        try:
            ok_rec, ok_exc = run_apply(t, ops, sf=str(t / "in" / "data.mtz"))
        finally:
            F.D.Maps = real_maps
        ok_reasons = reasons(ok_exc, ok_rec)
        check("with ordered density no decline names the density",
              ok_reasons and not any("density" in r.lower()
                                     for r in ok_reasons),
              f"{sum('density' in r.lower() for r in ok_reasons)} of "
              f"{len(ok_reasons)} name it")

        t = stage(root / "empty")
        F.D.Maps = lambda path, **kw: FlatMap(sigma=0.1, path=path)
        try:
            bad_rec, bad_exc = run_apply(t, ops,
                                         sf=str(t / "in" / "data.mtz"))
        finally:
            F.D.Maps = real_maps
        bad_reasons = reasons(bad_exc, bad_rec)
        # Not every decline names the density. An operation that cannot
        # be constructed, such as a carbonyl rotation for which no angle
        # satisfies both ends, is refused inside its own handler before
        # any atom moves, so there is nothing to sample and the density
        # condition is not reached. The declines naming the density go
        # from none to at least one on the same request, and at least one
        # decline does not name it.
        n_ok = sum("density" in r.lower() for r in ok_reasons)
        n_bad = sum("density" in r.lower() for r in bad_reasons)
        check("with empty density the declines name it, and with ordered "
              "density none do",
              n_ok == 0 and n_bad > 0,
              f"ordered {n_ok} of {len(ok_reasons)}, "
              f"empty {n_bad} of {len(bad_reasons)}")
        check("an operation refused before any atom moves never reaches "
              "the density condition", n_bad < len(bad_reasons),
              f"{n_bad} of {len(bad_reasons)} reached it, which would mean "
              f"the earlier refusals had been bypassed")
        check("the reason differs between the two maps on one request",
              ok_reasons != bad_reasons,
              "the two runs declined for the same reasons")

        # The bond and angle operations at a standard amino acid are the
        # zone refinement's, whose density decides nothing and which this
        # controlled map cannot drive: it carries no map coefficients to
        # refine against. They are excluded from the comparison above
        # visibly. Each is listed as not run with its reason, their number
        # is the number of such operations in the request, and every
        # operation is accounted for once.
        st_fx = gemmi.read_structure(str(MODEL))
        st_fx.setup_entities()
        chains_fx = {c.name: c for c in st_fx[0]}

        def at_a_standard_residue(o):
            c = chains_fx.get(str(o.get("chain")))
            r = next((r for r in (c or []) if r.seqid.num == o.get("seqid")
                      and (r.seqid.icode or "").strip()
                      == (o.get("icode") or "").strip()), None)
            return r is not None and fix.standard_polymer_residue(c, r)

        n_zone = sum(1 for o in ops if (o.get("op") or "") in fix.ZONE_KINDS
                     and at_a_standard_residue(o))
        for label, rec_, exc_ in (("ordered", ok_rec, ok_exc),
                                  ("empty", bad_rec, bad_exc)):
            got = (rec_ if rec_ is not None
                   else (getattr(exc_, "record", {}) or {}))
            nr = got.get("operations_not_run") or []
            n_all = (len(got.get("operations_applied") or [])
                     + len(got.get("operations_declined") or []) + len(nr))
            check(f"with {label} density the {n_zone} zone operation(s) are "
                  f"listed as not run, each with its reason",
                  len(nr) == n_zone
                  and all(str(x.get("could_not_run") or "").strip()
                          for x in nr),
                  f"{len(nr)} listed against {n_zone}")
            check(f"with {label} density every one of the {len(ops)} "
                  f"operation(s) is applied, declined or not run, once",
                  n_all == len(ops), f"{n_all} accounted for")

        # 7. The candidate is staged and renamed into place only once the
        #    final pass is clean, so no staged file is left behind.
        t = stage(root / "staging")
        F.D.Maps = lambda path, **kw: FlatMap(sigma=2.5, path=path)
        try:
            run_apply(t, ops, sf=str(t / "in" / "data.mtz"))
        finally:
            F.D.Maps = real_maps
        left = sorted(p.name for p in (t / "out").glob(".candidate.*"))
        check("no staged candidate is left behind", not left, f"{left}")

    bad = [n for n, ok, _ in results if not ok]
    print(f"\n  {len(results) - len(bad)} of {len(results)} control(s) passed")
    if bad:
        print(f"  FAILED: {'; '.join(bad)}")
        return 1
    print("  a coordinate edit is measured against the data at its new "
          "coordinates, or the run declares that it was not")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
