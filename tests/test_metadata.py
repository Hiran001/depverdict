#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.metadata.required_fields and metadata.method_scope.

REQUIRED means a deposition cannot complete, so the check does not emit it
for an annotation that a released entry has been accepted without. Two
properties are controlled here:

  1. The source organism is looked for in each category the archive uses
     for it: `_entity_src_gen` for a recombinant sample, `_entity_src_nat`
     for one purified from its natural source, and `_pdbx_entity_src_syn`
     for a synthetic one. Of 220 released X-ray entries, 37 declare the
     organism outside `_entity_src_gen`: 33 under nat, 4 under syn.
  2. Severity is read from an explicit field of the requirement table, so
     that a verdict does not depend on the wording of the explanatory text.

Run: ./.venv/bin/python -I tests/test_metadata.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import metadata  # noqa: E402
from depverdict.checks.registry import REQUIRED, Context  # noqa: E402

ATOMS = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 1.000 1.000 1.000 1.00 20.00 1 A N 1
ATOM 2 C CA . ALA A 1 1 2.000 2.000 2.000 1.00 20.00 1 A CA 1
"""

SOURCES = {
    "recombinant": ("man",
                    "_entity_src_gen.pdbx_gene_src_scientific_name  'Escherichia coli'\n"
                    "_entity_src_gen.pdbx_host_org_scientific_name  'Escherichia coli'\n"),
    "natural": ("nat",
                "_entity_src_nat.pdbx_organism_scientific  'Homo sapiens'\n"),
    "synthetic": ("syn",
                  "_pdbx_entity_src_syn.organism_scientific  'synthetic construct'\n"),
    "none": ("nat", ""),
}


def build(path: pathlib.Path, kind: str, beam_source: str | None = None,
          beamline: str | None = "X06SA") -> None:
    method, block = SOURCES[kind]
    extra = ""
    if beam_source is not None:
        extra += f"_diffrn_source.source '{beam_source}'\n"
    if beamline is not None:
        extra += f"_diffrn_source.pdbx_synchrotron_beamline '{beamline}'\n"
    path.write_text(
        "data_TEST\n_entry.id TEST\n"
        "_exptl.method 'X-RAY DIFFRACTION'\n"
        f"_entity.id 1\n_entity.src_method {method}\n"
        "_exptl_crystal_grow.pdbx_details 'PEG 4000'\n"
        "_diffrn_radiation_wavelength.wavelength 0.9795\n"
        + extra +
        "_diffrn_detector.detector PIXEL\n"
        "_diffrn.ambient_temp 100\n"
        + block + "#\n" + ATOMS)


# Experimental methods, and whether this package covers them. The package
# covers X-ray crystallography only, so for any other method the correct
# behaviour is to decline: metadata.method_scope states that the entry is out
# of scope, and metadata.required_fields demands no X-ray-only annotation. An
# entry that states no method is covered, that being the archive's
# overwhelming majority and the only kind this package claims to read.
#
# An X-ray-only annotation demanded of a method that cannot carry one is a
# finding against correct work: a neutron experiment has no X-ray wavelength,
# an electron-microscopy entry has no crystallisation drop and no synchrotron
# beamline.
METHOD_SCOPE = {
    "X-RAY DIFFRACTION": True,
    "NEUTRON DIFFRACTION": False,
    "FIBER DIFFRACTION": False,
    "POWDER DIFFRACTION": False,
    "ELECTRON MICROSCOPY": False,
    "ELECTRON CRYSTALLOGRAPHY": False,
    "SOLUTION NMR": False,
    None: True,                      # _exptl.method absent
}

# The methods on which a correct scope decision differs from the wider
# boolean below, which are therefore the ones that separate the two. They
# are named here and asserted in control 12: 3 of the 8 cases discriminate.
DISCRIMINATING = ("NEUTRON DIFFRACTION", "FIBER DIFFRACTION",
                  "POWDER DIFFRACTION")


def build_method(path: pathlib.Path, method: str | None) -> None:
    """A minimal entry declaring one experimental method, or none.

    Every X-ray-only annotation is omitted. With them present no
    requirement would be demanded of any method, and the scope controls
    would pass whatever the scope decision was. Omitting them makes a
    wrongly in-scope method raise a demand that the assertions can see.
    """
    head = f"_exptl.method '{method}'\n" if method else ""
    path.write_text(
        "data_TEST\n_entry.id TEST\n" + head +
        "_entity.id 1\n_entity.src_method man\n"
        "_entity_src_gen.pdbx_gene_src_scientific_name 'Escherichia coli'\n"
        "#\n" + ATOMS)


def wider_boolean(ctx) -> bool:
    """A scope test that reads any non-electron DIFFRACTION entry as X-ray.

    `and` binds tighter than `or`, so the third arm stands alone and
    NEUTRON, FIBER and POWDER DIFFRACTION all satisfy it. It is the negative
    control for the scope controls: every assertion about an out-of-scope
    method must fail against it, for the methods named in DISCRIMINATING.
    """
    m = metadata.experimental_method(ctx)
    return (not m) or "X-RAY" in m or "DIFFRACTION" in m and "ELECTRON" not in m


def declining_boolean(ctx) -> bool:
    """A scope test that covers nothing.

    The negative control in the other direction. Declining everything
    satisfies every out-of-scope assertion at once, so this arm requires the
    in-scope assertions to fail against a decision that covers no method.
    """
    return False


def scope_violations(d: pathlib.Path, method: str | None,
                     in_scope: bool) -> list[str]:
    """Why this method's scope handling is wrong, or an empty list.

    Both halves are asserted for every method, because either alone is
    satisfiable by a decision that is wrong in the other: a silent scope
    note with no demands raised says nothing about why, and a scope note
    that fires while the X-ray requirements still run tells a depositor the
    entry is out of scope in one line and demands X-ray annotation in the
    next.
    """
    label = method or "no _exptl.method stated"
    f = d / "scope.cif"
    build_method(f, method)
    st = gemmi.read_structure(str(f))
    ctx = Context(model_path=str(f), st=st, cif=Cif(str(f)))
    scope = metadata.method_scope(ctx)
    req = metadata.required_fields(ctx)
    demands = [x.summary for x in req if "is not recorded" in x.summary]
    passline = [x.summary for x in req if "annotations present" in x.summary]
    bad = []
    if in_scope:
        if scope:
            bad.append(f"out-of-scope note fired on {label}: "
                       f"{scope[0].summary}")
        # The in-scope arm has to be shown to run, not only to stay quiet.
        if not demands:
            bad.append(f"no X-ray annotation demanded of {label} though "
                       f"the fixture carries none of them")
    else:
        if len(scope) != 1:
            bad.append(f"{len(scope)} out-of-scope notes for {label}, "
                       f"expected 1")
        elif method not in scope[0].summary:
            bad.append(f"the note for {label} does not name the method: "
                       f"{scope[0].summary}")
        if demands:
            bad.append(f"{len(demands)} X-ray annotation(s) demanded of "
                       f"{label}: {'; '.join(demands)}")
        if passline:
            # A pass line over requirements that were never evaluated states
            # coverage this run does not have.
            bad.append(f"a pass line claims annotation coverage for "
                       f"{label}: {passline[0]}")
    return bad


def findings(path: pathlib.Path):
    st = gemmi.read_structure(str(path))
    return metadata.required_fields(
        Context(model_path=str(path), st=st, cif=Cif(str(path))))


def main() -> int:
    fails = []
    checks = 0
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)

        # 1 to 3. The organism is declared, in each of the three categories
        # the archive actually uses. None may produce a source-organism
        # finding.
        for kind in ("recombinant", "natural", "synthetic"):
            f = d / f"{kind}.cif"
            build(f, kind)
            out = [x for x in findings(f) if "source organism" in x.summary]
            checks += 1
            ok = not out
            print(f"  {'PASS' if ok else 'FAIL'}  {kind} sample: organism "
                  f"declared, no source-organism finding")
            if not ok:
                fails.append(f"{kind}: {out[0].severity} {out[0].summary}")

        # 4. The control must be able to fail: an entry declaring the organism
        # nowhere still gets REQUIRED.
        f = d / "none.cif"
        build(f, "none")
        out = [x for x in findings(f) if "source organism" in x.summary]
        checks += 1
        ok = len(out) == 1 and out[0].severity == REQUIRED
        print(f"  {'PASS' if ok else 'FAIL'}  an entry with no organism in any "
              f"category is REQUIRED")
        if not ok:
            fails.append("missing organism not reported as REQUIRED")

        # 5. A sample never expressed in a host is not asked for one.
        f = d / "natural.cif"
        out = [x for x in findings(f)
               if "expression host is not recorded" in x.summary]
        checks += 1
        ok = not out
        print(f"  {'PASS' if ok else 'FAIL'}  a natural-source sample is not "
              f"asked for an expression host")
        if not ok:
            fails.append("expression host demanded of a non-recombinant sample")

        # 6. Severity is read from an explicit field of the table, so the
        # verdict does not depend on the wording of the explanatory text.
        checks += 1
        bad = [k for k, v in metadata.REQUIRED_ITEMS.items()
               if "severity" not in v]
        ok = not bad
        print(f"  {'PASS' if ok else 'FAIL'}  every requirement carries an "
              f"explicit severity field")
        if not ok:
            fails.append(f"no explicit severity on: {bad}")

        # 7. REQUIRED is reserved for what genuinely blocks. Any item a
        # released entry has been accepted without cannot be REQUIRED.
        checks += 1
        # The experimental method is stated by all 200 released cohort
        # entries (bench/cohort_rates.json), so no released entry was
        # accepted without it.
        over = [k for k, v in metadata.REQUIRED_ITEMS.items()
                if v["severity"] == REQUIRED
                and k not in ("source organism", "experimental method")]
        ok = not over
        print(f"  {'PASS' if ok else 'FAIL'}  REQUIRED is not claimed for items "
              f"released entries lack")
        if not ok:
            fails.append(f"REQUIRED claimed for: {over}")

        # 8. A home source has no synchrotron beamline, so asking for one is
        #    not a missing annotation. Of 220 released entries, all 141
        #    collected at a synchrotron recorded it; the 78 that did not were
        #    60 rotating anode, 17 with no source stated and 1 sealed tube.
        f = d / "anode.cif"
        build(f, "recombinant", beam_source="ROTATING ANODE", beamline=None)
        out = [x for x in findings(f)
               if "beamline is not recorded" in x.summary]
        checks += 1
        ok = not out
        print(f"  {'PASS' if ok else 'FAIL'}  a rotating-anode experiment is not "
              f"asked for a synchrotron beamline")
        if not ok:
            fails.append("beamline demanded of a home source")

        # 9. The control must be able to fire: synchrotron data with no
        #    beamline recorded is still reported.
        f = d / "synch_nobeam.cif"
        build(f, "recombinant", beam_source="SYNCHROTRON", beamline=None)
        out = [x for x in findings(f)
               if "beamline is not recorded" in x.summary]
        checks += 1
        ok = len(out) == 1
        print(f"  {'PASS' if ok else 'FAIL'}  synchrotron data with no beamline "
              f"recorded is still reported")
        if not ok:
            fails.append("missing beamline not reported for synchrotron data")

        # 10. A count of what was checked must not include what was skipped.
        #     "all 7 present" when two did not apply states a check that never
        #     ran as a pass.
        f = d / "anode_ok.cif"
        build(f, "natural", beam_source="ROTATING ANODE", beamline=None)
        out = [x for x in findings(f) if x.severity != REQUIRED]
        checks += 1
        ok = any("not applicable to this experiment" in x.summary and
                 "all 7" not in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  the pass line reports what was "
              f"checked and names what was skipped")
        if not ok:
            fails.append(f"skip accounting: {[x.summary[:70] for x in out]}")

        # 11. Scope, one control per method. An X-ray-only annotation is
        #     either demanded of a method that can carry one, or the entry is
        #     declared out of scope and none is demanded.
        for method, in_scope in METHOD_SCOPE.items():
            bad = scope_violations(d, method, in_scope)
            checks += 1
            # The conditional is computed before the f-string. A
            # replacement field spanning a newline is Python 3.12 syntax
            # (PEP 701), and this package declares support from 3.11, where
            # a file using it does not parse and pytest collection fails.
            scope_note = ("X-ray annotation is required" if in_scope
                          else "declared out of scope, no X-ray "
                               "annotation required")
            print(f"  {'PASS' if not bad else 'FAIL'}  "
                  f"{method or 'no _exptl.method stated'}: {scope_note}")
            if bad:
                # Every violation, not the first. The two halves fail for
                # different reasons and the demanded annotation is the half a
                # depositor sees.
                fails.append(" | ".join(bad))

        # 12. The scope controls must fail against a boolean that reads any
        #     non-electron DIFFRACTION entry as X-ray. Three of the eight
        #     cases separate the two booleans, those in DISCRIMINATING. The
        #     other five satisfy both, so they constrain a future widening
        #     without discriminating between these two.
        saved = metadata.is_xray
        try:
            metadata.is_xray = wider_boolean
            caught = [m for m, sc in METHOD_SCOPE.items()
                      if scope_violations(d, m, sc)]
        finally:
            metadata.is_xray = saved
        checks += 1
        missed = [m for m in DISCRIMINATING if m not in caught]
        ok = not missed
        print(f"  {'PASS' if ok else 'FAIL'}  a wider DIFFRACTION boolean is "
              f"caught on {len(caught)} of {len(METHOD_SCOPE)} methods, "
              f"including all {len(DISCRIMINATING)} that separate the two: "
              f"{', '.join(caught) or 'none'}")
        if not ok:
            fails.append(f"a wider DIFFRACTION boolean passes these controls "
                         f"on: {missed}")

        # 13. And against a boolean that declines every method, which would
        #     otherwise satisfy every out-of-scope assertion at once.
        saved = metadata.is_xray
        try:
            metadata.is_xray = declining_boolean
            caught = [m for m, sc in METHOD_SCOPE.items()
                      if scope_violations(d, m, sc)]
        finally:
            metadata.is_xray = saved
        checks += 1
        want = [m for m, sc in METHOD_SCOPE.items() if sc]
        missed = [m for m in want if m not in caught]
        ok = not missed
        print(f"  {'PASS' if ok else 'FAIL'}  a boolean covering no method is "
              f"caught on all {len(want)} in-scope case(s) of "
              f"{len(METHOD_SCOPE)}")
        if not ok:
            fails.append(f"a boolean covering nothing passes these controls "
                         f"on: {missed}")

    print(f"\n  {checks - len(fails)} of {checks} metadata controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether the wwPDB would in fact "
          "reject a file missing the source organism. The policy requires the "
          "information; it does not itemise tags, and no machine-readable "
          "OneDep requirement list was available. The severity rule used here "
          "is that a released entry lacking an item proves the item does not "
          "block. And the scope controls cover one method string per "
          "entry: an entry declaring two methods, one of them X-ray, "
          f"is not among the {len(METHOD_SCOPE)} cases here.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
