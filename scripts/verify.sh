#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# The fast gate. Runs every self-contained check and exits non-zero on failure.
#
# It is a script rather than a checklist so that an action can be chained to
# its exit status:
#
#     ./scripts/verify.sh && git commit ...
#
# Exit 0 every step that ran passed, 1 a step failed, 2 no step failed and at
# least one could not complete. A step skipped for a missing dictionary,
# pytest or network is named in the summary and does not change the status.
#
# Not covered, and printed at the end of every run: the benchmarks that need
# the network (bench/benchmark_*.py), which fetch public PDB and PDB-REDO
# entries and take minutes to hours, and everything that runs REFMAC5, which
# scripts/verify_refinement.sh covers. The benchmarks are run separately, and
# each writes a JSON record under bench/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="$HERE/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
fail=0

# A step that exits 2 could not complete, which is neither a failure nor a
# pass. Counted as a failure it would refuse a correct checkout that lacks
# an input, and counted as a pass it would let an unverified figure through.
# It gets its own state, and the gate's final status is non-zero while any
# step is in it.
incomplete=""
step() {
  echo
  echo "=== $1"
  local what="$1"
  shift
  if "$@"; then
    echo "--- ok"
  else
    local rc=$?
    if [ "$rc" -eq 2 ]; then
      echo "--- COULD NOT COMPLETE (exit 2). Nothing it covers was"
      echo "    established by this run."
      incomplete="${incomplete}
  - ${what}"
    else
      echo "--- FAILED (exit $rc)"
      fail=1
    fi
  fi
}

# The untracked set is recorded before any suite runs and compared again as
# the last step, so a suite that writes scratch into the tree is named. The
# baseline file is kept outside the tree: written under scripts/ it would
# itself be reported by the comparison.
SCRATCH_BASE="$(mktemp -t depverdict_untracked_XXXXXX.json)"
trap 'rm -f "$SCRATCH_BASE"' EXIT
# Whether this gate is reachable from a commit. A pre-commit hook can be
# present, executable and run this script, and still not be reached when
# core.hooksPath points at a directory whose hook does not hand off.
#
# If the hook is unreachable it does not run this script, so this step cannot
# fire from a commit. It fires on an explicit gate run, which is where a
# routing fault can be detected from inside the project.
step "the hook git would run reaches this gate, and the check can still fail" \
     ./scripts/check_hook_reachable.sh --selftest
step "the hook git would run reaches this gate, here and now" \
     ./scripts/check_hook_reachable.sh
step "no-scratch check can still fail: planted file caught, both empty arms" \
     "$PY" scripts/check_no_scratch.py --selftest
# The coordinate guard, in both directions. The selftest plants a staged file
# of every closed format in a throwaway repository and requires each to be
# refused, requires a file in a directory created after the declaration to be
# refused as well, and requires both the tracked hook and this gate to name
# the guard.
step "coordinate guard can still refuse, and is still connected" \
     "$PY" -I scripts/guard_coordinates.py --selftest
# The same guard against this index. On an explicit gate run the index is
# usually empty, which the guard reports as having examined nothing. The
# refusal is established by the selftest above.
step "no undeclared coordinate, reflection or map file is staged here" \
     "$PY" -I scripts/guard_coordinates.py
step "untracked baseline, before any suite runs" \
     "$PY" scripts/check_no_scratch.py --baseline "$SCRATCH_BASE"

# The ligand half needs the wwPDB Chemical Component Dictionary, which CCP4
# ships and which the installed package does not download. Without it those
# checks cannot run, which is neither a pass nor a failure, so they are
# skipped and named in the summary.
if "$PY" -c 'import sys; sys.path.insert(0, "."); from depverdict.ligand import ccd; ccd.shared()' >/dev/null 2>&1; then
  HAVE_CCD=1
else
  HAVE_CCD=0
fi

# The cohort figures. bench/recount_cohort_rates.py recomputes
# cohort_rates.json from the committed artefacts, so the derived record
# cannot lag its input, and refuses a figure quoted in shipped source that
# the artefacts do not support, so it covers the prose as well as the record.
# --self-test plants figures the artefacts do not support and requires each
# one to be refused, in the same invocation as the source check, so the
# recount runs once. The self-test adds about eight seconds.
step "cohort rates agree with the artefacts, and the check still refuses a planted figure" \
     "$PY" -I bench/recount_cohort_rates.py --self-test
step "regenerate the protein fixture" "$PY" tests/make_synthetic.py
step "deposition regression suite" "$PY" tests/test_suite.py
step "numbers controls: the quantity counted is the quantity named" "$PY" tests/test_numbers.py
step "metadata controls: REQUIRED means it actually blocks" "$PY" tests/test_metadata.py
step "ion provenance controls: the rationale bounds the warning" "$PY" tests/test_ion_provenance.py
step "seqres controls: each entity against its own chains" "$PY" tests/test_seqres.py
step "r-factor controls: no unsourced expectation" "$PY" tests/test_r_factors.py
step "chain grouping controls: aligned by residue number" "$PY" tests/test_chains_grouped.py
step "coverage controls: a check that could not run is not a pass" "$PY" tests/test_coverage.py
step "atom connectivity: a hole fires and a truncation does not" "$PY" tests/test_atom_connectivity.py
step "chain connectivity: the declared bond, not the disordered gap" "$PY" tests/test_chain_connectivity.py
step "close contacts: nothing above INFO, at any bar" "$PY" tests/test_close_contacts.py
step "cell and symmetry controls: the group, not its spelling" "$PY" tests/test_cell_symmetry.py
step "data controls: free set and resolution" "$PY" tests/test_data.py
step "consistency controls: paired R factors" "$PY" tests/test_consistency.py
step "dictionary currency: the copy in use is named and dated" "$PY" tests/test_ccd_currency.py
step "reflection controls: both input formats, and a conversion asserted" "$PY" tests/test_reflections.py
step "fixture portability: a committed fixture a clone can read" "$PY" tests/test_fixture_portability.py
step "mutation coverage record: still a result about this registry" "$PY" tests/test_mutation_coverage_record.py
# The mutation has to disable the check it names. The scan raises when its
# edit matches nothing, so a mutation that does not apply is NOT MUTATED
# rather than SURVIVED. That establishes that the text changed, not that the
# check was disabled, and a survivor means "nothing depends on this check"
# only if it was. This step establishes the second for every registered
# check.
step "the mutation disables the check it names, for every registered check" \
     "$PY" bench/verify_mutation_is_effective.py --all
# The README figure gate, in both directions. The selftest plants a README
# with no scanned section, one with an undeclared figure, and one whose
# figure disagrees with its source, and requires each to be refused.
step "README figure gate can still refuse: absent subject, undeclared figure" \
     "$PY" -I scripts/check_readme_figures.py --selftest
step "README figures still agree with what produced them" "$PY" scripts/check_readme_figures.py
step "the generated capability reference is current" "$PY" scripts/gen_capabilities.py --check
step "the cohort figures agree with their record" "$PY" scripts/check_cohort_figures.py
# The orphan check, in both directions. The selftest plants an orphan, an
# inventory naming it and an entry point nothing invokes. It requires the
# orphan to be reported with and without the inventory, and the entry point
# to be reported, so that a clean verdict from the step after it is
# informative.
step "orphan check can still report: planted orphan, inventory, entry point" \
     "$PY" -I scripts/check_no_orphans.py --selftest
step "every tracked file is reachable or declared" "$PY" scripts/check_no_orphans.py

# Whether any suite would void the coverage scan. The scan runs each suite
# in a sandbox holding the directories it digests and the root files, so a
# suite that reads a file outside that set fails there while passing here,
# and the scan's baseline arm then refuses to report over a failing suite.
# This step asks the question before the scan is started.
step "no suite would void the coverage scan" \
     "$PY" -I scripts/check_sandbox_safe.py
# Whether the reference data is the newest available: not how old the local
# copy is, which a file's own content answers, but whether something newer
# exists. The selftest needs no network and so is a plain step.
step "reference data currency can still refuse: every verdict branch" \
     "$PY" -I scripts/check_reference_currency.py --selftest

# The live comparison is not a plain step, because it is the only check here
# that needs the network. Exit 1 means something newer exists and is a
# failure. Exit 2 means a dataset could not be compared, which is NOT A PASS:
# it is reported in the SKIPPED list below rather than counted as a failure,
# so that a correct checkout with no network can still commit.
echo
echo "=== reference data currency: is a newer copy available"
if "$PY" -I scripts/check_reference_currency.py; then
  echo "--- ok"
else
  rc=$?
  if [ "$rc" -eq 1 ]; then
    echo "--- FAILED (exit 1). Something newer exists. Refresh it and"
    echo "    record the digest before any verdict rests on this copy."
    fail=1
  else
    echo "--- COULD NOT COMPARE (exit $rc), so reference-data currency is"
    echo "    UNESTABLISHED here. Named rather than failed, because the"
    echo "    missing input is a network or a local copy and not the code."
    skipped="${skipped:-} reference-data-currency"
  fi
fi
step "the promise patterns still fire on planted specimens" "$PY" scripts/check_promises.py --selftest
step "no document promises an outcome the package cannot deliver" "$PY" scripts/check_promises.py
step "the served write inventory is what the catalogue now says" "$PY" scripts/write_capability.py --check
step "the packaged guidance equals the root documents" "$PY" scripts/sync_guidance.py --check
step "served advice does not assert what crystallography denies" "$PY" tests/test_guidance_claims.py
step "each report reader's declared capability against what it returns" "$PY" tests/test_reader_capability.py
step "ligand geometry coverage: an excluded ligand is named, not passed" \
     "$PY" tests/test_ligand_geometry_coverage.py
step "a validation report is bound to the model it describes" "$PY" tests/test_report_matches_model.py
step "anchoring: what is held is what the density supports" "$PY" tests/test_anchor.py
if [ "$HAVE_CCD" -eq 1 ]; then
  step "regenerate the ligand fixture" \
       bash -c "'$PY' tests/make_ligand_fixture.py >/dev/null"
  step "ligand controls" "$PY" tests/test_ligands.py
  step "chirality: a pseudo-centre is silent and a real one fires" \
       "$PY" tests/test_chirality_narrowing.py
else
  echo
  echo "=== ligand fixture and ligand controls"
  echo "--- SKIPPED: no local Chemical Component Dictionary."
  echo "    Ligand chemistry, identity, restraint coverage and the edit layer"
  echo "    are therefore UNCHECKED on this machine, and depverdict itself says"
  echo "    so in its report rather than passing them silently."
  echo "    CCP4 ships it as \$CCP4/share/libcifpp/components.cif, or point"
  echo "    \$DEPVERDICT_CCD at a components.cif."
  skipped="${skipped:-} ligand-controls"
fi
# tests/test_water_sensitivity.py is not invoked here. Run bare, it builds
# its own refined model and maps with refmac5 at zero cycles, which takes
# minutes and needs CCP4, so it belongs in the slow tier with the other
# CCP4-dependent controls. Its self-contained synthetic cases build their own
# structure and are collected by the pytest step below. The slow tier is
# scripts/verify_refinement.sh, and the list it covers is printed at the end
# of this gate.
# pytest is a development dependency, not something a user of the tool needs.
# On a fresh clone without it the gate does not fail: the step is skipped and
# named, so the output says what was not checked.
if "$PY" -c 'import pytest' >/dev/null 2>&1; then
  step "pytest" "$PY" -m pytest -q
else
  echo
  echo "=== pytest"
  echo "--- SKIPPED: pytest is not installed in $PY"
  echo "    Everything it collects is also run by the two suites above, so"
  echo "    nothing here is unchecked; what is lost is the collection of the"
  echo "    self-contained water cases. Install it with:"
  echo "        $PY -m pip install pytest"
  skipped="${skipped:-} pytest"
fi
[ "$HAVE_CCD" -eq 1 ] && step "clean model has no ligand blockers" \
     "$PY" -c "
import sys
sys.path.insert(0, '.')
from depverdict.ligand.report import full_report
r = full_report('tests/ligand/ligand_clean.cif', maps='tests/ligand/ligand_maps.mtz')
assert not r['blockers'], r['blockers']
print('clean:', len(r['findings']), 'findings, 0 blocking')
"
[ "$HAVE_CCD" -eq 1 ] && step "ligand with no density blocks, and exits 1" \
     bash -c "'$PY' -m depverdict.cli tests/ligand/ligand_void.cif --ligands --maps tests/ligand/ligand_maps.mtz >/dev/null 2>&1; test \$? -eq 1"
# The assertion that the package imports no network library is not repeated
# here. tests/test_suite.py owns it and parses the imports, which a text
# search for the word cannot do, and one checker per property is kept.

# Last, because it has to see what every suite above wrote. A suite's scratch
# belongs outside the tree: depverdict, tests, scripts, bench and refs are the
# mutation-coverage scan's input set, so a product of a run inside one makes
# that record stale.
step "the suites left no new untracked file in the tree" \
     "$PY" scripts/check_no_scratch.py --compare "$SCRATCH_BASE"

echo
echo "=============================================================="
if [ "$fail" -ne 0 ]; then
  echo "SOMETHING FAILED. Nothing downstream should run."
elif [ -n "$incomplete" ]; then
  echo "NO CHECK FAILED, AND THIS RUN IS NOT A PASS."
  echo "These steps could not complete, so what they cover is"
  echo "unestablished here:${incomplete}"
  fail=2
else
  echo "ALL FAST CHECKS PASSED"
fi
if [ -n "${skipped:-}" ]; then
  echo "SKIPPED (not run, not passed):${skipped}"
fi
echo "NOT covered by this gate: the network benchmarks."
echo "  bench/benchmark_bond_perception.py   -> bench/bond_perception.json"
echo "  bench/benchmark_ligand_rscc.py       -> bench/ligand_rscc.json"
echo "  bench/benchmark_density_vs_geometry.py, benchmark_waters.py,"
echo "  benchmark_ncs.py, benchmark_unflagged_control.py"
echo
echo "NOT covered by this gate: everything that runs REFMAC5, which needs CCP4"
echo "and minutes rather than seconds. Without it the refinement path and"
echo "every water verdict that rests on density are UNCHECKED here."
echo "  scripts/verify_refinement.sh   runs all three:"
echo "    tests/test_refine_end_to_end.py   -> bench/refine_end_to_end.json"
echo "    tests/test_waters_end_to_end.py   -> bench/waters_end_to_end.json"
echo "    tests/test_water_sensitivity.py   planted-water positive control"
echo "=============================================================="
exit "$fail"
