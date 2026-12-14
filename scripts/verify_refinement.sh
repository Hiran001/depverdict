#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# The slow tier: everything that runs REFMAC5.
#
# Separate from scripts/verify.sh because these controls need CCP4 and take
# minutes, which would make the fast gate too slow to run on every commit.
# The fast gate prints this file's name among what it does not cover, so the
# coverage of each tier is stated in its output.
#
# Each control reports NOT RUN and exits 3 when refmac5 cannot be found. That
# is distinct from a failure and from a pass: a refinement control that
# reached no refinement program has established nothing.
#
# Exit 0 every control passed, 1 at least one failed, 3 none failed and at
# least one did not run.
set -u
cd "$(dirname "$0")/.." || exit 2
PY=./.venv/bin/python
[ -x "$PY" ] || PY=python3

# Every CCP4 and Phenix program a control starts is ended, together with
# every process it started, after at most this many seconds
# (depverdict.process_tree). These controls refine deposited entries, so
# the cap is wider than the 600 s tests/conftest.py sets for the pytest
# suites. A value already set in the environment is kept.
DEPVERDICT_PROGRAM_TIME_LIMIT="${DEPVERDICT_PROGRAM_TIME_LIMIT:-1800}"
export DEPVERDICT_PROGRAM_TIME_LIMIT

fail=0
notrun=0

step() {
  name="$1"; shift
  echo
  echo "=== $name"
  "$@"
  rc=$?
  if [ "$rc" -eq 3 ]; then
    echo "--- NOT RUN (exit 3). Nothing was established."
    notrun=$((notrun + 1))
  elif [ "$rc" -ne 0 ]; then
    echo "--- FAILED (exit $rc)"
    fail=$((fail + 1))
  fi
  return 0
}

# Self-test of this script's own accounting, run with
# DEPVERDICT_VERIFY_SELFTEST=1. The NOT RUN branch has to exit non-zero, or a
# tier that reached no refinement program would read as a pass. That branch
# cannot be reached on a machine where refmac5 is present, since find_refmac
# also looks at a fixed path, so the accounting is exercised directly with
# stubs.
if [ "${DEPVERDICT_VERIFY_SELFTEST:-0}" = "1" ]; then
  fail=0; notrun=0
  step "a control that passes" true
  step "a control that reports NOT RUN" sh -c 'exit 3'
  step "another that passes" true
  echo
  echo "accounting: fail=$fail notrun=$notrun"
  [ "$fail" -eq 0 ] || { echo "SELF-TEST FAILED: a passing control counted as a failure"; exit 1; }
  [ "$notrun" -eq 1 ] || { echo "SELF-TEST FAILED: NOT RUN was not counted"; exit 1; }
  echo "SELF-TEST: one NOT RUN among two passes exits 3, not 0"
  exit 3
fi

echo "=============================================================="
echo "slow tier: the refinement path. Needs CCP4."
"$PY" -I -c 'import sys; sys.path.insert(0, "."); \
from depverdict.refine import refmac; \
print("  refmac5:", refmac.find_refmac())' 2>/dev/null \
  || echo "  refmac5: NOT FOUND. Every control below will report NOT RUN."

# The fixture is selected by a stated rule and is regenerated here so the
# controls cannot run against a choice made under a different rule.
step "select the fixtures" "$PY" -I tests/pick_refine_fixture.py
step "refinement, end to end" "$PY" -I tests/test_refine_end_to_end.py
step "water triage and pruning, end to end" "$PY" -I tests/test_waters_end_to_end.py
step "annotation carried across a refinement" "$PY" -I tests/test_carry_annotation.py
step "water triage, planted-water positive control" \
     "$PY" -I tests/test_water_sensitivity.py

echo
echo "=============================================================="
if [ "$fail" -ne 0 ]; then
  echo "FAILED: $fail control file(s)"
elif [ "$notrun" -ne 0 ]; then
  echo "NOT RUN: $notrun control file(s). This is not a pass."
else
  echo "all refinement controls passed"
fi
echo
echo "WHAT THIS TIER DOES NOT CHECK: whether a refinement improved a model, or"
echo "whether any water verdict is correct. R-work is the fitted objective and"
echo "added parameters can lower it without the model being closer to the"
echo "truth; R-free is computed on withheld reflections and can move either"
echo "way, so neither direction settles it. No ground truth exists for a"
echo "modelled water. What is checked is that the paths run, that their"
echo "numbers are read from the program's own output, and that their"
echo "guarantees about inputs and ligands hold on deposited structures."
echo "=============================================================="
# NOT RUN is not success: it exits 3 so a caller cannot read it as a pass.
[ "$fail" -ne 0 ] && exit 1
[ "$notrun" -ne 0 ] && exit 3
exit 0
