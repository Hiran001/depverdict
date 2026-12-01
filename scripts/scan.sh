#!/bin/bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# The only supported way to run the mutation coverage scan.
#
# The scan's answer is meaningless under two conditions, and both are
# cheap to rule out before the expensive phase:
#
#   1. a suite that does not pass on an unmutated copy. Every mutation
#      then reports killed, including by suites that never touch the
#      mutated check. The scan detects this in its baseline phase,
#      which costs one sandbox, but only once the whole run has begun.
#
#   2. the input set changing while the scan runs. The record is keyed
#      on a digest taken before the first mutation, so a file written
#      during the run makes the figure a measurement of no single tree.
#      A regenerated file counts: nothing distinguishes it from an edit.
#
# The script therefore regenerates first and requires a fixed point,
# runs the baseline alone, and only then mutates. Each step gates the
# next on its exit status, so the expensive phase cannot start over a
# tree that would make its answer meaningless. The fixed point is
# established for the regenerators named in GEN, over the three files
# hash_them reads.
#
# Usage: scripts/scan.sh [extra args passed to the scan]
set -o pipefail
cd "$(dirname "$0")/.." || exit 2
PY=./.venv/bin/python

echo "== 1. regenerators, run twice: a fixed point is the only evidence"
echo "      that nothing will move under the scan"
GEN=(write_capability sync_guidance)
hash_them() { sha256sum AGENT_BRIEF.md depverdict/guidance/AGENT_BRIEF.md \
                README.md 2>/dev/null | awk '{print $1}' | tr '\n' ' '; }
for g in "${GEN[@]}"; do $PY -I "scripts/$g.py" >/dev/null 2>&1; done
H1=$(hash_them)
for g in "${GEN[@]}"; do $PY -I "scripts/$g.py" >/dev/null 2>&1; done
H2=$(hash_them)
if [ "$H1" != "$H2" ]; then
  echo "NOT A PASS: a second regeneration changed the tree, so it is not"
  echo "at a fixed point and a scan started now would be voided by its"
  echo "own input set moving. Run the regenerators until they settle."
  exit 2
fi
echo "   fixed point confirmed"

echo
echo "== 2. baseline alone: every suite, unmutated, one sandbox"
if ! $PY -I bench/measure_mutation_coverage.py --baseline-only; then
  echo
  echo "NOT A PASS: the baseline did not hold, so the full scan would be"
  echo "void. Nothing was mutated and no coverage figure exists. Fix the"
  echo "suites named above first; the forty minutes is not spent."
  exit 1
fi

echo
echo "== 3. the measurement"
find depverdict tests bench scripts -name "__pycache__" -type d \
  -exec rm -rf {} + 2>/dev/null
exec $PY -I bench/measure_mutation_coverage.py "$@"
