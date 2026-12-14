# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Settings every suite collected by pytest runs under.

Every CCP4 and Phenix program a test starts, REFMAC among them, has a
time limit of at most `PROGRAM_TIME_LIMIT` seconds, applied through
`DEPVERDICT_PROGRAM_TIME_LIMIT` (`depverdict.process_tree.time_limit`). At
that limit the program and every process it started are ended. The
variable is exported here rather than patched in, so that a test which
runs the command line in a child interpreter passes it on as well.

600 s is the coverage scan's limit for a whole suite (`SUITE_TIMEOUT` in
bench/measure_mutation_coverage.py), so no single program in a test is
allowed longer than a suite is. A value already set in the environment is
kept.
"""
import os

#: Seconds any one CCP4 or Phenix program may run in a test.
PROGRAM_TIME_LIMIT = 600

os.environ.setdefault("DEPVERDICT_PROGRAM_TIME_LIMIT", str(PROGRAM_TIME_LIMIT))
