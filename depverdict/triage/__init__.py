# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every flag a report reader returns, placed in exactly one outcome.

How much of the report was read is a separate denominator, supplied by the
PDF reader and UNMEASURED with the XML. `run.READER_CAPABILITY` states what
each reader can account for.
"""
from .run import (OUTCOMES, READER_CAPABILITY,           # noqa: F401
                  denominator_lines, triage)
