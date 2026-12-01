# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Entry point for `python -m depverdict`, which runs the same `main` as
`python -m depverdict.cli`.

The server runs the command line as a subprocess for the operations that
write coordinates, so that one implementation carries out the action and
the two transports cannot drift in what they do.
"""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
