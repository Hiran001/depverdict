#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# One command from a fresh clone to a working, connected tool.
#
# No API key is requested and none is needed: depverdict stores no credential,
# and an MCP client handles its own.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

PY="${PYTHON:-python3}"
echo "==> Python: $($PY -V)"
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)'; then
  echo "!! Python 3.11 or newer is required."; exit 1
fi

echo "==> creating virtualenv at $HERE/.venv"
"$PY" -m venv .venv
./.venv/bin/pip -q install --upgrade pip
echo "==> installing depverdict and its dependencies"
# depverdict is installed as a package (`pip install -e .` below) rather than
# run from the source directory, so the `depverdict` command works from the
# directory that holds the data.
./.venv/bin/pip -q install gemmi numpy mcp
# pytest is a development dependency. It is installed because this script
# runs the test gate, which uses it and reports its absence otherwise.
./.venv/bin/pip -q install pytest || echo "   (pytest not installed: the gate will say so and skip it)"
# Optional. Needed to resolve a SMILES to a CCD code, which needs an InChIKey
# computed from it, and for ligand stereochemistry (stereoisomer, hand, the
# rebuild of an inverted center). Without it those are reported as not
# assessed and the rest runs. Not fatal if it will not install: a wheel is
# not available for every platform and Python version.
./.venv/bin/pip -q install rdkit || echo "   (rdkit not installed: SMILES to CCD-code resolution and ligand stereochemistry will be unavailable, everything else works)"
./.venv/bin/pip -q install -e .

echo "==> running every self-contained check on synthetic data"
# The fast gate rather than one suite, so a fresh clone exercises the ligand
# controls too and the installer fails when they fail. `set -o pipefail` is on
# above, so a non-zero status survives the pipe to tail. The gate also prints
# what it did not cover.
./scripts/verify.sh | tail -14

echo
./.venv/bin/depverdict --doctor || true
echo
./.venv/bin/depverdict --register

cat <<MSG

==> installed.

Three ways to use it, in increasing order of setup:

  1. Straight away, no AI, no configuration. Works from ANY directory:
       $HERE/.venv/bin/depverdict MODEL.cif --sf DATA.mtz

  2. With an assistant you already have, nothing to configure:
       $HERE/.venv/bin/depverdict --brief MODEL.cif --sf DATA.mtz
     then paste the output into it.

  3. Wired into an MCP client, so the assistant can run the checks itself:
     use the command printed above.

MSG
