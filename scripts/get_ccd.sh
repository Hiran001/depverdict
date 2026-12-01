#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# Fetch the wwPDB Chemical Component Dictionary: runs the fetch script the
# package carries (depverdict/data/get_ccd.sh), which an installed package
# carries too; `depverdict --doctor` prints the command for an installation.
#
# Usage: get_ccd.sh [--refresh]
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/depverdict/data/get_ccd.sh" "$@"
