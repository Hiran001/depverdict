#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# Fetch the wwPDB Chemical Component Dictionary, for a machine without CCP4
# or with an old copy.
#
# components.cif is public reference data published by the wwPDB: the
# dictionary the archive validates every deposition against, about 113 MB
# compressed and 500 MB unpacked. The download sends no user file and uses
# no credential.
#
# This is a separate setup script, run deliberately. It is shipped inside
# the package as data, so an installed copy carries it, and `depverdict
# --doctor` prints the command that runs it on this installation. Nothing
# in the package runs it, and the package imports no network library,
# which tests/test_suite.py asserts. scripts/get_ccd.sh in a checkout runs
# this file.
#
# A CCP4 installation already provides a dictionary, at
# $CCP4/share/libcifpp/components.cif. That copy is a snapshot of CCP4's own
# release cycle, and depverdict uses whichever available copy defines the most
# components. scripts/get_ccd.py is the same operation for any platform.
#
# The file is written to ${XDG_CACHE_HOME:-$HOME/.cache}/depverdict. depverdict's
# own search reads $HOME/.cache/depverdict/components.cif, so where
# XDG_CACHE_HOME points elsewhere the copy is selected by setting
# DEPVERDICT_CCD to its path.
#
# Usage: get_ccd.sh [--refresh]
set -euo pipefail

DEST="${XDG_CACHE_HOME:-$HOME/.cache}/depverdict"
CIF="$DEST/components.cif"
URL="https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
MIRROR="https://files.rcsb.org/pub/pdb/data/monomers/components.cif.gz"

REFRESH=0
if [ "${1:-}" = "--refresh" ]; then REFRESH=1; fi

# The completeness assertion runs on both paths, the download and the copy
# already present. A copy on disk has unknown provenance: an interrupted run
# leaves a partial file, and a proxy can save an error page under a .cif
# name. Either would make ligand lookups miss, so the presence of a file is
# not taken as completeness.
assert_complete() {
  local n
  n=$(grep -c '^data_' "$1" || true)
  if [ "${n:-0}" -lt 30000 ]; then
    echo "!! $1 has only ${n:-0} components, which is not a complete"
    echo "   dictionary (expect roughly 50,000). It is truncated, or it is an"
    echo "   error page saved with a .cif name."
    echo "   Re-run with --refresh to replace it."
    return 1
  fi
  echo "components: $n"
  return 0
}

if [ -s "$CIF" ] && [ "$REFRESH" -eq 0 ]; then
  echo "already present: $CIF"
  if ! assert_complete "$CIF"; then
    exit 1
  fi
  # The age is reported because a component released after this copy was
  # built reads as absent from it.
  if built=$(date -r "$CIF" +%Y-%m-%d 2>/dev/null); then
    days=$(( ( $(date +%s) - $(date -r "$CIF" +%s) ) / 86400 ))
    echo "built: $built (${days} days ago)"
    if [ "$days" -gt 90 ]; then
      echo "NOTE: this copy is over 90 days old. A component released since"
      echo "      then will read as absent. Re-run with --refresh to update."
    fi
  fi
  echo "Re-run with --refresh to replace it."
  exit 0
fi

if [ "$REFRESH" -eq 1 ]; then
  echo "==> --refresh: replacing any existing copy at $CIF"
  rm -f "$CIF"
fi

mkdir -p "$DEST"
echo "==> downloading the wwPDB Chemical Component Dictionary (about 113 MB)"
echo "    to $CIF"
echo "    This is public reference data. Nothing of yours is sent."

fetch() {
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    echo "!! neither curl nor wget is available. Download this by hand:"
    echo "   $1"
    echo "   then gunzip it to $CIF"
    return 1
  fi
}

TMP="$DEST/components.cif.gz.part"
if ! fetch "$URL" "$TMP"; then
  echo "==> primary host failed, trying the RCSB mirror"
  fetch "$MIRROR" "$TMP"
fi

echo "==> unpacking"
gunzip -c "$TMP" > "$CIF.part"
mv "$CIF.part" "$CIF"
rm -f "$TMP"

# The downloaded file is checked for completeness, so that a truncated
# download or a proxy error page saved under a .cif name is refused.
if ! assert_complete "$CIF"; then
  exit 1
fi

echo
echo "==> done. $CIF"
echo "    depverdict looks there automatically, so there is nothing to configure."
echo
echo "    PRECEDENCE: the most complete dictionary available is used, not the"
echo "    first one found, so a CCP4 installation's bundled snapshot does not"
echo "    mask this copy when this one is fuller. Setting DEPVERDICT_CCD=$CIF"
echo "    selects this copy explicitly and wins over everything."
echo
echo "    Confirm which copy is in use, and how many components it has:"
echo "        depverdict --doctor"
