# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Side-chain torsions, and the published density over them.

`CHI_ATOMS` and `chis()` define and measure a residue's side-chain torsions.
`depverdict/geometry/rotamer.py` and `op_rotamer` both rest on them. A torsion
is a name for four atoms in order, and a wrong order gives a plausible
number that nothing downstream can detect, so `CHI_ATOMS` states the four
atoms for every chi of every component. `bench/measure_torsion_definitions.py`
compares every value this module computes against the one
`molprobity.rotalyze` prints for the same residue, and
`tests/test_evaluator_parser_rows.py` covers the parsing that comparison
rests on.

`Table` reads the Richardson laboratory's torsion distributions as shipped
in a CCP4 release, with the MolProbity data package and with Coot. The
consensus decision in `rotamer.py` uses a table for one thing: how many
torsions a component has. `depverdict/geometry/density_fit.py` takes its
candidate conformations from `modes` and records `provenance()`.
`percent_of_max`, and `value` through it, are called only by
`bench/measure_torsion_definitions.py`, which measures whether a threshold
on this snapshot would reproduce the evaluator's verdicts.

On the entry measured there the ranges do not overlap, so a threshold on
this snapshot would reproduce that entry's verdicts. The figures are in the
measurement's record, `bench/torsion_definitions.json`.

The consensus decision does not take a threshold from the snapshot. One
entry with a few tens of positives does not validate a threshold, and a
library snapshot is a dated input, whereas the copies of the model under
examination are the model's own evidence.

The criterion a depositor is judged on is MolProbity's, callable as
`molprobity.rotalyze`, which on the entry measured in
`bench/molprobity_agreement.json` reproduces a validation report's rotamer
outlier set residue for residue. Whether a torsion set is an outlier is
delegated to that program, and no value this module reads from the tables
enters that verdict.

The table format is self-describing and is read from the file: a dimension
count, then per-dimension lower bound, upper bound, bin count and whether
the axis wraps, then sparse `coord... value` rows. Tyrosine and
phenylalanine share a table whose second axis runs to 180 degrees rather
than 360, because the ring is symmetric, and reading that bound from the
file keeps a lookup in the correct half.
"""
from __future__ import annotations

import hashlib
import math
import pathlib
import re

import gemmi

#: The four atoms defining each chi, in order, for every component with one.
#: Taken from the IUPAC-IUB convention. CHI1 is N-CA-CB-X, and each later
#: chi shifts one atom outward along the chain.
#:
#: Where a component's branch is ambiguous the convention names which branch
#: counts: chi2 of LEU runs to CD1, of ILE to CD1, of THR and VAL there is no
#: chi2 at all. Asp and Asn take their chi2 to OD1, His to ND1, and Phe, Tyr
#: and Trp to CD1. These choices are written out rather than derived from a
#: bond walk so that they can be checked, and the comparison with the
#: evaluator establishes that they are right.
CHI_ATOMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "ARG": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")),
    "ASN": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")),
    "ASP": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")),
    "CYS": (("N", "CA", "CB", "SG"),),
    "GLN": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "OE1")),
    "GLU": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "OE1")),
    "HIS": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")),
    "ILE": (("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")),
    "LEU": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "LYS": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"),
            ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")),
    "MET": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"),
            ("CB", "CG", "SD", "CE")),
    "MSE": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SE"),
            ("CB", "CG", "SE", "CE")),
    "PHE": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "PRO": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")),
    "SER": (("N", "CA", "CB", "OG"),),
    "THR": (("N", "CA", "CB", "OG1"),),
    "TRP": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "TYR": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "VAL": (("N", "CA", "CB", "CG1"),),
}

#: Which table file carries which component. PHE and TYR share one, and MSE
#: is scored on MET's, which is what the evaluator does with it: the table
#: is over torsion angles and selenium sits where sulphur does.
TABLE_FOR = {c: c.lower() for c in CHI_ATOMS}
TABLE_FOR.update({"PHE": "phetyr", "TYR": "phetyr", "MSE": "met"})

#: The library generation is part of the filename, so each generation is
#: searched for by name. `rota8000` is the Top8000 library and `rota500` the
#: older Top500. A CCP4 9 installation ships both, the newer one inside the
#: MolProbity data package and the older one with Coot.
#:
#: Searched newest first, across every candidate directory. $DEPVERDICT_ROTA
#: adds a directory at the head of the directory order; it selects among
#: copies of one generation and does not override the generation order.
GENERATIONS = ("rota8000", "rota500")


def _candidate_dirs() -> list[pathlib.Path]:
    """Directories that may hold a torsion table, in search order.

    $DEPVERDICT_ROTA first, so a caller can point at a copy without editing
    anything. Then the MolProbity data package inside the CCP4
    installation, which carries the newer generation, then Coot's copy,
    which carries the older. `table()` skips a directory holding no
    readable table for the component wanted.
    """
    import os
    out = []
    env = os.environ.get("DEPVERDICT_ROTA")
    if env:
        out.append(pathlib.Path(env))

    roots = []
    ccp4 = os.environ.get("CCP4")
    if ccp4:
        roots.append(pathlib.Path(ccp4))
    try:
        from .. import ccp4 as _c
        r = _c.root()
        if r:
            roots.append(r)
    except Exception:                                      # noqa: BLE001
        pass
    for r in roots:
        # Globbed, because the path carries the CCP4 suite's Python
        # version. Sorted so the search order is the same on every machine.
        out.extend(sorted((r / "lib").glob(
            "python*/site-packages/chem_data/rotarama_data")))
        out.append(r / "share" / "coot" / "rama-data")

    seen, uniq = set(), []
    for p in out:
        if str(p) not in seen:
            seen.add(str(p))
            uniq.append(p)
    return uniq


class RotamerTableMissing(RuntimeError):
    """No readable rotamer table was found, so nothing can be proposed."""


class Table:
    """One component's torsion density, with its provenance."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        text = path.read_text()
        self.sha256_16 = hashlib.sha256(text.encode()).hexdigest()[:16]
        m = re.search(r'Table name/description:\s*"([^"]*)"', text)
        #: The library's own name for itself, which identifies the release
        #: independently of the directory the file sits in.
        self.name = m.group(1) if m else ""
        m = re.search(r"Number of dimensions:\s*(\d+)", text)
        if not m:
            raise ValueError(f"{path}: no dimension count in the header")
        self.ndim = int(m.group(1))
        self.axes = []
        for i in range(1, self.ndim + 1):
            a = re.search(rf"x{i}:\s*([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\w+)",
                          text)
            if not a:
                raise ValueError(f"{path}: no bounds for axis x{i}")
            self.axes.append({"lo": float(a.group(1)), "hi": float(a.group(2)),
                              "bins": int(a.group(3)),
                              "wrap": a.group(4).strip().lower() == "true"})
        if len(self.axes) != self.ndim:
            raise ValueError(f"{path}: {len(self.axes)} axes for "
                             f"{self.ndim} dimensions")
        self.cells: dict[tuple, float] = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != self.ndim + 1:
                continue
            key = tuple(self._bin(i, float(parts[i]))
                        for i in range(self.ndim))
            self.cells[key] = float(parts[-1])
        if not self.cells:
            raise ValueError(f"{path}: no table rows were parsed")
        self.max = max(self.cells.values())

    def _bin(self, i: int, value: float) -> int:
        ax = self.axes[i]
        span = ax["hi"] - ax["lo"]
        v = value - ax["lo"]
        if ax["wrap"]:
            v = v % span
        else:
            v = min(max(v, 0.0), span - 1e-9)
        return min(int(v / span * ax["bins"]), ax["bins"] - 1)

    def value(self, chis) -> float:
        """The density at these torsions, zero where the file has no cell.

        What an absent cell means depends on the table, and the table says
        so in its own name, which this class parses into `self.name`. For
        an uncurated table ("Top8000 Met") the file is sparse and omits
        empty bins, so an absent cell is a statement that no member of the
        library sat there. For a curated table it is not: the Leu tables of
        both generations carry "(tt* and mp* removed)" in their names, and
        an absent cell in the removed region is a statement about what the
        library's authors excluded rather than about what the library
        contained.

        The returned value is the same either way, and it is the value the
        evaluator scores against, which uses the same curated tables. What
        differs is the conclusion a zero supports, so `is_curated` is on
        this object and `provenance()` carries the name.
        """
        if len(chis) != self.ndim:
            raise ValueError(f"{self.path.name} is {self.ndim}-dimensional "
                             f"and {len(chis)} torsion(s) were given")
        return self.cells.get(
            tuple(self._bin(i, chis[i]) for i in range(self.ndim)), 0.0)

    def percent_of_max(self, chis) -> float:
        return 100.0 * self.value(chis) / self.max if self.max else 0.0

    @property
    def is_curated(self) -> bool:
        """Whether the table's own name says members were removed from it.

        Read from the self-description the file carries rather than from a
        list of component names here, so a table curated in a later release
        is reported without an edit. A zero from a curated table bounds
        what the library kept and not what it observed.
        """
        n = (self.name or "").lower()
        return "removed" in n or "excluded" in n

    def modes(self, top: int = 24) -> list:
        """The table's local maxima, as candidate torsion sets.

        A mode is a cell no neighbour exceeds, over the 3^ndim neighbourhood
        with wrapping where the axis wraps. These are the rotamers the
        library describes, found from the table itself, so a different
        table gives different candidates. At most `top` are returned,
        highest density first.
        """
        import itertools
        best = []
        for key, v in self.cells.items():
            peak = True
            for off in itertools.product((-1, 0, 1), repeat=self.ndim):
                if not any(off):
                    continue
                nb = []
                for i, o in enumerate(off):
                    ax = self.axes[i]
                    k = key[i] + o
                    if ax["wrap"]:
                        k %= ax["bins"]
                    elif not (0 <= k < ax["bins"]):
                        nb = None
                        break
                    nb.append(k)
                if nb is None:
                    continue
                if self.cells.get(tuple(nb), 0.0) > v:
                    peak = False
                    break
            if peak:
                best.append((v, key))
        best.sort(reverse=True)
        out = []
        for v, key in best[:top]:
            centres = []
            for i, k in enumerate(key):
                ax = self.axes[i]
                span = ax["hi"] - ax["lo"]
                centres.append(ax["lo"] + (k + 0.5) * span / ax["bins"])
            out.append({"chis": centres, "value": v,
                        "percent_of_max": 100.0 * v / self.max})
        return out

    #: Set by `table()` to the generation its filename declares, so a
    #: figure measured from this table can name which library it used.
    generation: str = ""

    def provenance(self) -> dict:
        return {"path": str(self.path), "library_name": self.name,
                "generation": self.generation,
                "sha256_16": self.sha256_16, "dimensions": self.ndim,
                "axes": self.axes, "cells": len(self.cells),
                "is_curated": self.is_curated,
                "what_an_absent_cell_means": (
                    "the table's own name says members were removed, so an "
                    "absent cell bounds what the library KEPT and is not a "
                    "statement that nothing sat there"
                    if self.is_curated else
                    "the file is sparse and omits empty bins, so an absent "
                    "cell is a statement that no member of the library sat "
                    "there")}


_CACHE: dict[str, Table] = {}


def table(comp: str) -> Table:
    """The table for a component, newest generation first.

    The generation is the outer loop of the search and the directory the
    inner one, so the newest generation present in any candidate directory
    is selected. A CCP4 9 installation ships both, `rota8000` inside the
    MolProbity data package and `rota500` with Coot, and a directory-major
    search would let the layout of the release decide which library is
    read.

    A file that is absent or does not parse is skipped. `provenance()`
    reports the generation and the digest of the file read, and `--doctor`
    names the generation in use and any other generation present and
    unused.
    """
    comp = comp.strip().upper()
    if comp in _CACHE:
        return _CACHE[comp]
    stem = TABLE_FOR.get(comp)
    if stem is None:
        raise RotamerTableMissing(
            f"{comp} has no rotamer table: it is not one of the "
            f"{len(CHI_ATOMS)} components with a side-chain torsion here")
    tried = []
    for gen in GENERATIONS:                 # newest generation first
        for d in _candidate_dirs():         # then by search order
            p = d / f"{gen}-{stem}.data"
            tried.append(str(p))
            if not p.is_file():
                continue
            try:
                t = Table(p)
            except (ValueError, OSError):
                continue
            t.generation = gen
            _CACHE[comp] = t
            return t
    # Computed into a variable first: a replacement field spanning a
    # newline needs Python 3.12, and this package supports 3.11.
    where = ", ".join(tried) or ("nowhere, because no CCP4 installation "
                                 "and no $DEPVERDICT_ROTA were found")
    raise RotamerTableMissing(
        f"no readable rotamer table for {comp}. Looked for "
        f"{' or '.join(g + '-' + stem + '.data' for g in GENERATIONS)} "
        f"in: {where}. Nothing was proposed; this is not a statement that "
        f"the torsions are fine.")


def n_chi(comp: str) -> int:
    return len(CHI_ATOMS.get(comp.strip().upper(), ()))


def _atoms(res: gemmi.Residue, altloc: str = "") -> dict:
    out = {}
    for a in res:
        if a.altloc and altloc and a.altloc != altloc:
            continue
        out.setdefault(a.name, a)
    return out


def chis(res: gemmi.Residue, altloc: str = "") -> list | None:
    """Every chi of this residue, in degrees on [0, 360).

    None where the component has no torsion here. A chi with an atom the
    model does not carry is None, reported in place rather than dropped, so
    that the list keeps one entry per chi and no torsion is read as
    another's.
    """
    comp = res.name.strip().upper()
    defs = CHI_ATOMS.get(comp)
    if not defs:
        return None
    at = _atoms(res, altloc)
    out = []
    for names in defs:
        if not all(nm in at for nm in names):
            out.append(None)
            continue
        p = [at[nm].pos for nm in names]
        d = math.degrees(gemmi.calculate_dihedral(p[0], p[1], p[2], p[3]))
        out.append(d % 360.0)
    return out
