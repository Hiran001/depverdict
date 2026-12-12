# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every row of the aligned monomer library obeys its rule, for all 20
amino acids.

`refine.restraint_library` rewrites each amino acid's file from CCP4's own
file and CCP4's copy of geostd: for every heavy-atom bond and angle geostd
defines, the standard deviation is the SMALLER of the two libraries'; the
target of a row on N, CA, C, O, OXT and CB only is CCP4's, unchanged; the
target of every other such row is geostd's. Every other row is CCP4's. The
library's own `verify` reads back three rows; this control reads back
every one, at the precision the file is written to.

The arms are built to be able to fail: the sources must hold rows where
CCP4's standard deviation is the smaller and rows where geostd's is, and
backbone rows whose geostd target differs from CCP4's, so taking either
library's deviation throughout, or overwriting the backbone targets, is
seen. Needs CCP4 with its geostd copy.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest


#: The rule's backbone set, held here rather than read from the module, so
#: a change to the module's set is a failure of this control and not a
#: change to what it expects.
BACKBONE_AND_CB = frozenset({"N", "CA", "C", "O", "OXT", "CB"})


def _rl(monkeypatch, tmp_path):
    from depverdict.refine import restraint_library as RL
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    try:
        RL.sources()
    except RL.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: {exc}")
    return RL


def _rows(path: pathlib.Path, code: str):
    blk = gemmi.cif.read(str(path)).find_block("comp_" + code)
    bonds = {frozenset((r[0], r[1])): (r[2], r[3]) for r in blk.find(
        "_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_dist",
                             "value_dist_esd"])}
    angles = {(r[0], r[1], r[2]): (r[3], r[4]) for r in blk.find(
        "_chem_comp_angle.", ["atom_id_1", "atom_id_2", "atom_id_3",
                              "value_angle", "value_angle_esd"])}
    return bonds, angles


def test_every_row_follows_the_rule(tmp_path, monkeypatch):
    RL = _rl(monkeypatch, tmp_path)
    assert RL.BACKBONE_AND_CB == BACKBONE_AND_CB
    lib = RL.aligned_library()
    src = RL.sources()
    built = pathlib.Path(lib["directory"])
    seen = {"esd_from_ccp4": 0, "esd_from_geostd": 0,
            "backbone_target_differs": 0, "side_chain_rows": 0,
            "other_rows_unchanged": 0}
    for code in RL.AMINO_ACIDS:
        sub = code[0].lower()
        c_b, c_a = _rows(src["monomers"] / sub / f"{code}.cif", code)
        n_b, n_a = _rows(built / sub / f"{code}.cif", code)
        g_b, g_a = RL._geostd(src["geostd"] / sub / f"data_{code}.cif", code)
        assert set(n_b) == set(c_b) and set(n_a) == set(c_a), code
        for kind, ccp4, new, geo, dec_v, dec_e in (
                ("bond", c_b, n_b, g_b, 3, 4),
                ("angle", c_a, n_a, g_a, 3, 2)):
            for k, (cv, ce) in ccp4.items():
                nv, ne = new[k]
                if k not in geo:
                    assert (nv, ne) == (cv, ce), (code, kind, k)
                    seen["other_rows_unchanged"] += 1
                    continue
                gv, ge = geo[k]
                want_e = min(float(ce), float(ge))
                assert abs(float(ne) - want_e) <= 0.5 * 10 ** -dec_e + 1e-9, \
                    (code, kind, k, ne, ce, ge)
                if round(float(ce), dec_e) < round(float(ge), dec_e):
                    seen["esd_from_ccp4"] += 1
                elif round(float(ge), dec_e) < round(float(ce), dec_e):
                    seen["esd_from_geostd"] += 1
                atoms = set(k)
                if atoms <= BACKBONE_AND_CB:
                    assert float(nv) == float(cv), (code, kind, k, nv, cv)
                    if abs(float(gv) - float(cv)) > 10 ** -dec_v:
                        seen["backbone_target_differs"] += 1
                else:
                    assert abs(float(nv) - gv) <= 0.5 * 10 ** -dec_v + 1e-9, \
                        (code, kind, k, nv, gv)
                    seen["side_chain_rows"] += 1
    # The arms above can fail only where the two libraries differ.
    assert all(v > 0 for v in seen.values()), seen
