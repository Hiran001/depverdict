# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Nucleic acid is outside the standard-geometry count, and the loop's
record says what the count does not gate, which sites were declined and
which routes were closed.

`validate.standard_geometry` lists rows at the 20 standard amino acids
only: at the standard nucleotides its restraint targets differ from the
ones the wwPDB report lists rows against, so a nucleotide row is neither
counted nor compared, and the count reports how many nucleotide residues
the model carries. The run record and `endtoend.loop_fields`, which the
end-to-end record's `local_loop` is built from, carry that, and carry the
declined sites and closed routes beside `operations_failed`, so a reader
of the end-to-end record can tell a decline from a failure.

Nothing here needs CCP4.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi
import pytest

from depverdict import endtoend
from depverdict.orchestrate import driver
from depverdict.validate import standard_geometry as SG

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


def _synth():
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    return str(SYNTH)


def _row(resname, atoms, z):
    return {"chain": "A", "resnum": "10", "icode": "", "alt": "",
            "resname": resname, "atoms": atoms,
            "resnames": [resname] * len(atoms), "resseqs": ["10"] * len(atoms),
            "model": 1.0, "ideal": 0.0, "sigma": 1.0, "z": z}


def test_a_nucleotide_row_and_a_base_plane_are_not_listed():
    m = _synth()
    scores = {"bonds": [_row("DA", ["C1'", "N9"], 7.0)],
              "angles": [_row("DA", ["C2'", "C3'", "C4'"], -5.2),
                         _row("ASP", ["CA", "CB", "CG"], 6.0)],
              "planes": [{"residues": [["A", "10", ""]], "resnames": ["DA"],
                          "atoms": ["N9", "C8", "N7", "C5", "C4"], "alt": "",
                          "rms_unweighted": 0.20},
                         {"residues": [["A", "10", ""]], "resnames": ["ARG"],
                          "atoms": ["CD", "NE", "CZ", "NH1", "NH2"],
                          "alt": "", "rms_unweighted": 0.20}]}
    got = SG.listed(scores, m)
    assert sorted(k[0] + " " + k[5] for k in got) == [
        "angle CA|CB|CG", "planarity sidechain"], got
    assert "DA" in SG.NUCLEOTIDES and "DA" not in SG.STANDARD


def _dna_and_protein(tmp_path) -> str:
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model(1)
    for cname, names in (("A", ["ALA", "GLY"]), ("B", ["DA", "DC", "DG"])):
        ch = gemmi.Chain(cname)
        for i, rn in enumerate(names, start=1):
            r = gemmi.Residue()
            r.name, r.seqid = rn, gemmi.SeqId(i, " ")
            atom_names = (["N", "CA", "C", "O"] if cname == "A"
                          else ["P", "C1'", "C4'"])
            for k, an in enumerate(atom_names):
                a = gemmi.Atom()
                a.name = an
                a.element = gemmi.Element(an[0])
                a.pos = gemmi.Position(5 * i + k, 3 * (cname == "B"), 0)
                a.occ, a.b_iso = 1.0, 20.0
                r.add_atom(a)
            ch.add_residue(r)
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    p = tmp_path / "dna_protein.cif"
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def test_the_count_names_the_nucleotides_it_does_not_gate(tmp_path):
    ng = SG.not_gated(_dna_and_protein(tmp_path))
    assert ng["counted"] is True and ng["nucleic_acid_residues"] == 3, ng
    assert "not" in ng["what_this_means"]
    assert SG.not_gated(_synth())["nucleic_acid_residues"] == 0
    bad = SG.not_gated(str(tmp_path / "absent.cif"))
    assert bad["counted"] is False and bad["why_not"]
    # Carried through a comparison of two counts.
    c = SG.compare({"counted": True, "n": 1, "by_kind": {}, "rows": ["a"],
                    "not_gated": ng},
                   {"counted": True, "n": 1, "by_kind": {}, "rows": ["a"],
                    "not_gated": ng})
    assert c["not_gated"]["nucleic_acid_residues"] == 3


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_na_record", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Scoped(RuntimeError):
    def __init__(self, message, scope):
        super().__init__(message)
        self.scope = scope


def test_the_loop_fields_carry_declines_closed_routes_and_what_is_not_gated(
        tmp_path, monkeypatch):
    """A site declined, a route closed and an accepted cycle, through the
    driver: the run record and `loop_fields` carry all three lists and the
    nucleic acid the count does not gate."""
    H = _harness()
    _synth()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(8)])
    seq = [H.decision(operation_id="stub.site",
                      kwargs={"raises": _Scoped("at this site", "SITE")}),
           H.decision(operation_id="stub.route",
                      kwargs={"raises": _Scoped("anywhere", "ROUTE")}),
           H.decision(operation_id="stub.ok")]

    def choose(state, rows):
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "the test's decisions are spent"}
    rec = driver.run(str(H.SYNTH), choose, str(tmp_path / "run"),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, phase_gate=False)
    assert rec["outcomes"] == ["DECLINED_AT_SITE", "ROUTE_CLOSED",
                               "ACCEPTED"], rec["outcomes"]
    lf = endtoend.loop_fields(rec)
    assert [d["operation_id"] for d in lf["sites_declined"]] == ["stub.site"]
    assert [r["closes"] for r in lf["routes_closed"]] == [["stub.route"]]
    assert lf["operations_failed"] == []
    assert lf["standard_geometry_not_gated"]["nucleic_acid_residues"] == 0
    assert rec["standard_geometry_not_gated"] == \
        lf["standard_geometry_not_gated"]
    # Present, and empty, on a summary that lists nothing.
    empty = endtoend.loop_fields({})
    assert empty["sites_declined"] == [] and empty["routes_closed"] == []
