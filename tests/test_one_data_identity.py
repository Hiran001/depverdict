# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One definition of "the same reflection data", and a supplied baseline
bound to the input model.

Two reports computed against different reflections are not a before and
an after: an R-free compared across two free sets is not a movement of
one model. The archive comparison and the issue comparison both read
`report_issues.same_data`, so they give one answer, and a pair it finds
on different data is `NOT_JUDGED` whichever comparison is read. A
baseline report the caller supplies is bound to the input model by the R
values it states, which the service copies from the model's refinement
record: a report stating other values is refused before anything runs.

The transfer, the deposition check and the loop are replaced, so this
runs anywhere and nothing is sent.

On nothing: a pair on which no value computed from the reflections was
read from both is unestablished, and a supplied baseline whose R values
cannot be read from both sides is unestablished. Each bars a verdict
that would exit 0 rather than passing.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from depverdict import endtoend as E
from depverdict import fetch_report as FR
from depverdict.diagnose import report_issues as RI

#: Two data sets at one nominal resolution: every value computed from the
#: reflections differs.
DATA_A = {"WilsonBestimate": "35.000", "DataAnisotropy": "0.100",
          "TwinL": "0.480", "TwinL2": "0.300", "numMillerIndices": "21238",
          "num-free-reflections": "1500"}
DATA_B = {"WilsonBestimate": "41.200", "DataAnisotropy": "0.210",
          "TwinL": "0.470", "TwinL2": "0.290", "numMillerIndices": "24410",
          "num-free-reflections": "1630"}

#: The R values the input model states and its report copies.
R_INPUT = ("0.1800", "0.2200")

CLEAN = {"findings": [], "counts": {}, "inputs_intact": True,
         "model": "in.cif", "structure_factors": "", "notes": [],
         "integrity": {"intact": True}}


def _report(path, rfree, clash, data, r=R_INPUT) -> str:
    ent = {"pdbid": "t", "PDB-resolution": "1.80",
           "PDB-resolution-low": "40.0", "clashscore": clash,
           "percent-rota-outliers": "1.00", "percent-RSRZ-outliers": "5.00",
           "percent-rama-outliers": "0.00", "DCC_R": "0.2000",
           "DCC_Rfree": rfree,
           "attemptedValidationSteps":
               "molprobity,validation-pack,xtriage,eds,mogul",
           **({} if r is None else {"PDB-R": r[0], "PDB-Rfree": r[1]}),
           **data}
    lines = ['<?xml version="1.0"?>', "<wwPDB-validation-information>",
             "<Entry " + " ".join(f'{k}="{v}"' for k, v in ent.items())
             + "/>"]
    for n, name in ((1, "ARG"), (2, "SER"), (3, "LEU")):
        lines.append(f'<ModelledSubgroup chain="A" resnum="{n}" '
                     f'resname="{name}" icode=" " altcode=" " model="1"/>')
    lines.append("</wwPDB-validation-information>")
    pathlib.Path(path).write_text("\n".join(lines))
    return str(path)


def _model(path, r=R_INPUT) -> str:
    text = "data_in\n_entry.id IN\n"
    if r is not None:
        text += ("_refine.pdbx_refine_id 'X-RAY DIFFRACTION'\n"
                 f"_refine.ls_R_factor_R_work {r[0]}\n"
                 f"_refine.ls_R_factor_R_free {r[1]}\n")
    pathlib.Path(path).write_text(text)
    return str(path)


@pytest.fixture()
def chain(tmp_path, monkeypatch):
    """Run the chain on a supplied baseline with stubbed boundaries.

    Returns a function taking the second report's data values, the
    baseline's data values, the R values the model states and those the
    baseline states. `seen` counts loop runs and transfers."""
    import depverdict.orchestrate.driver as D
    seen = {"loop": 0, "fetch": 0}

    def go(after_data, before_data=DATA_A, model_r=R_INPUT,
           report_r=R_INPUT, as_cli=False):
        n = seen["loop"] + seen["fetch"] + len(list(tmp_path.iterdir()))
        d = tmp_path / f"run{n}"
        d.mkdir()
        model = _model(d / "in.cif", model_r)
        changed = d / "out.cif"
        changed.write_text(pathlib.Path(model).read_text() + "# edited\n")
        base = _report(d / "before.xml", "0.2500", "3.00", before_data,
                       r=report_r)

        def fetch(model_, out_dir, **kw):
            seen["fetch"] += 1
            od = pathlib.Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            x = _report(od / "r.xml", "0.2400", "2.00", after_data)
            return {"report_xml": x, "report_pdf": None,
                    "sent": {"model": str(model_), "file_count": 2},
                    "program": "stub", "how": "stub", "returncode": 0,
                    "phenix_version": None, "consent": True, "note": ""}

        def loop(*a, **k):
            seen["loop"] += 1
            return {"stop_reason": "converged", "cycles_run": 2,
                    "cycles_accepted": 1, "model_changed": True,
                    "model_out": str(changed), "stop_detail": "stub"}

        monkeypatch.setattr(FR, "fetch", fetch)
        monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: CLEAN)
        monkeypatch.setattr(D, "run", loop)
        if as_cli:
            from depverdict import cli
            return cli.main([model, "--end-to-end", "--sf",
                             str(d / "sf.cif"), "--validation-report",
                             base, "--i-am-sending-this-to-wwpdb",
                             "--out-dir", str(d / "run"), "--json"])
        return E.chain(model, str(d / "run"),
                       structure_factors=str(d / "sf.cif"),
                       report_before=base, **{FR.CONSENT_ARG: True})

    go.seen = seen
    return go


# ------------------------------------------------------------ the same data
def test_reports_on_different_data_are_not_judged(chain):
    """Same declared resolution, different reflections: the R-free moved
    from 0.2500 to 0.2400 across two free sets, which is not judged."""
    out = chain(DATA_B)
    assert out["verdict"] == E.NOT_JUDGED, (out["verdict"], out["why"])
    assert out["exit"] == 3, out["exit"]
    assert "WilsonBestimate" in out["why"], out["why"]
    assert out["archive"]["comparability"]["state"] == E.NOT_COMPARABLE
    assert out["issues"]["round"] == "NOT COMPARABLE", out["issues"]


def test_reports_on_one_data_set_are_still_judged(chain):
    """The positive arm: the same pair on one data set is an improvement
    on the held-out endpoint, at exit 0."""
    out = chain(DATA_A)
    assert out["verdict"] == E.IMPROVED, (out["verdict"], out["why"])
    assert out["exit"] == 0, out["exit"]
    assert out["archive"]["comparability"]["state"] == E.COMPARABLE


def test_the_two_comparisons_give_one_answer(chain):
    """The archive comparison and the issue comparison read one
    definition, so their data identity is the same record on every
    pair."""
    for data in (DATA_A, DATA_B, {}):
        out = chain(data)
        archive = out["archive"]["comparability"]["data_identity"]
        assert archive == out["issues"]["same_data"], (data, archive,
                                                       out["issues"])
    assert E._comparability(DATA_A, DATA_B)["data_identity"] == (
        RI.same_data(DATA_A, DATA_B))


def test_an_untested_data_identity_does_not_exit_0(chain):
    """With no value computed from the reflections in the second report,
    the pair has not been shown to be on one data set: the verdict that
    would have exited 0 is barred and the reason is named."""
    out = chain({})
    assert out["verdict"] == E.PARTIAL, (out["verdict"], out["why"])
    assert out["exit"] != 0, out["exit"]
    assert "computed from the reflections" in out["why"], out["why"]
    assert out["archive"]["downgraded"]["from"] == E.IMPROVED, out["archive"]


def test_different_data_exits_non_zero_on_the_command_line(chain, capsys):
    rc = chain(DATA_B, as_cli=True)
    got = json.loads(capsys.readouterr().out)
    assert got["verdict"] == E.NOT_JUDGED, got["verdict"]
    assert rc == 3, rc


def test_a_value_that_differs_makes_the_pair_not_comparable_directly():
    """`_comparability` names the differing value, and the archive
    comparison returns NOT_JUDGED with it in the reason."""
    base = {"PDB-resolution": "1.80", "DCC_R": "0.2000",
            "DCC_Rfree": "0.2500", "clashscore": "3.00",
            "percent-rota-outliers": "1.00",
            "percent-RSRZ-outliers": "5.00",
            "percent-rama-outliers": "0.00", **DATA_A}
    other = {**base, "DCC_Rfree": "0.2400", "WilsonBestimate": "41.200"}
    c = E._comparability(base, other)
    assert c["state"] == E.NOT_COMPARABLE, c
    assert [r["field"] for r in c["incomparable"]] == ["WilsonBestimate"]
    r = E.compare_archive(base, other)
    assert r["verdict"] == E.NOT_JUDGED, r["verdict"]
    assert "WilsonBestimate" in r["why"], r["why"]


# --------------------------------------------- the baseline and the model
def test_a_baseline_from_other_coordinates_is_refused(chain):
    """The supplied report states R values the input model does not, so
    it was computed from other coordinates. Nothing runs and nothing is
    sent."""
    with pytest.raises(E.ChainRefused, match="not computed from"):
        chain(DATA_A, report_r=("0.2100", "0.2500"))
    assert chain.seen == {"loop": 0, "fetch": 0}, chain.seen


def test_a_bound_baseline_is_recorded(chain):
    out = chain(DATA_A)
    bound = out["baseline"]["bound_to_input"]
    assert bound["state"] == E.BASELINE_BOUND, bound
    assert [p["state"] for p in bound["pairs"]] == ["agrees", "agrees"]
    assert out["archive"]["baseline"] == bound, out["archive"]["baseline"]


def test_an_unbound_baseline_does_not_exit_0(chain):
    """A model stating no R values cannot be bound to its report, so the
    verdict that would have exited 0 is barred and says why."""
    out = chain(DATA_A, model_r=None)
    assert out["verdict"] == E.PARTIAL, (out["verdict"], out["why"])
    assert "supplied by the caller" in out["why"], out["why"]
    assert out["baseline"]["bound_to_input"]["state"] == (
        E.BASELINE_UNESTABLISHED), out["baseline"]


def test_the_binding_reads_pdb_format_and_the_printed_precision(tmp_path):
    """REMARK 3 is read for a model in PDB format, and the model's value
    is compared at the decimals the report prints: 0.19004 is stated as
    0.1900."""
    pdb = tmp_path / "m.pdb"
    pdb.write_text(
        "REMARK   2 RESOLUTION.    1.80 ANGSTROMS.\n"
        "REMARK   3 REFINEMENT.\n"
        "REMARK   3   PROGRAM     : REFMAC 5.8.0267\n"
        "REMARK   3  DATA USED IN REFINEMENT.\n"
        "REMARK   3   RESOLUTION RANGE HIGH (ANGSTROMS) :   1.80\n"
        "REMARK   3  FIT TO DATA USED IN REFINEMENT.\n"
        "REMARK   3   R VALUE            (WORKING SET) : 0.19004\n"
        "REMARK   3   FREE R VALUE                     : 0.2310\n"
        "CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1\n"
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00"
        "           N\nEND\n")
    ok = E.baseline_binding({"PDB-R": "0.1900", "PDB-Rfree": "0.2310"},
                            str(pdb))
    assert ok["state"] == E.BASELINE_BOUND, ok
    bad = E.baseline_binding({"PDB-R": "0.1900", "PDB-Rfree": "0.2410"},
                             str(pdb))
    assert bad["state"] == E.BASELINE_NOT_BOUND, bad
    assert "PDB-Rfree" in bad["why"], bad["why"]
    none = E.baseline_binding({}, str(pdb))
    assert none["state"] == E.BASELINE_UNESTABLISHED, none


def test_a_baseline_from_other_coordinates_is_not_judged_directly():
    """A caller of the comparison that passes an unbound baseline gets
    NOT_JUDGED, with the same keys as the scored return."""
    base = {"PDB-resolution": "1.80", "DCC_R": "0.2000",
            "DCC_Rfree": "0.2500", **DATA_A}
    r = E.compare_archive(base, {**base, "DCC_Rfree": "0.2400"},
                          baseline={"state": E.BASELINE_NOT_BOUND,
                                    "why": "stub"})
    assert r["verdict"] == E.NOT_JUDGED, r["verdict"]
    assert "not computed from the input model" in r["why"], r["why"]
    for k in ("comparability", "out_of_domain", "why_unreadable",
              "downgraded", "incomparable", "unreadable", "metrics",
              "worse", "better", "context", "baseline"):
        assert k in r, k


def test_equal_header_r_values_do_not_verify_moved_coordinates(tmp_path):
    """Agreement of header R values is `compatible`, never verification:
    an atom moved by 1.5 A without rewriting the header still agrees, and
    the state says the coordinates were not verified."""
    head = ("REMARK   2 RESOLUTION.    1.80 ANGSTROMS.\n"
            "REMARK   3 REFINEMENT.\n"
            "REMARK   3   PROGRAM     : REFMAC 5.8.0267\n"
            "REMARK   3  DATA USED IN REFINEMENT.\n"
            "REMARK   3   RESOLUTION RANGE HIGH (ANGSTROMS) :   1.80\n"
            "REMARK   3  FIT TO DATA USED IN REFINEMENT.\n"
            "REMARK   3   R VALUE            (WORKING SET) : 0.1900\n"
            "REMARK   3   FREE R VALUE                     : 0.2310\n"
            "CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1\n")
    atom = ("ATOM      1  N   ALA A   1       {x:6.3f}   0.000   0.000  1.00 20.00"
            "           N\nEND\n")
    entry = {"PDB-R": "0.1900", "PDB-Rfree": "0.2310"}
    for name, x in (("orig.pdb", 0.0), ("moved.pdb", 1.5)):
        (tmp_path / name).write_text(head + atom.format(x=x))
        b = E.baseline_binding(entry, str(tmp_path / name))
        assert b["state"] == "compatible", b
        assert b["coordinates_verified"] is False, b
