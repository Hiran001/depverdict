# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The TLS diagnostic reaches a verdict only when its witnesses agree.

What is controlled: the verdict logic, the B-factor witness at both ends and
in the middle, the implied-contribution arithmetic, the refusal to answer
from one witness, the two readings of an unchanged R, and the R margin. The
reflection-dependent witness is exercised with the refinement replaced by a
stub that returns controlled R values, so no refinement program is needed.

On a file with no TLS group the verdict is NOT APPLICABLE, which is neither
a pass nor a failure. One arm asserts that the module returns it rather than
a verdict about parameters it has no reason to judge.
"""
from unittest.mock import patch
import math
import pathlib
import tempfile

import gemmi
import pytest

from depverdict.diagnose import tls

HERE = pathlib.Path(__file__).resolve().parent
MODEL = HERE / "synthetic" / "synthetic.cif"


def _with_tls(b_values, n_groups=1, trace_T=0.6, aniso=False):
    """A synthetic model carrying `n_groups` TLS groups and given B factors."""
    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    atoms = [a for ch in st[0] for r in ch for a in r]
    for i, a in enumerate(atoms):
        a.b_iso = b_values[i % len(b_values)]
        if aniso:
            u = a.b_iso / (8 * math.pi ** 2)
            a.aniso = gemmi.SMat33f(u, u, u, 0.0, 0.0, 0.0)
    doc = st.make_mmcif_document()
    block = doc.sole_block()
    rows = []
    for g in range(n_groups):
        rows.append([str(g + 1), "refined",
                     f"{trace_T / 3:.4f}", f"{trace_T / 3:.4f}",
                     f"{trace_T / 3:.4f}", "0.0", "0.0", "0.0",
                     "0.0", "0.0", "0.0", "0.0", "0.0", "0.0",
                     "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0",
                     "0.0", "0.0", "0.0"])
    tags = ["id", "method",
            "T[1][1]", "T[2][2]", "T[3][3]",
            "T[1][2]", "T[1][3]", "T[2][3]",
            "L[1][1]", "L[2][2]", "L[3][3]",
            "L[1][2]", "L[1][3]", "L[2][3]",
            "S[1][1]", "S[1][2]", "S[1][3]",
            "S[2][1]", "S[2][2]", "S[2][3]",
            "S[3][1]", "S[3][2]", "S[3][3]", "origin_x"]
    loop = block.init_loop("_pdbx_refine_tls.", tags)
    for r in rows:
        loop.add_row(r)
    g = block.init_loop("_pdbx_refine_tls_group.", ["id", "refine_tls_id"])
    for i in range(n_groups):
        g.add_row([str(i + 1), str(i + 1)])
    d = pathlib.Path(tempfile.mkdtemp(prefix="tlsctl_")) / "m.cif"
    doc.write_file(str(d))
    return d


def _sf_placeholder() -> str:
    """A real file for the reflection argument.

    `diagnose` registers every input with the read-only guard, which refuses
    a path that is not a file. Where `data_preference` is patched the
    contents are never read, so a placeholder is enough and the guard is
    still exercised as it would be in use.
    """
    d = pathlib.Path(tempfile.mkdtemp(prefix="tlssf_")) / "controlled.mtz"
    d.write_bytes(b"controlled placeholder, never read")
    return str(d)


# ------------------------------------------------- the B-factor witness

def test_a_total_distribution_says_total():
    m = _with_tls([22.0, 30.0, 41.0])
    w = tls.b_factors(str(m))
    assert w["says"] == tls.TOTAL, w
    assert w["atoms_below_ceiling"] == 0


def test_a_residual_distribution_says_residual():
    """The other end. A detector that always said `total` would pass the
    test above, so the opposite input must give the opposite answer."""
    m = _with_tls([0.5, 1.2, 2.0, 0.1])
    w = tls.b_factors(str(m))
    assert w["says"] == tls.RESIDUAL, w
    assert w["atoms_below_ceiling"] == w["n_atoms"]


def test_a_mixed_distribution_declines():
    """A few low values are not a residual distribution, and the witness
    must decline rather than be swung by a minority."""
    m = _with_tls([0.4] + [25.0] * 19)
    w = tls.b_factors(str(m))
    assert w["says"] == tls.UNDECIDED, w


# ------------------------------------------- the implied contribution

def test_the_implied_contribution_is_the_isotropic_equivalent():
    m = _with_tls([25.0], trace_T=0.6)
    g = tls.groups(str(m))
    assert len(g) == 1, g
    expected = 8.0 * math.pi ** 2 * 0.6 / 3.0
    assert abs(g[0]["implied_b"] - expected) < 0.05, g


def test_a_small_tensor_is_reported_as_small():
    """The magnitude says how much the choice matters, so the two ends must
    be distinguishable."""
    big = tls.groups(str(_with_tls([25.0], trace_T=0.6)))[0]["implied_b"]
    small = tls.groups(str(_with_tls([25.0], trace_T=0.006)))[0]["implied_b"]
    assert small < tls.NEGLIGIBLE_B < big, (small, big)


# ------------------------------------------------------- the verdict

def test_no_tls_group_is_not_applicable():
    out = tls.diagnose(str(MODEL))
    assert out["verdict"] == "NOT APPLICABLE", out
    assert out["n_tls_groups"] == 0
    assert "not a statement" in out["why"]


def test_one_witness_alone_never_decides():
    """With no reflections the data witness declines, and the module gives
    no verdict from the B factors alone."""
    m = _with_tls([22.0, 30.0, 41.0])
    out = tls.diagnose(str(m))
    assert out["b_factor_witness"]["says"] == tls.TOTAL
    assert out["data_witness"]["available"] is False
    assert out["verdict"] == "UNDECIDED", out
    assert "NOT a finding" in out["data_witness"]["why"]


def test_two_agreeing_witnesses_decide_to_drop():
    m = _with_tls([22.0, 30.0, 41.0])
    with patch.object(tls, "data_preference",
                      return_value={"available": True, "says": tls.TOTAL,
                                    "reading": "controlled"}):
        out = tls.diagnose(str(m), _sf_placeholder())
    assert out["verdict"] == "DROP THE TLS RECORDS", out
    assert "twice" in out["why"]


def test_two_agreeing_witnesses_decide_to_run_tlsanl():
    """The opposite verdict is reachable, so the logic does not return one
    answer for every input."""
    m = _with_tls([0.5, 1.2, 2.0, 0.1])
    with patch.object(tls, "data_preference",
                      return_value={"available": True,
                                    "says": tls.RESIDUAL,
                                    "reading": "controlled"}):
        out = tls.diagnose(str(m), _sf_placeholder())
    assert out["verdict"] == "RUN TLSANL", out
    assert "understated" in out["why"]


def test_contradicting_witnesses_refuse():
    m = _with_tls([22.0, 30.0, 41.0])
    with patch.object(tls, "data_preference",
                      return_value={"available": True,
                                    "says": tls.RESIDUAL,
                                    "reading": "controlled"}):
        out = tls.diagnose(str(m), _sf_placeholder())
    assert out["verdict"] == "UNDECIDED", out
    assert "contradict" in out["why"]


def test_the_either_way_statement_checks_its_own_condition():
    """It asserts the file carries no anisotropic parameters, so it may not
    be printed for a file that carries them."""
    plain = _with_tls([22.0, 30.0], aniso=False)
    out = tls.diagnose(str(plain))
    assert out["anisotropic_parameters_present"] is False
    assert "cannot be deposited" in out["what_holds_either_way"]

    with_aniso = _with_tls([22.0, 30.0], aniso=True)
    out2 = tls.diagnose(str(with_aniso))
    assert out2["anisotropic_parameters_present"] is True
    assert "cannot be deposited" not in out2["what_holds_either_way"]
    assert "does NOT apply" in out2["what_holds_either_way"]


def test_an_unchanged_r_with_one_group_is_uninformative():
    """The two readings of delta zero. With one group an unchanged R is
    absorbed by the overall scale and decides nothing, and the module
    reports it as uninformative rather than as neutral."""
    m = _with_tls([22.0, 30.0])
    fake = {"with_records": {"r": 0.2000}, "without_records": {"r": 0.2000}}

    # The stub has the signature of the function it replaces.
    # `data_preference` takes an `observation` parameter, which lets the
    # diagnosis run on a file stating both amplitudes and intensities.
    # The stub names its parameters rather than accepting `**kwargs`, so
    # a change to the real signature raises TypeError here.
    def one_group(model, sf, n_groups, observation=""):
        d = 0.0
        weak = n_groups < 2
        return {"available": True, "says": tls.UNDECIDED, "delta_r": d,
                "arms": fake, "single_group_caveat_applies": weak,
                "reading": ("UNINFORMATIVE rather than evidence"
                            if weak else "the data do not distinguish")}

    with patch.object(tls, "data_preference", side_effect=one_group):
        out = tls.diagnose(str(m), _sf_placeholder())
    assert out["data_witness"]["single_group_caveat_applies"] is True
    assert "UNINFORMATIVE" in out["data_witness"]["reading"]
    assert out["verdict"] == "UNDECIDED"


def test_stripping_the_records_changes_no_parameter():
    """The comparison is only meaningful if the two arms differ in nothing
    but the records, so the strip asserts every parameter survives."""
    m = _with_tls([22.0, 30.0, 41.0], aniso=True)
    with tempfile.TemporaryDirectory(prefix="tlsstrip_") as t:
        dest = pathlib.Path(t) / "no_tls.cif"
        removed = tls._strip(m, dest)
    assert removed, removed
    assert any("_pdbx_refine_tls." in r for r in removed)


def test_a_file_with_no_records_reports_nothing_to_compare():
    with tempfile.TemporaryDirectory(prefix="tlsnone_") as t:
        dest = pathlib.Path(t) / "no_tls.cif"
        assert tls._strip(MODEL, dest) == []


def _witness_with_delta(delta: float, n_groups: int = 3) -> dict:
    """`data_preference` with the R difference as its only free quantity.

    The margin is what decides here, so everything else is supplied. The
    arms above patch `data_preference` out entirely and do not reach the
    margin branch inside it. Here the two refinements are replaced by a
    stub whose R values differ by `delta`, so the comparison against
    R_MARGIN runs.
    """
    m = _with_tls([22.0, 30.0, 41.0], n_groups=n_groups)
    from depverdict.refine import refmac
    runs = iter([0.2500, round(0.2500 - delta, 4)])

    def fake_run(model, sf, out_dir, keywords=None, ncyc=0, **kw):
        r = next(runs)
        return {"r_final": r, "rfree_final": r + 0.02,
                "keywords": list(keywords or ())}

    with patch.object(refmac, "find_refmac", return_value="refmac5"), \
            patch.object(refmac, "run", side_effect=fake_run):
        return tls.data_preference(str(m), _sf_placeholder(),
                                   n_groups=n_groups)


def test_an_r_difference_inside_the_margin_decides_nothing():
    out = _witness_with_delta(0.0040)
    assert out["available"] is True, out
    assert out["delta_r"] == pytest.approx(0.0040), out
    assert out["says"] == tls.UNDECIDED, out
    assert "margin" in out["reading"], out


def test_an_r_difference_outside_the_margin_decides():
    """The other side, so the margin is pinned rather than only named. A
    0.0040 difference is inside 0.005 and a 0.0100 one is outside, so a
    margin moved in either direction fails one of these two arms."""
    out = _witness_with_delta(0.0100)
    assert out["delta_r"] == pytest.approx(0.0100), out
    assert out["says"] == tls.TOTAL, out
    assert out["says"] != tls.UNDECIDED
