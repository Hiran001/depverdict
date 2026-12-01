# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The XML reader returns the Mogul outlier classes.

`geometry_outliers` maps the `mog-bond-outlier`, `mog-angle-outlier`,
`mog-torsion-outlier` and `mog-ring-outlier` elements as well as
`bond-outlier`, `angle-outlier` and `plane-outlier`. The Mogul elements
carry the ligand-geometry findings of a report, which are therefore
returned together with the standard-geometry ones.

The two element families spell every field differently, so the negative
controls here check that a Mogul row is read with Mogul's attribute names
and is not filled with Nones by the standard-geometry names.
"""
import pathlib
import xml.etree.ElementTree as ET

import pytest

from depverdict.diagnose.valreport import ValidationReport

HERE = pathlib.Path(__file__).parent


def _write(tmp_path, body: str) -> str:
    p = tmp_path / "val.xml"
    p.write_text(
        '<?xml version="1.0"?>\n'
        '<wwPDB-validation-information>\n'
        '<Entry pdbid="TEST"/>\n' + body +
        '</wwPDB-validation-information>\n')
    return str(p)


def test_mogul_bond_outlier_is_returned(tmp_path):
    """A `mog-bond-outlier` row is returned with every field read."""
    x = _write(tmp_path, '''
<ModelledSubgroup chain="C" resnum="2" resname="PO4" said="F">
  <mog-bond-outlier atoms="P,O1" numobs="243" mean="1.50" stdev="0.02"
                    mindiff="0.00" Zscore="2.60" obsval="1.56"/>
</ModelledSubgroup>
''')
    g = ValidationReport(x).geometry_outliers()
    assert g["n_bond"] == 1, "the Mogul bond outlier was dropped"
    row = g["bond"][0]
    assert row["atoms"] == ["P", "O1"]
    assert row["observed"] == pytest.approx(1.56)
    assert row["z"] == pytest.approx(2.60)
    assert row["report_mean"] == pytest.approx(1.50)
    assert row["report_stdev"] == pytest.approx(0.02)
    assert row["numobs"] == pytest.approx(243)
    assert row["source"] == "mogul"


def test_a_mogul_row_is_not_read_with_standard_geometry_names(tmp_path):
    """Negative control for a row of nulls.

    Reading `mog-bond-outlier` with `obs`/`z`/`atom0` would return a row
    of Nones that still counts as a flag, so the count would look right
    while the row carried no values.
    """
    x = _write(tmp_path, '''
<ModelledSubgroup chain="C" resnum="2" resname="PO4">
  <mog-bond-outlier atoms="P,O1" numobs="243" mean="1.50" stdev="0.02"
                    Zscore="2.60" obsval="1.56"/>
</ModelledSubgroup>
''')
    row = ValidationReport(x).geometry_outliers()["bond"][0]
    assert row["observed"] is not None, "read with the wrong attribute name"
    assert row["z"] is not None, "read with the wrong attribute name"
    assert row["atoms"], "read with the wrong attribute name"


def test_a_mogul_torsion_carries_no_z_and_none_is_invented(tmp_path):
    """Mogul flags a torsion by local density, not by a Z.

    Inventing one would fabricate a quantity the instrument does not
    produce.
    """
    x = _write(tmp_path, '''
<ModelledSubgroup chain="B" resnum="401" resname="GOL">
  <mog-torsion-outlier atoms="O1,C1,C2,C3" numobs="154" mean="60.0"
                       stdev="10.0" mindiff="0.0" local_density="0.00"
                       obsval="-126.62"/>
</ModelledSubgroup>
''')
    g = ValidationReport(x).geometry_outliers()
    assert g["n_torsion"] == 1
    row = g["torsion"][0]
    assert row["z"] is None, "a Z was invented for a Mogul torsion outlier"
    assert row["local_density"] == pytest.approx(0.0)
    assert row["observed"] == pytest.approx(-126.62)


def test_a_mogul_element_without_atoms_raises_rather_than_returning_nulls(tmp_path):
    """A schema this reader was not written against must not read as empty."""
    x = _write(tmp_path, '''
<ModelledSubgroup chain="C" resnum="2" resname="PO4">
  <mog-bond-outlier numobs="243" mean="1.50" stdev="0.02" Zscore="2.60"
                    obsval="1.56"/>
</ModelledSubgroup>
''')
    with pytest.raises(ValueError, match="atoms"):
        ValidationReport(x).geometry_outliers()


def test_standard_geometry_rows_still_read_and_are_labelled(tmp_path):
    """The standard-geometry family is read and labelled with its source.

    The two families must be distinguishable: the archive validates
    standard geometry against Engh-Huber at |Z| > 5 and Mogul at |Z| > 2,
    so a consumer needs the source to apply the right bar.
    """
    x = _write(tmp_path, '''
<ModelledSubgroup chain="A" resnum="29" resname="ALA">
  <angle-outlier atom0="CA" atom1="C" atom2="O" obs="121.89" mean="117.19"
                 stdev="2.33" z="2.02"/>
</ModelledSubgroup>
''')
    g = ValidationReport(x).geometry_outliers()
    assert g["n_angle"] == 1
    row = g["angle"][0]
    assert row["atoms"] == ["CA", "C", "O"]
    assert row["z"] == pytest.approx(2.02)
    assert row["source"] == "standard_geometry"
    assert g["n_standard_geometry"] == 1 and g["n_mogul"] == 0


def test_a_report_with_no_outliers_returns_empty_lists_not_a_pass(tmp_path):
    """On an empty input: empty lists, and no claim that the model is clean.

    An empty list is a fact about the report. A class a report does not
    assess is not a class it found clean.
    """
    x = _write(tmp_path, '<ModelledSubgroup chain="A" resnum="1" resname="ALA"/>')
    g = ValidationReport(x).geometry_outliers()
    assert g["n_bond"] == 0 and g["n_torsion"] == 0 and g["n_mogul"] == 0
    assert "not a statement that the model has none" in g["what_this_is"]
