"""An RSRZ outlier that moves from conformer A to conformer B of one residue
is one issue cleared and one new, not UNCHANGED; blank conformers compare as
before."""
from depverdict.diagnose import report_issues

ENTRY = ('<Entry pdbid="SYNT" PDB-resolution="2.00" clashscore="1.0" '
         'attemptedValidationSteps="molprobity,eds" WilsonBestimate="30.1" '
         'DataAnisotropy="0.12" TwinL="0.49" TwinL2="0.33" '
         'numMillerIndices="10000"/>')


def _rep(tmp, name, rows):
    p = tmp / name
    p.write_text('<?xml version="1.0"?><wwPDB-validation-information>'
                 + ENTRY + "".join(rows) + "</wwPDB-validation-information>")
    return str(p)


def _row(z, alt=""):
    a = f' altcode="{alt}"' if alt else ""
    return (f'<ModelledSubgroup chain="A" resnum="20" resname="SER" '
            f'rsrz="{z}"{a}></ModelledSubgroup>')


def _counts(c):
    t = c.get("totals") or {}
    return t.get("cleared"), t.get("new"), c.get("round")


def test_an_outlier_moving_between_conformers_is_cleared_and_new(tmp_path):
    c = report_issues.compare(
        _rep(tmp_path, "b.xml", [_row(3.1, "A"), _row(0.4, "B")]),
        _rep(tmp_path, "a.xml", [_row(0.4, "A"), _row(3.1, "B")]))
    cleared, new, rnd = _counts(c)
    assert (cleared, new) == (1, 1), (rnd, c.get("why"), c.get("totals"))


def test_blank_conformers_compare_as_before(tmp_path):
    c = report_issues.compare(_rep(tmp_path, "b.xml", [_row(3.1)]),
                              _rep(tmp_path, "a.xml", [_row(0.4)]))
    cleared, new, rnd = _counts(c)
    assert (cleared, new) == (1, 0), (rnd, c.get("why"), c.get("totals"))
