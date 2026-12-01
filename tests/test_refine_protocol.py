# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for reading a refinement program's own command script."""
from __future__ import annotations

import pathlib
import tempfile

from depverdict.refine import protocol as P
from depverdict.refine import refmac as R

#: A PDB-REDO script, written inline rather than read from a file, so
#: the fixture carries no local path into the repository and runs
#: anywhere.
PDBREDO = """#Refmac command script from PDB-REDO 8.08
#
#Use of riding hydrogens
make hydrogen ALL
#B-factor model selection
refi bref ISOT
#Solvent related settings
scal type SIMP lssc function a sigma n
solvent YES
solvent vdwprobe 1.0 ionprobe 0.7 rshrink 0.7
tlsd waters exclude
#Restraint weights
weight  MATRIX 0.01
temp 0.50
"""


def _write(text: str) -> str:
    d = tempfile.mkdtemp()
    p = pathlib.Path(d) / "script.refmac"
    p.write_text(text)
    return str(p)


def test_every_field_the_script_states_is_read() -> None:
    d = P.read(_write(PDBREDO))
    assert d["readable"] is True
    st = d["stated"]
    assert st["b_factor_model"] == "ISOT"
    assert st["tls"] is True
    assert st["weight"] == "MATRIX 0.01"
    assert st["solvent_probes"] == {"vdwprobe": 1.0, "ionprobe": 0.7,
                                    "rshrink": 0.7}
    # `temp` is REFMAC's B-factor restraint weight, not damping (`DAMP`).
    assert st["b_restraint_weight"] == 0.5
    assert st["hydrogens"] == "ALL"
    assert "PDB-REDO 8.08" in st["written_by"]
    # What the script does not state is named, not filled from a default.
    assert "ncyc" in d["absent"]


def test_isotropic_beside_tls_decides_residual() -> None:
    """The script settles a question a coordinate file cannot.

    `diagnose.tls` reads a deposited model as UNDECIDED between
    residual and total parameters. With that unknown, supplying the
    TLS groups to a re-refinement could count the TLS contribution
    twice instead of restoring it. A script stating an isotropic B
    model beside TLS decides that the B factors are residual.
    """
    a = P.adp_are_residual(P.read(_write(PDBREDO)))
    assert a["decided"] is True
    assert a["residual"] is True
    assert "RESIDUAL" in a["why"]


def test_an_unstated_b_model_decides_nothing() -> None:
    """A script stating no B model leaves the question open.

    Reading a default here would assume the answer the reader exists
    to take from the script, with nothing in the record to show it.
    """
    a = P.adp_are_residual(P.read(_write("#nothing useful\nncyc 10\n")))
    assert a["decided"] is False
    assert a["residual"] is None
    assert "states no B-factor model" in a["why"]


def test_anisotropic_with_no_tls_is_total() -> None:
    a = P.adp_are_residual(P.read(_write("refi bref ANIS\nncyc 5\n")))
    assert a["decided"] is True
    assert a["residual"] is False
    assert "TOTAL" in a["why"]


def test_an_absent_or_empty_file_states_no_protocol() -> None:
    """Emptiness is reported, not read as a clean protocol."""
    d = P.read("/no/such/script.refmac")
    assert d["readable"] is False
    assert not d["stated"]
    assert "no such file" in " ".join(d["notes"])

    e = P.read(_write("   \n\n"))
    assert e["readable"] is False
    assert "empty" in " ".join(e["notes"])

    a = P.adp_are_residual(d)
    assert a["decided"] is False


def test_every_difference_from_our_defaults_is_reported() -> None:
    """Every difference is reported, not only the first.

    The default keywords differ from this script in four fields at
    once, and naming one of them would suggest a single cause.
    """
    diff = P.differs_from(P.read(_write(PDBREDO)), R.DEFAULT_KEYWORDS)
    assert diff["comparable"] is True
    fields = sorted(x["field"] for x in diff["differences"])
    assert fields == ["b_restraint_weight", "solvent_probes", "tls",
                      "weight"], fields
    byfield = {x["field"]: x for x in diff["differences"]}
    assert byfield["weight"]["the_protocol"] == "MATRIX 0.01"
    assert byfield["weight"]["these_keywords"] == "AUTO"


def test_no_protocol_means_no_difference_is_claimed() -> None:
    """The negative half: an empty difference list is not agreement.

    With no script read, `differs_from` reports the pair as not
    comparable. Zero differences alone would read as agreement when
    nothing was compared.
    """
    diff = P.differs_from(P.read("/no/such/file"), R.DEFAULT_KEYWORDS)
    assert diff["comparable"] is False
    assert diff["differences"] == []
    assert "nothing is compared" in diff["why"]
