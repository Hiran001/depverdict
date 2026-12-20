# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Convert a PDB-format model to PDBx/mmCIF so every check can run.

Roughly half the registry reads mmCIF categories a PDB file does not
carry. Measured on four packages, `21` to `22` of `39` checks could not
run from the PDB, and `8` to `10` could not run from the mmCIF. The
conversion is performed here so that a PDB-format model receives the
same checks.

The converter is `pdb_extract`, which CCP4 ships and which the wwPDB
documents for this purpose. The requirement on the conversion is that
the converted file declares no connectivity its source does not. A
`_struct_conn` row derived from interatomic distance would supply both
the observation and the expectation to the check that reads it, so
that check would pass on a link the depositor did not declare.

`pdb_extract` writes `_struct_conn` with `0` rows, so it declares no
connection of its own, and it does not carry the LINK records of its
source. Where the source declares connections and the conversion wrote
none, they are copied into the converted file and the number written
is asserted to equal the number declared. A conversion that declares
more connections than the source is refused. A check reading a
category the conversion left empty reports that it could not run.

Not converted: `_entity_poly_seq` and `_struct_ref_seq` come back
empty, because the construct's sequence is not in a coordinate file and
deriving it from the modelled residues would compare the model against
itself. The checks that read them stay unrun, and the sequence is
requested as an input.
"""
from __future__ import annotations

import pathlib
import shutil
import tempfile

#: Categories a converter must not populate from coordinates alone,
#: because that would supply an expectation to the checks that read
#: them. `to_mmcif` enforces this on the connection rows: a converted
#: file that declares more connections than its source is refused.
MUST_NOT_INVENT = ("_struct_conn.", "_struct_conn_type.")


class ConversionError(RuntimeError):
    """The conversion could not be performed, with the reason."""


def find_pdb_extract() -> str:
    """The converter's full path where it is found, in CCP4 or on PATH, and
    otherwise its bare name. On Windows a bare name does not start a
    `.bat`."""
    return available()["program"] or "pdb_extract"


def available() -> dict:
    """Whether a conversion could be attempted, with the reason if not."""
    from . import ccp4
    p = ccp4.find_program("pdb_extract")
    if p:
        return {"usable": True, "program": str(p), "how": "ccp4"}
    direct = shutil.which("pdb_extract")
    if direct:
        return {"usable": True, "program": direct, "how": "path"}
    return {"usable": False, "program": None, "how": None,
            "why": ("pdb_extract was not found. CCP4 ships it. Without "
                    "it a PDB-format model cannot be converted here, and "
                    "the checks that read mmCIF categories stay unrun "
                    "rather than being run against invented values.")}


def is_pdb_format(path) -> bool:
    """Does this file parse as PDB rather than mmCIF?

    Decided by content rather than by the suffix: a `.pdb` holding
    mmCIF and a `.cif` holding PDB both occur.
    """
    p = pathlib.Path(path)
    try:
        head = p.read_text(errors="ignore")[:8192]
    except OSError:
        return False
    if "data_" in head and "_atom_site." in head:
        return False
    for ln in head.splitlines():
        if ln.startswith(("ATOM  ", "HETATM", "CRYST1", "HEADER", "REMARK")):
            return True
    return False


def to_mmcif(model, out_dir=None, *, refinement: str = "REFMAC") -> dict:
    """Convert `model` to mmCIF. Returns a dict describing what happened.

    The output is written as `<stem>.cif` inside `out_dir`, or inside a
    new temporary directory when none is given. The input is not
    modified, on the precondition that `out_dir` is not the directory
    of a PDB-format source that is itself named `<stem>.cif`, where the
    two paths coincide. Every caller in this package passes a directory
    of its own.

    The returned dict always carries `converted`. When that is true it
    also carries the path, the program, and a `note` for the caller to
    show with any result: a report over a converted file describes a
    file the depositor does not hold.
    """
    src = pathlib.Path(model)
    if not src.is_file():
        raise ConversionError(f"no such file: {src}")
    if not is_pdb_format(src):
        return {"converted": False, "needed": False,
                "reason": "the model is already mmCIF, so nothing was done",
                "path": str(src)}
    av = available()
    if not av["usable"]:
        return {"converted": False, "reason": av["why"], "path": str(src)}

    out_dir = pathlib.Path(out_dir or tempfile.mkdtemp(prefix="depverdict_cif_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    staged = out_dir / src.name
    if staged.resolve() != src.resolve():
        shutil.copy2(src, staged)
    out = out_dir / (src.stem + ".cif")

    from . import ccp4
    exe = find_pdb_extract()
    cp, how = ccp4.run([exe, "-r", refinement,
                        "-iPDB", staged.name, "-o", out.name],
                       timeout=1800, cwd=str(out_dir))
    if cp.returncode != 0 or not out.is_file():
        raise ConversionError(
            f"pdb_extract exited {cp.returncode} and wrote "
            f"{'no file' if not out.is_file() else 'a file'}. "
            f"{((cp.stderr or '') + (cp.stdout or ''))[-300:]}")

    # Postcondition on connectivity. Deriving a bond from interatomic
    # distance supplies the expectation to the check that reads it, so
    # a link the depositor did not declare would read as declared.
    # Copying a LINK record the depositor wrote preserves their
    # declaration, and dropping it would make a declared bond read as
    # undeclared.
    #
    # `pdb_extract` drops LINK records. Measured on three models that
    # each declare a covalent link in a LINK record, the conversion
    # wrote `0` `_struct_conn` rows. The source's own connections are
    # therefore carried forward below, and the converted file may
    # declare no more connections than the source did. More rows than
    # the source means derivation, and the conversion is refused.
    import gemmi
    from . import inputs as _inp
    src_st, _ = _inp.read_structure(str(src))
    n_src = len(getattr(src_st, "connections", ()) or ()) if src_st else 0
    text = out.read_text(errors="ignore")
    rows = sum(1 for ln in text.splitlines()
               if ln.strip().startswith(("covale", "disulf", "metalc")))
    if rows > n_src:
        raise ConversionError(
            f"the converted file declares {rows} connection(s) and the "
            f"source declared {n_src}. The excess can only have been "
            f"derived from coordinates, which supplies the expectation "
            f"to every check that reads it. This conversion is refused.")
    carried = 0
    if n_src and rows == 0:
        # Carry the depositor's own declarations across. Written through
        # gemmi so the result is the source's connections and not a
        # re-derivation: `setup_entities` does not add connections, and
        # the count is asserted below.
        from . import inputs as _inputs
        conv_st, _note = _inputs.read_structure(str(out))
        if conv_st is None:
            raise ConversionError(
                f"the converted file could not be read back to carry the "
                f"source's {n_src} connection(s): {_note}")
        conv_st.connections = src_st.connections
        doc = conv_st.make_mmcif_document()
        doc.write_file(str(out))
        chk, _ = _inputs.read_structure(str(out))
        carried = len(getattr(chk, "connections", ()) or ()) if chk else 0
        if carried != n_src:
            raise ConversionError(
                f"carrying the source's connections wrote {carried} of "
                f"{n_src}. A partial carry is worse than none: the ones "
                f"lost would read as undeclared.")

    return {
        "converted": True,
        "path": str(out),
        "source": str(src),
        "program": av["program"],
        "how": how,
        "connections_carried": carried,
        "note": (
            "the checks were run against an mmCIF converted from the "
            "supplied PDB by pdb_extract, because roughly half the "
            "registry reads categories a PDB file does not carry. THE "
            "SUPPLIED FILE IS UNCHANGED. The conversion declares nothing "
            "it cannot read: the sequence and provenance categories come "
            "back empty and the checks that read them report that they "
            "could not run, rather than being satisfied by a value "
            "derived from the coordinates."),
    }


def reflections_to_mmcif(mtz, out_dir=None) -> dict:
    """Convert an MTZ to an mmCIF reflection file.

    The validation service takes mmCIF for both the model and the data.
    Without the data it still issues a report, but that report carries
    no data-related metrics, and `DCC_R` and `DCC_Rfree` are the two
    measures this package holds out of the target selection to carry
    the comparison. A report fetched without data would leave that
    pair empty and the comparison resting on the four measures whose
    targets the first report selected.

    The conversion changes the representation only, and asserts it: the
    reflection count in equals the count out. Nothing is selected,
    scaled or merged.
    """
    import gemmi
    src = pathlib.Path(mtz)
    if not src.is_file():
        raise ConversionError(f"no such file: {src}")
    if src.suffix.lower() in (".cif", ".mmcif", ".ent"):
        return {"converted": False, "path": str(src),
                "reason": "already mmCIF, so nothing was done"}
    out_dir = pathlib.Path(out_dir or tempfile.mkdtemp(prefix="depverdict_sf_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (src.stem + "_sf.cif")
    m = gemmi.read_mtz_file(str(src))
    n_in = m.nreflections
    conv = gemmi.MtzToCif()
    conv.with_history = False
    # The converter's comment block names the source file by its absolute
    # path and repeats the MTZ title and dataset names. The converted file
    # is what the validation service receives, so the block is switched
    # off and the output carries the cell, the symmetry and the
    # reflections only.
    conv.with_comments = False
    text = conv.write_cif_to_string(m)
    # Checked on the text before it is written, so a converter release
    # that records its source in some other way stops here.
    resolved = src.resolve()
    for local_name in (str(resolved), str(resolved.parent), src.name):
        if local_name in text:
            raise ConversionError(
                f"the converted reflection file would carry {local_name!r} "
                f"in its content, which is a local name the validation "
                f"service must not be sent. Nothing was written.")
    out.write_text(text)
    # Postcondition: the reflection count is unchanged. A conversion
    # that dropped reflections would change the data the service
    # judges, and the report would describe a dataset nobody holds.
    try:
        blocks = gemmi.as_refln_blocks(gemmi.cif.read(str(out)))
        n_out = sum(len(b.make_miller_array()) for b in blocks)
    except Exception as exc:                                  # noqa: BLE001
        raise ConversionError(
            f"the converted reflection file could not be read back: "
            f"{exc}") from exc
    if n_out != n_in:
        raise ConversionError(
            f"the conversion wrote {n_out} reflection(s) from {n_in}. A "
            f"representation change must not alter the data, and a report "
            f"obtained on a different set is about a dataset nobody holds.")
    return {"converted": True, "path": str(out), "source": str(src),
            "reflections": n_in,
            "note": (f"the reflections were converted from MTZ to mmCIF for "
                     f"the validation service, which takes mmCIF only. "
                     f"{n_in} reflection(s) in and {n_out} out; nothing was "
                     f"selected, scaled or merged.")}
