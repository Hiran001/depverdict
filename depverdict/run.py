# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Assemble the context and run every check."""
from __future__ import annotations
import pathlib
import gemmi
from .cif import Cif
from .safety import ReadOnlyGuard
from .checks import registry
from .checks import (format, entity, metadata, data, numbers,   # noqa: F401
                     consistency, ligand, density_support,      # (import registers them)
                     contacts, occupancy)


# What a file's first bytes say it is, where this package cannot read it.
# Detected from the content and not from the extension, because the
# extension may not match the bytes.
_BINARY_SIGNATURES = (
    (b"PK\x03\x04", "a zip-based document (.docx, .odt, .xlsx and the "
                      "rest). Export it as plain text or Markdown and pass "
                      "that"),
    (b"%PDF", "a PDF. Extract the text and pass that"),
    (b"\xd0\xcf\x11\xe0", "an older Microsoft Office document (.doc). "
                             "Export it as plain text and pass that"),
    (b"{\\rtf", "an RTF document. Export it as plain text and pass that"),
)


# The one decoding strategy, used for every text input: UTF-8 first,
# Latin-1 second, no platform default and no replacement characters.
#
#   - `read_text()` with no encoding takes the locale's preferred codec,
#     which is UTF-8 on most Linux systems and cp1252 on a default
#     Windows install, so the same notes file could be read under
#     different codecs on different machines. The codec is therefore
#     named.
#   - `errors="replace"` turns any byte the codec rejects into U+FFFD. The
#     numeric patterns here read Å, λ and ordinary hyphens, and a quantity
#     whose unit has been replaced is one the comparison does not find,
#     which looks the same as a document that never stated the value.
#   - Latin-1 decodes every byte sequence, so it is the fallback and
#     comes second. Applied before UTF-8 it would read a UTF-8 document
#     as mojibake without an error.
_TEXT_ENCODINGS = ("utf-8", "latin-1")


def _unsupported_text_format(path) -> str:
    """Why this file cannot be read as accompanying text, or an empty string.

    Returns a reason a depositor can act on. Refused are a recognised
    binary signature, null bytes in the first 4 kB, and a file that no
    declared codec decodes. Latin-1 decodes every byte sequence, so the
    first two tests are the ones that refuse a binary file. Such a file
    decoded with errors replaced would be a string of replacement
    characters that satisfies every emptiness test and compares to nothing.
    """
    try:
        head = path.open("rb").read(8)
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    for sig, what in _BINARY_SIGNATURES:
        if head.startswith(sig):
            return f"this is {what}"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    if b"\x00" in raw[:4096]:
        return ("this is not text: it carries null bytes in its first 4 kB, "
                "so decoding it would produce replacement characters rather "
                "than words")
    for enc in _TEXT_ENCODINGS:
        try:
            raw.decode(enc)
        except UnicodeDecodeError:
            continue
        return ""
    return (f"this file does not decode as text in any of "
            f"{', '.join(_TEXT_ENCODINGS)}")


def _decode(path) -> str:
    """The file's text, under the declared strategy and nothing else.

    Each codec but the last is tried in turn and the last is applied with
    no fallback, so a `UnicodeDecodeError` from it propagates. With
    Latin-1 last every byte sequence decodes, so a binary file is screened
    by `_unsupported_text_format` before this is called.
    """
    raw = path.read_bytes()
    for enc in _TEXT_ENCODINGS[:-1]:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode(_TEXT_ENCODINGS[-1])


def read_reflections(path) -> tuple:
    """(mtz_or_None, format_name, [errors]) for a reflection file.

    Two formats are read, because the archive distributes
    structure-factor mmCIF and most refinement programs write MTZ. A
    depositor who supplies the archive's own `-sf.cif` is supplying
    reflection data.

    The conversion is asserted. `convert_block_to_mtz` returns an object
    whether or not it carries anything usable, and the converted object's
    resolution range is not populated until `update_reso` is called:
    without it `resolution_high()` is nan, which compares false against
    every bound. The postcondition is therefore checked here, and a
    conversion that produces no reflections, no cell or no finite
    resolution is reported as a failure and not returned.
    """
    import math
    errors = []
    try:
        return gemmi.read_mtz_file(str(path)), "mtz", errors
    except Exception as e:
        errors.append(f"as MTZ: {type(e).__name__}: {e}"[:200])
    try:
        blocks = gemmi.as_refln_blocks(gemmi.cif.read(str(path)))
        if not blocks:
            raise ValueError("no reflection block in this mmCIF")
        mtz = gemmi.CifToMtz().convert_block_to_mtz(blocks[0])
        mtz.update_reso()
        res = mtz.resolution_high()
        if mtz.nreflections <= 0:
            raise ValueError("converted, but carries no reflections")
        if not mtz.cell.is_crystal():
            raise ValueError("converted, but carries no unit cell")
        if res is None or math.isnan(res) or res <= 0:
            raise ValueError(f"converted, but the resolution is {res}")
        return mtz, "sf-mmcif", errors
    except Exception as e:
        errors.append(f"as structure-factor mmCIF: "
                      f"{type(e).__name__}: {e}"[:200])
    return None, "", errors


def _read_reference(paths, ctx) -> None:
    """Load the construct's sequence, or record why it could not be.

    A reference that was supplied and could not be read is a different
    fact from no reference, as for the reflection file and the
    accompanying text, and only one of the two is fixed by supplying
    something. The registry reports them differently and needs the list
    to tell them apart.

    The first readable file is used and the rest are recorded as unused
    and not concatenated: two FASTA files are two references, and
    joining them would compare the deposition against a chimera.
    """
    texts, unread = [], []
    for p in (paths or []):
        q = pathlib.Path(p).expanduser()
        if not q.is_file():
            unread.append({"path": str(q), "error": "not a file"})
            continue
        # The same screen the accompanying text gets. `_decode` falls
        # through to Latin-1, which decodes every byte sequence, so the
        # `UnicodeDecodeError` arm below does not fire on a binary file.
        # Without the screen a binary file passed as the reference would
        # be read as a sequence and compared against the model.
        unsupported = _unsupported_text_format(q)
        if unsupported:
            unread.append({"path": str(q), "error": unsupported})
            continue
        unsupported = _unsupported_text_format(q)
        if unsupported:
            unread.append({"path": str(q), "error": unsupported})
            continue
        try:
            texts.append((str(q), _decode(q)))
        except (OSError, UnicodeDecodeError) as e:
            unread.append({"path": str(q),
                           "error": f"{type(e).__name__}: {e}"})
    ctx.reference_sequence_unreadable = unread
    if not texts:
        return
    path, text = texts[0]
    ctx.reference_sequence = text
    ctx.reference_sequence_source = path
    for extra, _t in texts[1:]:
        ctx.reference_sequence_unreadable.append(
            {"path": extra,
             "error": "not used: the first readable reference was taken "
                      "and two files are two references, not one"})


def build_context(model: str, sf: str = "", notes: list[str] | None = None,
                  guard: ReadOnlyGuard | None = None,
                  reference_sequence: list[str] | None = None,
                  maps: str = "",
                  standards: dict | None = None,
                  convert_pdb: bool = True,
                  restraint_dictionaries: list[str] | None = None,
                  ) -> registry.Context:
    """Everything the checks share, for one set of inputs
    (`_build_context`). A call that raises after converting a PDB-format
    model removes the converted copy before the exception leaves, so no
    copy of the coordinates outlives a failed call either."""
    scratch: list = []
    try:
        return _build_context(
            model, sf, notes, guard, reference_sequence=reference_sequence,
            maps=maps, standards=standards, convert_pdb=convert_pdb,
            restraint_dictionaries=restraint_dictionaries,
            _scratch_dirs=scratch)
    except BaseException:
        import shutil
        for d in scratch:
            shutil.rmtree(d, ignore_errors=True)
        raise


def _build_context(model: str, sf: str = "",
                   notes: list[str] | None = None,
                   guard: ReadOnlyGuard | None = None,
                   reference_sequence: list[str] | None = None,
                   maps: str = "",
                   standards: dict | None = None,
                   convert_pdb: bool = True,
                   restraint_dictionaries: list[str] | None = None,
                   _scratch_dirs: list | None = None,
                   ) -> registry.Context:
    """Everything the checks share, for one set of inputs.

    `standards` is the caller's own, for a check that applies a figure or
    switches an arm the caller decides on. A copy is taken, so the
    caller's dict is not mutated by a check and a second run cannot
    inherit the first one's.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    # A PDB-format model is converted so that the whole registry can run.
    # Roughly half the checks read mmCIF categories a PDB file does not
    # carry: measured on four supplied packages, 21 to 22 of 39 could
    # not run from the PDB and 8 to 10 could not run from the mmCIF.
    #
    # The converter is pdb_extract and never a geometry-inferring one.
    # gemmi's make_mmcif_document() derives _struct_conn from distance,
    # so a covalent link the PDB file does not declare is written into
    # the converted file and the undeclared-link check then finds
    # nothing: on a package with an undeclared ligand-to-serine bond the
    # PDB gives 2 undeclared-link findings and the gemmi conversion
    # gives 0. depverdict.convert asserts that postcondition and refuses
    # any converter that writes connectivity.
    _conv = None
    # A converted copy is written into a directory of its own, recorded
    # on the context and removed by `release` once the checks that read it
    # have run, so no copy of the coordinates outlives the call.
    _scratch_dirs = [] if _scratch_dirs is None else _scratch_dirs
    if convert_pdb:
        try:
            from . import convert as _convert
            _out = None
            if _convert.is_pdb_format(mp):
                import tempfile
                _out = tempfile.mkdtemp(prefix="depverdict_cif_")
                _scratch_dirs.append(_out)
            _conv = _convert.to_mmcif(str(mp), out_dir=_out)
        except Exception as _exc:                            # noqa: BLE001
            try:
                _needed = _convert.is_pdb_format(mp)
            except Exception:                                # noqa: BLE001
                _needed = True
            _conv = {"converted": False, "needed": _needed,
                     "reason": f"{type(_exc).__name__}: {_exc}"}
    # A conversion that failed is reported. Otherwise the run would look
    # like one where conversion was never attempted, and the checks that
    # then could not run would read as a property of the package and not
    # as a failure of the conversion.
    _conv_failure = None
    # A model already in mmCIF needed no conversion, and saying one
    # failed would misdescribe the run.
    if (_conv and not _conv.get("converted") and _conv.get("reason")
            and _conv.get("needed", True)):
        _conv_failure = (
            "the model is PDB format and the conversion to mmCIF DID NOT "
            "SUCCEED, so the checks that read mmCIF categories could not "
            "run for that reason rather than because of anything in the "
            "package: " + str(_conv["reason"])[:300])
    if _conv and _conv.get("converted"):
        mp = pathlib.Path(_conv["path"])
    ctx = registry.Context(model_path=str(mp), notes_paths=[],
                           standards=dict(standards or {}))
    ctx.scratch_dirs = _scratch_dirs
    # A PDB-era charge spelling must not cost every geometry check.
    # `pdb_extract` 3.28, which CCP4 9 ships and which is the route the
    # wwPDB documents for a PDB-format model, writes
    # `_atom_site.pdbx_formal_charge` as `2+`. A current parser refuses
    # that, and the whole file then reads as unparseable. The reader
    # below normalises that one field in memory and returns a note saying
    # so, which is carried to the report.
    from . import inputs as _inputs
    ctx.st, _charge_note = _inputs.read_structure(str(mp))
    if _charge_note and not _charge_note.startswith("could not be read"):
        ctx.input_notes = list(getattr(ctx, "input_notes", []))
        ctx.input_notes.append(_charge_note)
    if _conv and _conv.get("converted"):
        ctx.input_notes = list(getattr(ctx, "input_notes", []))
        ctx.input_notes.append(_conv["note"])
        ctx.model_was_converted = True
    if _conv_failure:
        ctx.input_notes = list(getattr(ctx, "input_notes", []))
        ctx.input_notes.append(_conv_failure)
    if str(mp).endswith((".cif", ".mmcif")):
        # The reason an mmCIF could not be read is kept and reported with
        # the checks that could not run. It is a different statement from
        # "this is a PDB file", which would send a depositor to convert a
        # file that is already mmCIF.
        try:
            ctx.cif = Cif(str(mp))
        except Exception as exc:                             # noqa: BLE001
            ctx.cif = None
            ctx.cif_error = f"{type(exc).__name__}: {exc}"
    # The component dictionary on this machine, or None. It is located
    # once here and not by each check, so that a declared requirement on
    # it is evaluated like every other and a coverage gap for want of it
    # is explained by a named requirement.
    try:
        from depverdict.ligand.ccd import find_ccd
        ctx.ccd = find_ccd()
    except Exception:                                        # noqa: BLE001
        ctx.ccd = None
    try:
        ctx.raw_model = _decode(mp)
    except Exception:
        ctx.raw_model = ""
    if sf:
        sp = guard.register(sf)
        ctx.sf_path = str(sp)
        ctx.mtz, ctx.sf_format, errs = read_reflections(sp)
        if ctx.mtz is None:
            # Not a fall-through to "no data". A file was supplied, so the
            # report says that it could not be read and not that none was
            # given: the two states need different actions and only one of
            # them is the depositor's to take.
            ctx.sf_unreadable = [{"path": str(sp), "errors": errs}]
    texts: list = []
    unread: list = []
    for n in (notes or []):
        np_ = pathlib.Path(n).expanduser()
        if not np_.exists():
            # A supplied note that is not there is recorded, so that the
            # missing path shows in the report and coverage does not read
            # as complete without it.
            unread.append({"path": str(np_), "error": "no such file"})
            continue
        if not np_.is_file():
            unread.append({"path": str(np_), "error": "not a regular file"})
            continue
        # A format this cannot read is refused, not transliterated. A
        # binary file decoded with errors replaced becomes a string of
        # replacement characters, which satisfies the requirement to have
        # text and contributes nothing a check can compare. The report
        # names the format instead, and the depositor exports the
        # document as text.
        #
        # The path is registered first, so that a file which cannot be
        # opened at all raises from the guard with its own message about
        # permissions and is not reported here as an unrecognised format.
        # The two are different problems with different remedies.
        guard.register(np_)
        unsupported = _unsupported_text_format(np_)
        if unsupported:
            unread.append({"path": str(np_), "error": unsupported})
            continue
        # A path is listed as a note that was used only after its text
        # has been read, so the report cannot name a file the
        # cross-file checks never saw.
        try:
            texts.append(_decode(np_))
        except (OSError, UnicodeDecodeError) as e:
            unread.append({"path": str(np_),
                           "error": f"{type(e).__name__}: {e}"})
            continue
        ctx.notes_paths.append(str(np_))
    ctx.notes_text = "\n".join(texts)
    ctx.notes_unreadable = unread
    # The reference is an input like the others and is registered with
    # the read-only guard, as the model, the reflection file, the
    # accompanying text and the maps are, so that a digest is taken
    # before the run and compared afterwards. A sequence file edited
    # while the run read it then shows in `inputs_intact`.
    #
    # Registration is best-effort here: an unreadable or absent path is
    # already recorded by `_read_reference` with its own reason, and
    # raising at this point would turn a reported absence into a
    # refusal to run at all.
    for _ref in (reference_sequence or []):
        try:
            guard.register(_ref)
        except (OSError, FileNotFoundError):
            pass
    _read_reference(reference_sequence, ctx)
    ctx.maps_path = str(guard.register(maps)) if maps else ""
    # The restraint dictionaries the refinement used. Registered with
    # the guard like every other input, so a digest is taken before
    # the run and a supplied path that does not exist is refused here
    # rather than reported further on as a dictionary that could not
    # be parsed.
    ctx.restraint_dictionaries = [
        str(guard.register(d)) for d in (restraint_dictionaries or [])
        if d]
    return ctx


def release(ctx) -> None:
    """Remove the scratch directories `build_context` made for `ctx`: the
    converted copy of a PDB-format model. Called once the checks that read
    it are done; a context released is not read again."""
    import shutil
    for d in getattr(ctx, "scratch_dirs", None) or []:
        shutil.rmtree(d, ignore_errors=True)
    ctx.scratch_dirs = []


def _reference_notes() -> list:
    """Warnings about the reference data this process's checks read
    (`reference_notes` in a run's result): the dictionary's, where a check
    loaded it (`ligand.ccd.shared`) and the package's search chose it
    without its being named, old or undated
    (`ligand.ccd.selection_warning`).

    ON NOTHING: no dictionary loaded, or one that needs no warning, gives
    an empty list.
    """
    from .ligand import ccd as _ccd
    if _ccd._SHARED is None:
        return []
    w = _ccd.selection_warning(_ccd._SHARED.path)
    return [w] if w else []


def run(model: str, sf: str = "", notes: list[str] | None = None,
        reference_sequence: list[str] | None = None,
        maps: str = "", standards: dict | None = None,
        convert_pdb: bool = True,
        restraint_dictionaries: list[str] | None = None) -> dict:
    guard = ReadOnlyGuard()
    ctx = build_context(model, sf, notes, guard,
                        convert_pdb=convert_pdb,
                        reference_sequence=reference_sequence,
                        maps=maps, standards=standards,
                        restraint_dictionaries=restraint_dictionaries)
    try:
        findings = registry.run_all(ctx)
    finally:
        release(ctx)
    integrity = guard.verify_unchanged()
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    return {"model": model, "structure_factors": sf, "notes": ctx.notes_paths,
            "structure_factors_format": ctx.sf_format,
            "structure_factors_unreadable": getattr(ctx, "sf_unreadable", []),
            # Carried to the report so that a normalised read is visible.
            "input_notes": list(getattr(ctx, "input_notes", [])),
            # The reference data this run read that needs attention: the
            # dictionary chosen by the package's search, not named, and old
            # or undated (`ligand.ccd.selection_warning`).
            "reference_notes": _reference_notes(),
            "notes_unreadable": getattr(ctx, "notes_unreadable", []),
            "counts": counts, "findings": [f.as_dict() for f in findings],
            "inputs_intact": integrity["intact"], "integrity": integrity}
