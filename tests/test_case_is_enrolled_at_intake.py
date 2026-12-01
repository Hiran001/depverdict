# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A case is in the set from intake, and its record only ever grows.

`run_case.py` enrols a case before it selects any file, so an ambiguous
directory, a package with no files and a package with no coordinate
file each leave a record. A result set assembled from the emitted
records therefore has a row for every directory, and a manifest
reconciles to the number enrolled.

The record is appended, never replaced. A refusal adds its reason to
the enrolled record, and so does a success: resolving an ambiguous
selection with `--model` keeps the enrolment time and the stage that
recorded the stop.

One name is one package. The case id is derived from the package path
and the name, and a second directory given a name already held is
refused, so one record never carries stages from two packages.

One completion rule, shared with the summariser. A record written
before the `state` field existed is read by its verdict, in
`summarise_cases.is_processed`, which the writer imports. Both readers
therefore agree on whether such a record is complete, and a rerun does
not replace one that carries a completed adjudication.

An input's role comes from a parser. The categories a file declares
decide whether it is a model or reflection data, so a CIF comment
naming `_atom_site.` in a reflection file does not change its role, and
neither does a header longer than a fixed read window.

ON NOTHING: a package that is not a directory is refused before an id
can be assigned, because there is nothing to enrol. That is the one
case with no record, and it is the one where no case exists.

Not established: that a processed case is correct. The arms establish
that a case that could not be processed is still counted, and that no
run replaces what an earlier run or a person wrote.

Requires `tests/synthetic/`, which `tests/make_synthetic.py` writes.
The arms that need a model the checker can read report NOT RUN without
it.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from cannot_run import not_run, skip_types                   # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench" / "run_case.py"
SYN = ROOT / "tests" / "synthetic"
MODEL = SYN / "synthetic.cif"


class FixturesAbsent(Exception):
    """The synthetic model this suite reads is not on disk."""


def _need_model() -> pathlib.Path:
    if not MODEL.is_file():
        not_run(f"{MODEL} is absent. Run tests/make_synthetic.py.",
                FixturesAbsent)
    return MODEL


def _runner():
    """The runner as a module, for the helpers the arms call directly."""
    import importlib.util
    sys.path.insert(0, str(ROOT / "bench"))
    spec = importlib.util.spec_from_file_location("rc", RUNNER)
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    return rc


def _run(pkg: pathlib.Path, out: pathlib.Path, *extra):
    r = subprocess.run(
        [sys.executable, "-I", str(RUNNER), str(pkg), "--out", str(out),
         *extra],
        capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    return r


def _records(out: pathlib.Path):
    return sorted(out.glob("*.json"))


def _reflection_digest(path: pathlib.Path) -> str:
    """A digest of the reflections a file holds, not of its bytes.

    Two files whose headers differ and whose Miller rows do not have
    different byte digests and the same reflection digest, which is the
    quantity the arms below compare: the selection must put the same
    measured data in front of the checker whatever text precedes it.
    """
    import gemmi
    doc = gemmi.cif.read(str(path))
    h = hashlib.sha256()
    for block in doc:
        tab = block.find_mmcif_category("_refln.")
        if not tab:
            continue
        h.update("|".join(tab.tags).encode())
        for row in tab:
            h.update("|".join(row).encode())
    return h.hexdigest()


def _stage_reasons(rec: dict) -> list[str]:
    return [s.get("reason", "") for s in rec.get("stages") or []]


def _stage_states(rec: dict) -> list[str]:
    return [s.get("state", "") for s in rec.get("stages") or []]


# --------------------------------------------------------------- intake


def test_an_empty_package_is_still_enrolled() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "empty_case"
        pkg.mkdir()
        out = d / "cases"
        r = _run(pkg, out)
        recs = _records(out)
        assert recs, (
            "a package with no files produced no record, so the case "
            f"vanishes from a set built from the emitted files. "
            f"stdout: {r.stdout[-300:]}")
        rec = json.loads(recs[0].read_text())
        assert rec["state"] == "no_files", rec["state"]
        assert rec["case_id"].startswith("case-"), rec
        assert rec["not_processed_because"], rec
        assert r.returncode != 0
    print("  ok   an empty package is enrolled and recorded as no_files")


def test_an_ambiguous_selection_is_still_enrolled() -> None:
    """Two candidates for one role.

    The fixture holds two coordinate files, which is what makes the
    selection ambiguous. Two files declaring no coordinates would stop
    at `no_model` without reaching the ambiguity branch, so the state
    is asserted to be `ambiguous_selection`.
    """
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "ambiguous_case"
        pkg.mkdir()
        for n in ("start.cif", "final.cif"):
            shutil.copy(model, pkg / n)
        out = d / "cases"
        r = _run(pkg, out, "--name", "amb")
        recs = _records(out)
        assert recs, (
            "a directory with an unresolved selection produced no "
            f"record. stdout: {r.stdout[-300:]}")
        rec = json.loads(recs[0].read_text())
        assert rec["state"] == "ambiguous_selection", (
            f"two coordinate files gave state {rec['state']!r}, so this "
            f"arm is not reaching the branch it is named for. "
            f"stdout: {r.stdout[-400:]}")
        assert "case_id" in rec and rec["stages"], rec
        assert "start.cif" in rec["not_processed_because"], rec
        assert r.returncode != 0
    print("  ok   two coordinate files stop the case and the reason is kept")


def test_the_record_is_appended_not_replaced() -> None:
    """The enrolled fields survive the refusal that follows."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "appended_case"
        pkg.mkdir()
        out = d / "cases"
        _run(pkg, out)
        rec = json.loads(_records(out)[0].read_text())
        for k in ("case_id", "name", "package", "enrolled",
                  "what_this_means"):
            assert k in rec, f"{k} was lost when the refusal was written"
        assert len(rec["stages"]) >= 1
    print("  ok   the enrolled fields survive the refusal")


def test_the_case_id_is_stable_for_one_package() -> None:
    rc = _runner()
    p = pathlib.Path("/tmp/some_package")
    a = rc._case_id(p, "x")
    b = rc._case_id(p, "x")
    c = rc._case_id(p, "y")
    assert a == b, (a, b)
    assert a != c, (a, c)
    assert a.startswith("case-")
    print(f"  ok   the id is stable for one package and name: {a}")


def test_a_manifest_can_reconcile_to_the_number_enrolled() -> None:
    """Three packages in, three records out, whatever each did."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        out = d / "cases"
        for n in ("one", "two", "three"):
            pkg = d / n
            pkg.mkdir()
            if n == "two":
                for f in ("a.cif", "b.cif"):
                    (pkg / f).write_text("data_x\n_entry.id X\n")
            _run(pkg, out)
        recs = _records(out)
        assert len(recs) == 3, (
            f"3 packages produced {len(recs)} record(s), so a manifest "
            f"cannot reconcile to the number enrolled")
        states = {json.loads(q.read_text())["state"] for q in recs}
        assert states, states
    print(f"  ok   3 packages give 3 records, states {sorted(states)}")


# ------------------------------------------- continuation keeps history


def test_resolving_a_stop_keeps_the_enrolment_and_the_stop() -> None:
    """A success appends to the record. It does not become the record.

    The five quantities the record still carries afterwards: the
    enrolment time of the first run, the stage that recorded the stop,
    that stop's reason, the file the user named, and the state.
    """
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "resolved_case"
        pkg.mkdir()
        for n in ("start.cif", "final.cif"):
            shutil.copy(model, pkg / n)
        shutil.copy(SYN / "synthetic.mtz", pkg / "data.mtz")
        out = d / "cases"
        first = _run(pkg, out, "--name", "res")
        assert first.returncode == 2, first.stdout[-400:]
        was = json.loads((out / "res.json").read_text())
        enrolled, stop_reason = was["enrolled"], was["not_processed_because"]
        assert was["state"] == "ambiguous_selection", was["state"]

        second = _run(pkg, out, "--name", "res", "--model", "start.cif")
        assert second.returncode == 0, second.stdout[-800:]
        now = json.loads((out / "res.json").read_text())

        assert now["state"] == "processed", now["state"]
        assert now["enrolled"] == enrolled, (
            f"the enrolment time became {now['enrolled']!r}, was "
            f"{enrolled!r}. A success that rewrites the record loses when "
            f"the case entered the series.")
        assert now["case_id"] == was["case_id"], (
            now["case_id"], was["case_id"])
        assert "ambiguous_selection" in _stage_states(now), (
            f"stages are {_stage_states(now)}. The stop that made this "
            f"second run necessary is no longer on the record, so "
            f"resolving the case erased the reason it was stopped.")
        assert stop_reason in _stage_reasons(now), (
            f"the stop reason {stop_reason!r} is in no stage: "
            f"{_stage_reasons(now)}")
        assert now["inputs_used"]["model"] == "start.cif", (
            now["inputs_used"])
        chose = [s for s in now["stages"] if s.get("state") == "selection"]
        assert chose and chose[-1]["chosen"]["model"] == "start.cif", chose
        assert "operator" in chose[-1]["chosen_by"]["model"], chose[-1]
        assert now["not_processed_because"] is None, (
            "a processed record still carries not_processed_because, so it "
            "says it both ran and did not")
        print(f"  ok   enrolment {enrolled} and "
              f"{len(now['stages'])} stage(s) survive the success: "
              f"{_stage_states(now)}")


def test_a_run_with_no_prior_stop_records_one_selection_stage() -> None:
    """The negative control for the arm above.

    Carrying history does not mean adding any. A package processed on
    its first run has no stop to keep, so its record shows the selection
    and the processing and no third stage.
    """
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "clean_case"
        pkg.mkdir()
        shutil.copy(model, pkg / "model.cif")
        out = d / "cases"
        r = _run(pkg, out, "--name", "clean")
        assert r.returncode == 0, r.stdout[-800:]
        rec = json.loads((out / "clean.json").read_text())
        assert _stage_states(rec) == ["selection", "processed"], (
            f"a first-run success recorded stages {_stage_states(rec)}, "
            f"so the history being carried is not the history that "
            f"happened")
        assert "continued_from" not in rec, rec.get("continued_from")
    print("  ok   a first-run success records exactly selection, processed")


# --------------------------------------------------- one name, one package


def test_two_packages_cannot_share_one_name() -> None:
    """Different directories, one --name: the first record is untouched.

    The total number of distinct enrolments is asserted as well as the
    per-record fields. A record holding stages from two packages cannot
    be told, field by field, from one case with a longer history.
    """
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        out = d / "cases"
        for n in ("pkg_one", "pkg_two"):
            pkg = d / n
            pkg.mkdir()
            for f in ("a.cif", "b.cif"):
                shutil.copy(model, pkg / f)
        r1 = _run(d / "pkg_one", out, "--name", "shared")
        r2 = _run(d / "pkg_two", out, "--name", "shared")
        assert r1.returncode == 2 and r2.returncode == 2, (
            r1.returncode, r2.returncode)
        recs = _records(out)
        assert len(recs) == 1, [p.name for p in recs]
        rec = json.loads(recs[0].read_text())
        assert rec["package"].endswith("pkg_one"), (
            f"the record now describes {rec['package']}, so the second "
            f"package replaced the first under its name")
        assert len(rec["stages"]) == 1, (
            f"{len(rec['stages'])} stages in one record: two packages "
            f"have been merged into one case. {_stage_reasons(rec)}")
        rc = _runner()
        assert rec["case_id"] == rc._case_id(d / "pkg_one", "shared")
        assert "not resumed" in r2.stdout, r2.stdout[-500:]

        # Distinct enrolments, counted. Given names of their own the two
        # packages are two cases, so the count above is a measurement and
        # not a consequence of there being one name.
        out2 = d / "cases2"
        _run(d / "pkg_one", out2, "--name", "one")
        _run(d / "pkg_two", out2, "--name", "two")
        ids = {json.loads(p.read_text())["case_id"]
               for p in _records(out2)}
        assert len(_records(out2)) == 2 and len(ids) == 2, (
            f"{len(_records(out2))} record(s), {len(ids)} distinct id(s)")
    print("  ok   one name holds one package; two names give 2 enrolments")


def test_the_same_package_resumes_under_its_own_id() -> None:
    """The negative control: the id gate does not refuse a genuine resume."""
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "same_case"
        pkg.mkdir()
        for n in ("start.cif", "final.cif"):
            shutil.copy(model, pkg / n)
        out = d / "cases"
        assert _run(pkg, out, "--name", "same").returncode == 2
        r = _run(pkg, out, "--name", "same", "--model", "final.cif")
        assert r.returncode == 0, (
            f"the same package was refused its own resume, so the gate "
            f"against merging two packages has closed the route the "
            f"ambiguity stop tells the operator to take. "
            f"stdout: {r.stdout[-600:]}")
    print("  ok   the same package resumes under its own id")


# ------------------------------------------ one completion rule, two readers


def _legacy(out: pathlib.Path, pkg: pathlib.Path, name: str,
            **extra) -> pathlib.Path:
    """A record in the shape written before the `state` field existed."""
    rc = _runner()
    body = {"case": name, "case_id": rc._case_id(pkg, name),
            "package": str(pkg), "findings": [],
            "adjudication": {"adjudicated_by": "M. Reviewer",
                             "adjudicated_on": "2026-11-01",
                             "review_complete": True,
                             "per_finding": [], "reference_defects": []}}
    body.update(extra)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(body, indent=1))
    return out / f"{name}.json"


def test_a_legacy_completed_record_is_not_replaced() -> None:
    """A verdict with no `state` field is a completion, to both readers."""
    model = _need_model()
    sys.path.insert(0, str(ROOT / "bench"))
    from summarise_cases import is_processed
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "legacy_pkg"
        pkg.mkdir()
        shutil.copy(model, pkg / "model.cif")
        out = d / "cases"
        path = _legacy(out, pkg, "legacy",
                       verdict={"state": "NOT_READY",
                                "coverage_complete": True})
        assert is_processed(json.loads(path.read_text()))[0] is True
        r = _run(pkg, out, "--name", "legacy")
        rec = json.loads(path.read_text())
        assert r.returncode == 2, (
            f"a legacy completed record was rerun at exit {r.returncode}. "
            f"stdout: {r.stdout[-600:]}")
        assert rec["adjudication"]["adjudicated_by"] == "M. Reviewer", (
            "the reviewer was cleared, which is the one field in the "
            "record no program can regenerate")
        assert rec["adjudication"]["review_complete"] is True, rec
        assert "verdict" in rec and "state" not in rec, sorted(rec)
    print("  ok   a legacy completion is refused and keeps its reviewer")


def test_a_legacy_stop_with_no_verdict_is_continued() -> None:
    """The negative control: under the legacy rule a stop is continued.

    This distinguishes the refusal above from one that refuses every
    record carrying no `state` field, which would close the resume
    route for every record written before the field.
    """
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "legacy_stop_pkg"
        pkg.mkdir()
        shutil.copy(model, pkg / "model.cif")
        out = d / "cases"
        path = _legacy(out, pkg, "oldstop",
                       not_processed_because="two coordinate files")
        r = _run(pkg, out, "--name", "oldstop")
        assert r.returncode == 0, (
            f"a legacy record with no verdict was refused, so the rule "
            f"keyed on the verdict is refusing on the missing state "
            f"field instead. stdout: {r.stdout[-600:]}")
        rec = json.loads(path.read_text())
        assert rec["state"] == "processed", rec["state"]
        assert rec["adjudication"]["adjudicated_by"] == "", (
            "the result was written into a record whose reviewer stands, "
            "so a judgement now describes findings nobody judged")
    print("  ok   a legacy record with no verdict is continued")


# ------------------------------------------------- the role is parsed


def _sf_variants(d: pathlib.Path) -> dict:
    """The reflection fixture, three ways, all holding the same rows."""
    import gemmi
    mtz = SYN / "synthetic.mtz"
    if not mtz.is_file():
        not_run(f"{mtz} is absent. Run tests/make_synthetic.py.",
                FixturesAbsent)
    plain = gemmi.MtzToCif().write_cif_to_string(
        gemmi.read_mtz_file(str(mtz)))
    out = {}
    d.mkdir(parents=True, exist_ok=True)
    (d / "plain-sf.cif").write_text(plain)
    out["plain"] = d / "plain-sf.cif"
    # A valid CIF comment naming the coordinate category. It is
    # legitimate in a reflection file, and a substring search cannot
    # tell it from a declaration.
    (d / "comment-sf.cif").write_text(
        "# the deposited coordinate file supplies _atom_site. records;\n"
        "# this file carries the measured amplitudes only.\n" + plain)
    out["comment"] = d / "comment-sf.cif"
    # A legal notice longer than 400 kB, so a probe that reads a
    # fixed-size head of the file never reaches the first category.
    (d / "longheader-sf.cif").write_text(
        "".join(f"# {i:05d} distributed under the depositing laboratory's "
                f"terms and carrying no _atom_site. records.\n"
                for i in range(1, 4200)) + plain)
    out["longheader"] = d / "longheader-sf.cif"
    return out


def test_a_comment_cannot_hide_a_reflection_file() -> None:
    """Every variant reaches the checker with the same reflections."""
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        variants = _sf_variants(d / "sf")
        sys.path.insert(0, str(ROOT / "bench"))
        from provenance import digest as file_digest
        want = _reflection_digest(variants["plain"])
        assert len(want) == 64, want
        seen = {}
        for tag, src in variants.items():
            pkg = d / f"pkg_{tag}"
            pkg.mkdir()
            shutil.copy(model, pkg / "model.cif")
            shutil.copy(src, pkg / "data-sf.cif")
            out = d / f"cases_{tag}"
            r = _run(pkg, out, "--name", tag)
            rec = json.loads((out / f"{tag}.json").read_text())
            used = rec["inputs_used"]
            assert r.returncode == 0, r.stdout[-600:]
            assert used["structure_factors"] == "data-sf.cif", (
                f"the {tag} variant ran with structure_factors "
                f"{used['structure_factors']!r}, so a valid reflection "
                f"file was read as absent and the case was still marked "
                f"{rec['state']} at exit {r.returncode}")
            assert used["structure_factors_state"] == "used", used
            assert rec["files_not_used"] == [], rec["files_not_used"]
            # The digest on the record is that of the file that reached
            # the checker, which a name alone cannot show. A case's
            # results are read against these digests.
            assert used["structure_factors_digest"] == file_digest(
                pkg / "data-sf.cif"), used
            assert used["model_digest"] == file_digest(pkg / "model.cif")
            sel = [s for s in rec["stages"]
                   if s.get("state") == "selection"][-1]
            assert sel["chosen_digest"]["sf"] == (
                used["structure_factors_digest"]), sel["chosen_digest"]
            seen[tag] = _reflection_digest(pkg / "data-sf.cif")
            assert seen[tag] == want, (
                f"the {tag} fixture does not hold the plain fixture's "
                f"reflections, so this arm compares two different "
                f"experiments")
        assert len(set(seen.values())) == 1, seen
        print(f"  ok   3 header variants all reach the checker with one "
              f"reflection digest {want[:12]}")


def test_a_file_declaring_neither_category_is_not_given_a_role() -> None:
    """The negative control: a file declaring neither category gets no role.

    Reading categories does not extend to accepting any file named like
    data. A `.cif` declaring neither category stays unresolved, and the
    record gives the reflection data as `undetermined`, not `absent`.
    """
    model = _need_model()
    rc = _runner()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "neither_pkg"
        pkg.mkdir()
        shutil.copy(model, pkg / "model.cif")
        (pkg / "extra-sf.cif").write_text(
            "data_x\n_entry.id X\n_cell.length_a 10.0\n")
        role, why = rc._cif_role(pkg / "extra-sf.cif")
        assert role == "unknown", (role, why)
        out = d / "cases"
        r = _run(pkg, out, "--name", "neither")
        assert r.returncode == 0, r.stdout[-600:]
        rec = json.loads((out / "neither.json").read_text())
        used = rec["inputs_used"]
        assert used["structure_factors"] is None, used
        assert used["structure_factors_state"] == "undetermined", (
            f"a supplied file this could not classify was recorded as "
            f"{used['structure_factors_state']!r}, which is the same "
            f"thing the record says for a package that carries no "
            f"reflection data at all")
        assert [u["file"] for u in rec["inputs_supplied_but_unresolved"]] \
            == ["extra-sf.cif"], rec["inputs_supplied_but_unresolved"]
        assert "extra-sf.cif" in rec["files_not_used"], rec

        # A package with no such file is recorded as `absent`, so the
        # state above is a reading of this package and not a constant.
        pkg2 = d / "absent_pkg"
        pkg2.mkdir()
        shutil.copy(model, pkg2 / "model.cif")
        _run(pkg2, out, "--name", "absent")
        rec2 = json.loads((out / "absent.json").read_text())
        assert rec2["inputs_used"]["structure_factors_state"] == "absent", (
            rec2["inputs_used"])
        assert rec2["inputs_supplied_but_unresolved"] == []
    print("  ok   unresolved and absent are different states in the record")


def test_a_named_file_is_honoured_on_its_contents() -> None:
    """`--sf` on the data file works; `--sf` on a model does not."""
    model = _need_model()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        variants = _sf_variants(d / "sf")
        pkg = d / "named_pkg"
        pkg.mkdir()
        shutil.copy(model, pkg / "model.cif")
        shutil.copy(variants["comment"], pkg / "anything.cif")
        out = d / "cases"
        r = _run(pkg, out, "--name", "named", "--sf", "anything.cif")
        assert r.returncode == 0, (
            f"--sf naming a valid reflection file was refused. "
            f"stdout: {r.stdout[-600:]}")
        rec = json.loads((out / "named.json").read_text())
        assert rec["inputs_used"]["structure_factors"] == "anything.cif", (
            rec["inputs_used"])

        # The negative control: a coordinates-only file named as the
        # reflection data is refused on its contents, so honouring a
        # named file does not extend to accepting any name.
        out2 = d / "cases2"
        r2 = _run(pkg, out2, "--name", "wrong", "--sf", "model.cif")
        assert r2.returncode == 2, (
            f"--sf model.cif was accepted at exit {r2.returncode}, so a "
            f"coordinate file would have been passed to the checker as "
            f"the measured data. stdout: {r2.stdout[-600:]}")
        rec2 = json.loads((out2 / "wrong.json").read_text())
        assert rec2["state"] == "named_file_is_not_that_role", rec2["state"]
        assert "_atom_site." in rec2["not_processed_because"], rec2

        # A named file that does not exist.
        out3 = d / "cases3"
        r3 = _run(pkg, out3, "--name", "gone", "--sf", "nothere.cif")
        assert r3.returncode == 2, r3.stdout[-400:]
        rec3 = json.loads((out3 / "gone.json").read_text())
        assert rec3["state"] == "named_file_missing", rec3["state"]
    print("  ok   a named file is honoured on its contents, refused on "
          "them too")


def test_a_pdb_coordinate_file_is_a_model() -> None:
    """A PDB-format model is not an mmCIF, and is not unused either.

    A PDB file declares no mmCIF category, so the mmCIF category test
    returns unknown for it. A `.pdb` is given its role by its ATOM and
    HETATM records instead.
    """
    import gemmi
    model = _need_model()
    rc = _runner()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        pkg = d / "pdb_pkg"
        pkg.mkdir()
        st = gemmi.read_structure(str(model))
        st.setup_entities()
        (pkg / "model.pdb").write_text(st.make_pdb_string())
        role, why = rc._pdb_role(pkg / "model.pdb")
        assert role == "model", (role, why)
        out = d / "cases"
        r = _run(pkg, out, "--name", "pdbcase")
        rec = json.loads((out / "pdbcase.json").read_text())
        assert r.returncode == 0, (
            f"a package holding one PDB-format model exited "
            f"{r.returncode} as {rec.get('state')}. "
            f"stdout: {r.stdout[-600:]}")
        assert rec["inputs_used"]["model"] == "model.pdb", rec["inputs_used"]

        # The negative control: a .pdb carrying no coordinates is not a
        # model, so the test is on the records and not on the suffix.
        (pkg / "notes.pdb").write_text("REMARK  nothing here\n")
        assert rc._pdb_role(pkg / "notes.pdb")[0] == "unknown"
    print("  ok   a PDB-format file is a model by its ATOM records")


def test_the_role_test_on_nothing() -> None:
    """ON NOTHING the role test gives no role, with the reason.

    An empty file, a file holding only whitespace and an empty list of
    paths: none of them is a defect in a package and none of them reads
    as a role. This arm demonstrates the behaviour `_cif_role` declares
    for empty input.
    """
    rc = _runner()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        empty_cif = d / "empty.cif"
        empty_cif.write_text("")
        role, why = rc._cif_role(empty_cif)
        assert role in ("unknown", "unreadable"), (role, why)
        assert why, "a file with no role must say what it looked like"
        blank_pdb = d / "blank.pdb"
        blank_pdb.write_text("   \n\n")
        assert rc._pdb_role(blank_pdb)[0] == "unknown", rc._pdb_role(blank_pdb)
        # No paths at all: every role is empty.
        empty = rc.classify([])
        assert all(empty[k] == [] for k in
                   ("model", "sf", "report", "notes", "unused")), empty
        assert empty["role_read"] == {}, empty["role_read"]
        # A package holding only such a file stops as `no_model`, and
        # the reason names the file or the absence of a coordinate file.
        pkg = d / "nothing_pkg"
        pkg.mkdir()
        (pkg / "empty.cif").write_text("")
        out = d / "cases"
        r = _run(pkg, out, "--name", "nothing")
        rec = json.loads((out / "nothing.json").read_text())
        assert r.returncode == 2 and rec["state"] == "no_model", (
            r.returncode, rec["state"])
        assert "empty.cif" in rec["not_processed_because"] or \
            "no coordinate file" in rec["not_processed_because"], rec
    print(f"  ok   on nothing the role test returns {role!r}: {why}")


# --------------------------------------------- the write leaves a whole record


class _Interrupted(Exception):
    """Planted: a process dying part way through a write."""


def _truncating_write(stop_after: int):
    """Replace Path.write_text with one that writes half and raises."""
    import pathlib as _p
    real = _p.Path.write_text

    def half(self, data, *a, **kw):
        real(self, data[:stop_after], *a, **kw)
        raise _Interrupted(f"killed after {stop_after} bytes of {self.name}")
    return real, half


def test_an_interrupted_write_leaves_a_complete_record() -> None:
    """An interrupted write leaves the previous record whole.

    Arm 1 interrupts `_write`, which writes a sibling and renames it, so
    the record on disk is the previous complete one.

    Arm 2 interrupts a direct `target.write_text(json.dumps(...))` and
    requires the record to be unparseable afterwards. It shows that the
    planted interruption does destroy a record written in place, which
    makes arm 1 a test of `_write` and not of the probe.
    """
    import pathlib as _p
    rc = _runner()
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        whole = {"case_id": "case-0", "state": "enrolled",
                 "stages": [{"state": "enrolled", "reason": "intake"}],
                 "adjudication": {"adjudicated_by": "M. Reviewer"}}
        big = {**whole, "state": "processed", "findings": [{"x": "y" * 400}]}

        held = d / "atomic.json"
        held.write_text(json.dumps(whole, indent=1))
        real, half = _truncating_write(40)
        _p.Path.write_text = half
        try:
            rc._write(held, big)
        except _Interrupted:
            pass
        finally:
            _p.Path.write_text = real
        after = json.loads(held.read_text())
        assert after["adjudication"]["adjudicated_by"] == "M. Reviewer", after
        assert after["state"] == "enrolled", after
        leftover = sorted(p.name for p in d.glob(".*.partial"))

        direct = d / "direct.json"
        direct.write_text(json.dumps(whole, indent=1))
        real, half = _truncating_write(40)
        _p.Path.write_text = half
        try:
            direct.write_text(json.dumps(big, indent=1))
        except _Interrupted:
            pass
        finally:
            _p.Path.write_text = real
        try:
            json.loads(direct.read_text())
            destroyed = False
        except Exception:                                    # noqa: BLE001
            destroyed = True
        assert destroyed, (
            "the direct write survived the interruption, so this probe "
            "cannot detect the defect and arm 1 establishes nothing")
    print(f"  ok   an interrupted write keeps the whole record; a write "
          f"in place loses it. partial file(s) left: {leftover or 'none'}")

def test_a_cif_data_name_is_case_insensitive() -> None:
    """A standards-compliant `_REFLN.` file is reflections.

    The IUCr CIF syntax declares a data name case-insensitive, so
    `_REFLN.INDEX_H` is the same name as `_refln.index_h`. The role
    classifier folds the case of the parsed category names before it
    compares them, so an upper-case or mixed-case reflection or
    coordinate file is given the same role as a lower-case one.

    Only names are folded. A data value is case-sensitive, and an atom
    name, an element symbol, a chain id and a space-group symbol all
    depend on their case, so the arm also checks that a value is
    returned unchanged.

    ON NOTHING: a file declaring no category at all is still
    "unknown", which is not a role.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rc", str(ROOT / "bench" / "run_case.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)

    rows = "\n".join(f" {h} {k} {l} 100.0 5.0"
                     for h in range(1, 6) for k in range(1, 6)
                     for l in range(1, 6))
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)

        for name, cat in (("upper.cif", "_REFLN."),
                          ("lower.cif", "_refln."),
                          ("mixed.cif", "_Refln.")):
            (d / name).write_text(
                f"data_sf\nloop_\n{cat}index_h\n{cat}index_k\n"
                f"{cat}index_l\n{cat}intensity_meas\n"
                f"{cat}intensity_sigma\n" + rows + "\n")
            role, why = rc._cif_role(d / name)
            assert role == "sf", (
                f"{name} declares {cat} and was read as {role!r}: "
                f"{why}. A CIF data name is case-insensitive.")

        for name, cat in (("mU.cif", "_ATOM_SITE."),
                          ("mL.cif", "_atom_site."),
                          ("mM.cif", "_Atom_Site.")):
            (d / name).write_text(
                f"data_m\nloop_\n{cat}id\n{cat}type_symbol\n1 C\n")
            role, why = rc._cif_role(d / name)
            assert role == "model", (
                f"{name} declares {cat} and was read as {role!r}: {why}")

        # A data value keeps its case. Folding values would rewrite an
        # atom name, an element symbol and a space-group symbol.
        (d / "val.cif").write_text(
            "data_m\nloop_\n_atom_site.id\n_atom_site.label_atom_id\n"
            "_atom_site.type_symbol\n1 CA C\n2 cA c\n")
        doc = rc.gemmi.cif.read(str(d / "val.cif"))
        got = list(doc[0].find_values("_atom_site.label_atom_id"))
        assert got == ["CA", "cA"], (
            f"a data value changed case: {got}. Only NAMES are folded.")

        (d / "empty.cif").write_text("data_x\n_unrelated.thing 1\n")
        role, why = rc._cif_role(d / "empty.cif")
        assert role == "unknown", (role, why)

    print("  ok   3 reflection and 3 coordinate spellings resolve, a "
          "data value keeps its case, and no category is still unknown")


if __name__ == "__main__":
    arms = [v for k, v in sorted(globals().items())
            if k.startswith("test_") and callable(v)]
    skipped = []
    for fn in arms:
        try:
            fn()
        except skip_types(FixturesAbsent) as e:
            skipped.append(f"{fn.__name__}: {e}")
    if skipped:
        print(f"\n  NOT RUN, {len(skipped)} of {len(arms)} arm(s) could not "
              f"reach their input. Nothing was compared, so nothing was "
              f"established by them:")
        for s in skipped:
            print(f"    {s}")
        raise SystemExit(2)
    print(f"every package enrolled appears in the set, processed or not, "
          f"and no run replaces what an earlier one wrote "
          f"({len(arms)} arms)")
