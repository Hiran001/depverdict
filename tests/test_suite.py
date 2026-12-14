#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Regression suite. Runs entirely on generated synthetic data.

No unpublished experimental data is required, referenced or shipped. The fixture
is built by tests/make_synthetic.py from an invented sequence and an invented
cell.

Each broken case plants a defect of a kind that blocks a deposition and names
the check that must fire on it, so each of those checks is shown to fire as
well as to pass on the clean fixture.

  python tests/test_suite.py
"""
import ast, pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depverdict.run import run                                     # noqa: E402

FIX = ROOT / "tests" / "synthetic"
BROKEN = ROOT / "tests" / "broken"

CASES = {}


def case(name, must_fire):
    def deco(fn):
        CASES[name] = (fn, must_fire)
        return fn
    return deco


@case("split_refine", "format.duplicate_category")
def split_refine(t):
    """OneDep rejects a split category: 'Duplicate category name refine'."""
    m = list(re.finditer(r"^_refine\.\S+.*$", t, re.M))
    if len(m) < 2:
        return t
    line = m[-1].group(0)
    t = t.replace(line + "\n", "", 1)
    return t.replace("\nloop_\n_entity.id", "\n" + line + "\nloop_\n_entity.id", 1)


@case("many_entities", "entity.chains_grouped")
def many_entities(t):
    """Identical chains declared as separate entities.

    The split adds both an _entity row and an _entity_poly row. Splitting
    _entity alone leaves the protein-entity count at one, so the defect would
    not be present in the fixture.
    """
    t = t.replace("1 polymer man 'Synthetic test protein' 2",
                  "1 polymer man 'Synthetic test protein' 1\n"
                  "2 polymer man 'Synthetic test protein' 1", 1)
    m = re.search(r"^1 polypeptide\(L\) no no A,B (\S+) (\S+)$", t, re.M)
    if m:
        t = t.replace(m.group(0),
                      f"1 polypeptide(L) no no A {m.group(1)} {m.group(2)}\n"
                      f"2 polypeptide(L) no no B {m.group(1)} {m.group(2)}", 1)
    return t


@case("seqres_from_coords", "entity.seqres_vs_modelled")
def seqres_from_coords(t):
    """SEQRES generated from the coordinates, hiding a disordered loop.

    The case plants a hidden interior gap. Residues too disordered to model
    are removed from the coordinates and from the declared sequence, so the
    length of SEQRES equals the number of residues present while the chain
    numbering still spans the positions they occupied. That contradiction is
    in the file, and it is what the check detects.

    Not detected: a SEQRES that omits only terminal residues. From
    coordinates alone that is indistinguishable from a construct ordered end
    to end, and a rule that flags it also flags 51 of 220 released entries.
    `tests/test_seqres.py` asserts that limit as a control.
    """
    lines = t.splitlines(True)
    # Remove residues 20 and 21 from both chains: a disordered loop.
    gap = {"20", "21"}
    kept = []
    for ln in lines:
        if ln.startswith(("ATOM ", "HETATM ")):
            f = ln.split()
            if len(f) > 16 and f[16] in gap and f[17] in ("A", "B"):
                continue
        kept.append(ln)
    t = "".join(kept)

    # Then write SEQRES from what is left: the coordinate-derived sequence.
    m = re.search(r"(1 polypeptide\(L\) no no A,B )(\S+) (\S+)", t)
    if not m:
        return t
    full = m.group(2)
    observed = full[4:42]                     # the modelled span, tag dropped
    observed = observed[:19] + observed[21:]  # minus the two removed residues
    return t.replace(m.group(0), f"{m.group(1)}{observed} {observed}", 1)


@case("no_source_organism", "metadata.required_fields")
def no_source_organism(t):
    """A missing annotation is a CIF null, not a deleted line: removing a header
    from a loop_ desynchronises it from its rows and nothing parses at all."""
    return t.replace("1 1 'Synthetica testensis'", "1 1 ?", 1)


@case("no_crystallisation", "metadata.required_fields")
def no_crystallisation(t):
    return re.sub(r"1 \"'VAPOR DIFFUSION'\" 7\.0 293 '[^']*'",
                  "1 \"'VAPOR DIFFUSION'\" 7.0 293 ?", t, count=1)


@case("orphan_rfree", "numbers.r_factors")
def orphan_rfree(t):
    """A header R-free better than any refinement could give: the classic
    signature of a header never recomputed after hand edits."""
    return t.replace("_refine.ls_R_factor_R_free 0.2340",
                     "_refine.ls_R_factor_R_free 0.0900", 1)


@case("rfree_below_rwork", "numbers.r_factors")
def rfree_below_rwork(t):
    return t.replace("_refine.ls_R_factor_R_free 0.2340",
                     "_refine.ls_R_factor_R_free 0.1500", 1)


@case("no_entry_id", "format.entry_id")
def no_entry_id(t):
    return re.sub(r"^_entry\.id.*$", "", t, flags=re.M)


@case("wavelength_conflict", "consistency.numbers_across_files")
def wavelength_conflict(t):
    """The model and the notes state different wavelengths. In practice this
    comes from a value typed into notes rather than read from image headers."""
    return t.replace("1 0.97900", "1 0.98700", 1)


def ensure_fixture():
    if not (FIX / "synthetic.cif").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic.py")],
                       check=True, capture_output=True)


# Modules that can open a connection. Matching is on the module, so every
# spelling of an import of it is covered. `urllib` is banned whole rather
# than by submodule: the package does not use `urllib.parse`, and permitting
# one submodule would mean matching names rather than modules.
BANNED_MODULES = frozenset({
    "smtplib", "smtpd", "requests", "urllib", "urllib3", "httpx", "http",
    "socket", "socketserver", "ftplib", "telnetlib", "aiohttp", "xmlrpc",
    "webbrowser", "paramiko", "poplib", "imaplib", "nntplib", "ssl",
})


def network_imports_in(root: pathlib.Path) -> list[str]:
    """Every import of a connection-capable module beneath `root`.

    The source is parsed rather than searched. A substring search matches
    only the import spellings it was written for: the text
    `from urllib import request` contains neither `import urllib.request`
    nor `from urllib.request`. Parsing reaches every spelling, including an
    aliased import and one written inside a function body.

    A file that cannot be parsed is reported rather than skipped, because its
    imports are unknown.
    """
    bad = []
    for f in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(f.read_text(), filename=str(f))
        except SyntaxError as e:
            bad.append(f"{f.name}: unparseable, so its imports are unknown: {e}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in BANNED_MODULES:
                        bad.append(f"{f.name}: import {a.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level or not node.module:   # `from . import x`
                    continue
                if node.module.split(".")[0] in BANNED_MODULES:
                    bad.append(f"{f.name}: from {node.module} import ...")
    return bad


# Every spelling the detector must catch. This is the positive control: it
# shows that the detector fires, so a clean result over the package can be
# told from a detector that matches nothing.
CANARY_FORMS = (
    "import socket",
    "import urllib.request",
    "from urllib import request",
    "from urllib.request import urlopen",
    "import requests as r",
    "from http import client",
    "import http.client",
    "def f():\n    import socket\n    return socket",
    "class C:\n    def m(self):\n        from ftplib import FTP\n        return FTP",
)


def test_network_detector_catches_every_import_spelling() -> None:
    """The detector fires on each spelling, one planted file at a time."""
    missed = []
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        for i, form in enumerate(CANARY_FORMS):
            sub = d / f"case_{i}"
            sub.mkdir()
            (sub / "planted.py").write_text(form + "\n")
            if not network_imports_in(sub):
                missed.append(form.replace("\n", " / "))
    assert not missed, ("the detector did not catch: " + "; ".join(missed)
                        + ". Until it catches every spelling, a clean result "
                        "over the package means nothing.")


def test_no_network_code() -> None:
    """The package must contain no way to send anything anywhere.

    This is the property that lets a depositor trust the tool without reading
    it. An unpublished structure, its target and its stage of completion are
    exactly what cannot be disclosed, so the tool has no address to configure
    and no credential to store.

    The result is asserted rather than returned, because pytest reads
    exceptions only. The canary above establishes that the detector can fire.
    """
    bad = network_imports_in(ROOT / "depverdict")
    assert not bad, "connection-capable imports in the package: " + "; ".join(bad)


# ---------------------------------------------------------------- egress
# What runs a program. Starting a program is the only way anything in this
# package can reach a network: the import arms above cover imports, and the
# one transfer the package performs is a subprocess, which no import arm
# sees. The surface is therefore declared here, module by module, and an
# undeclared module that starts a program fails.
SUBPROCESS_RUNNERS = frozenset({
    ("subprocess", "run"), ("subprocess", "Popen"),
    ("subprocess", "call"), ("subprocess", "check_call"),
    ("subprocess", "check_output"), ("os", "system"), ("os", "popen"),
    ("os", "execv"), ("os", "execvp"), ("os", "execl"),
    ("os", "spawnv"), ("os", "spawnl"), ("pty", "spawn"),
    ("asyncio", "create_subprocess_exec"),
    ("asyncio", "create_subprocess_shell"),
    # Further spellings that start a program.
    ("subprocess", "getoutput"), ("subprocess", "getstatusoutput"),
    ("os", "execve"), ("os", "execvpe"), ("os", "spawnve"),
    ("os", "posix_spawn"), ("os", "posix_spawnp"),
    # The package's own runner, which `ccp4.py` and `phenix.py` start
    # every program through, imported as `from . import process_tree`.
    ("process_tree", "run"),
})

#: The modules permitted to start a program, each with the reason. A
#: module absent from this table that starts one fails the arm below, and
#: a module listed here that does not start one is reported too, so the
#: declaration stays equal to the code.
DECLARED_EGRESS = {
    "depverdict/phenix.py":
        "the generic runner for a locally installed Phenix program",
    "depverdict/ccp4.py":
        "the generic runner for a locally installed CCP4 program",
    "depverdict/process_tree.py":
        "starts the program for ccp4.py and phenix.py and ends its whole "
        "process tree at its time limit; where /proc is absent it runs "
        "`ps` to list the processes",
    "depverdict/setup_cmd.py":
        "version probes, to report what this machine has",
    "depverdict/advise/reference.py":
        "a local restraint or reference program",
    "depverdict/diagnose/declared_standards.py":
        "a local validation program, to read what it declares",
    "depverdict/conformance.py":
        "cif-validate, the local mmCIF dictionary validator, which is "
        "the authority this package defers to on conformance rather "
        "than asserting a standard of its own",
    "depverdict/diagnose/valreport_pdf.py":
        "a local text extractor, to read a report's own PDF",
    "depverdict/server.py":
        "re-invokes this package's own command line as "
        "`sys.executable -m depverdict.cli`, so the program started is "
        "this interpreter and nothing leaves the machine. Both call "
        "sites use `import subprocess as _sp`",
}

PLANTED_RUNNER_FORMS = (
    "import subprocess\nsubprocess.run(['x'])",
    "import subprocess\nsubprocess.Popen(['x'])",
    "import subprocess\nsubprocess.check_output(['x'])",
    "import os\nos.system('x')",
    "import os\nos.popen('x')",
    "import subprocess\ndef f():\n    subprocess.run(['x'])",
    # An aliased import. The detector resolves the local name bound to
    # the module, so `import subprocess as _sp` followed by
    # `_sp.run(...)` is found. `depverdict/server.py` uses that spelling
    # at two call sites.
    "import subprocess as _sp\n_sp.run(['x'])",
    "import subprocess as sub\ndef f():\n    sub.Popen(['x'])",
    "import os as _os\n_os.system('x')",
    # A from-import binds the function itself, so the call carries no
    # module name.
    "from subprocess import run\nrun(['x'])",
    "from subprocess import Popen as P\nP(['x'])",
    "from os import system\nsystem('x')",
    # Two of the further spellings in SUBPROCESS_RUNNERS.
    "import subprocess\nsubprocess.getoutput('x')",
    "import os\nos.execve('x', [], {})",
    # The package's runner, bound by a relative from-import of the module.
    "from . import process_tree\nprocess_tree.run(['x'])",
    "from depverdict import process_tree as pt\npt.run(['x'])",
)


def modules_that_start_a_program(root: pathlib.Path) -> dict:
    """`{module path: [(line, runner)]}` for everything beneath `root`.

    The source is parsed rather than searched, for the reason the import
    detector is: a substring search matches only the spellings it was
    written for. A file that cannot be parsed is reported rather than
    skipped, because its calls are unknown.
    """
    found = {}
    runner_mods = {m for m, _ in SUBPROCESS_RUNNERS}
    runner_attrs = {}
    for m, a in SUBPROCESS_RUNNERS:
        runner_attrs.setdefault(m, set()).add(a)

    for f in sorted(root.rglob("*.py")):
        # POSIX separators, because DECLARED_EGRESS is keyed on them.
        # `str(PurePath)` yields `depverdict\\server.py` on Windows, which
        # matches no entry of the declaration.
        rel = f.relative_to(root.parent).as_posix()
        try:
            tree = ast.parse(f.read_text(), filename=str(f))
        except SyntaxError as e:
            found.setdefault(rel, []).append((0, f"unparseable: {e}"))
            continue

        # The local names bound to a runner, rather than the literal
        # module name, so that a call through an alias such as
        # `import subprocess as _sp` is attributed to its module. A
        # from-import binds the function, so the call carries no module
        # name and has its own map.
        alias_of = {}          # local name -> runner module
        direct = {}            # local name -> "module.attr"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name in runner_mods:
                        alias_of[al.asname or al.name] = al.name
            elif isinstance(node, ast.ImportFrom):
                if node.module in runner_mods:
                    for al in node.names:
                        if al.name in runner_attrs.get(node.module, ()):
                            direct[al.asname or al.name] = (
                                f"{node.module}.{al.name}")
                # `from . import process_tree` binds the runner module
                # itself, so its calls carry the module's local name.
                for al in node.names:
                    if al.name in runner_mods:
                        alias_of[al.asname or al.name] = al.name

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value,
                                                            ast.Name):
                mod = alias_of.get(fn.value.id)
                if mod and fn.attr in runner_attrs.get(mod, ()):
                    spelled = (f"{mod}.{fn.attr}"
                               if fn.value.id == mod
                               else f"{mod}.{fn.attr} as "
                                    f"{fn.value.id}.{fn.attr}")
                    found.setdefault(rel, []).append(
                        (node.lineno, spelled))
            elif isinstance(fn, ast.Name) and fn.id in direct:
                found.setdefault(rel, []).append(
                    (node.lineno, f"{direct[fn.id]} as {fn.id}"))
    return found


def test_the_program_runner_detector_fires_on_every_spelling() -> None:
    """The positive control: each planted spelling is detected, so a
    clean result over the package can be told from a detector that
    matches nothing."""
    missed = []
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        for i, form in enumerate(PLANTED_RUNNER_FORMS):
            sub = d / f"pkg_{i}"
            sub.mkdir()
            (sub / "planted.py").write_text(form + "\n")
            if not modules_that_start_a_program(sub):
                missed.append(form.replace("\n", " / "))
    assert not missed, ("the runner detector did not catch: "
                        + "; ".join(missed))


def test_every_refmac_call_site_forwards_the_observation_choice() -> None:
    """A refinement cannot choose between amplitudes and intensities.

    `refmac.run` refuses a file that states both F/SIGF and
    IMEAN/SIGIMEAN, because refining against one is a different
    measurement from refining against the other and the file does not
    say which is meant. Every call site therefore forwards the caller's
    choice, so that each command that refines, `tls.diagnose` among
    them, can run on such a file.

    The call sites are the calls spelled `refmac.run` in the parsed
    source. They are read from the source because a run-time check covers
    only the paths a suite exercises and these are reached by different
    commands.

    A call that forwards `**kwargs` passes the choice through. It is
    allowed, and counted separately in the printed line.
    """
    import ast
    root = pathlib.Path(__file__).resolve().parent.parent / "depverdict"
    missing, forwarders = [], []
    for f in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if ast.unparse(node.func) != "refmac.run":
                continue
            kw = {k.arg for k in node.keywords if k.arg}
            where = f"{f.relative_to(root.parent)}:{node.lineno}"
            if "observation" in kw:
                continue
            if any(k.arg is None for k in node.keywords):
                forwarders.append(where)      # **kw passes it through
            else:
                missing.append(where)
    assert not missing, (
        f"these refmac.run call sites do not forward `observation`, so "
        f"they cannot run on a file stating both amplitudes and "
        f"intensities: {missing}. A `**kwargs` forwarder is allowed; "
        f"these name their arguments explicitly.")
    print(f"  ok   every explicit refmac.run call forwards the "
          f"observation choice; {len(forwarders)} forwarder(s) pass it "
          f"through **kwargs")


def test_the_only_declared_network_program_is_the_report_fetcher() -> None:
    """The egress surface is declared, and one program contacts a server.

    Two properties are asserted. The first is that the set of modules able
    to start a program is the declared set, so a module that gains an
    uploader fails here. The second is that the name of the program which
    contacts the wwPDB validation service occurs in one module only. A
    substring search answers that correctly, because any occurrence at all
    is the finding.

    Scope: the surface is bounded by module and the one uploader is pinned
    by name. Not assessed: whether a program started through the generic
    runners stays local, and a program name assembled at run time. The
    consent gate on the uploader is what restrains the transfer itself.
    """
    from depverdict import fetch_report as fr
    pkg = ROOT / "depverdict"
    found = modules_that_start_a_program(pkg)
    assert found, ("no module in the package starts a program, which "
                   "contradicts the runner this package ships. The "
                   "detector has stopped measuring.")
    undeclared = sorted(set(found) - set(DECLARED_EGRESS))
    assert not undeclared, (
        "these modules start a program and are not declared in "
        f"DECLARED_EGRESS: {undeclared}. Declare each with its reason, "
        f"or remove the call. A new uploader would arrive exactly here.")
    gone = sorted(set(DECLARED_EGRESS) - set(found))
    assert not gone, (
        f"declared as starting a program and no longer does: {gone}. "
        f"A declaration wider than the code hides the next addition.")

    # POSIX separators, for the same reason as above: this is compared
    # against a literal written with a forward slash.
    carries = sorted(
        f.relative_to(ROOT).as_posix()
        for f in pkg.rglob("*.py")
        if fr.PROGRAM in f.read_text())
    assert carries == ["depverdict/fetch_report.py"], (
        f"{fr.PROGRAM} is named in {carries}. One module names the "
        f"uploader, and that module is the one carrying the consent "
        f"refusal; a second occurrence is a second route to the service.")


def test_every_uploaded_basename_is_neutral() -> None:
    """What the request carries is a fixed name, not the caller's.

    The uploader puts the basename of whatever path it is handed into the
    multipart body, so a model named after a construct would carry that
    name to a third-party service. The transport is stubbed here: this
    arm performs no transfer.
    """
    import re as _re
    import types as _types
    from depverdict import fetch_report as fr

    seen = {}

    def stub_run(argv, timeout=None, cwd=None):
        if cwd is None:                 # the version probe comes here too
            return _types.SimpleNamespace(returncode=0, stdout="stub",
                                          stderr=""), "stub"
        seen["argv"] = list(argv)
        (pathlib.Path(cwd) / "report.xml").write_text("<a/>")
        return _types.SimpleNamespace(returncode=0, stdout="",
                                      stderr=""), "stub"

    saved = (fr.phenix.run, fr.available, fr.upload_basename)
    try:
        fr.phenix.run = stub_run
        fr.available = lambda: {"usable": True, "how": "stub",
                                "program": "stub"}
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            m = d / "a_named_construct.cif"
            m.write_text("data_test\n_entry.id TEST\n")
            sf = d / "a_named_construct_sf.cif"
            sf.write_text("data_sf\n_x 1\n")

            def basenames():
                argv = seen["argv"]
                return [pathlib.Path(x).name for x in argv[1:]
                        if not _re.match(r"\w+=", x)]

            got = fr.fetch(str(m), str(d / "out"),
                           structure_factors=str(sf),
                           **{fr.CONSENT_ARG: True})
            names = basenames()
            assert names, "nothing was handed to the program"
            offending = [n for n in names
                         if not fr.NEUTRAL_BASENAME.match(n)]
            assert not offending, (
                f"these basenames would travel: {offending}. Each input "
                f"is staged under a fixed name so that no caller-chosen "
                f"name leaves the machine.")
            assert got["uploaded_as"] == {"model": "model.cif",
                                          "structure_factors": "sf.cif"}, \
                got["uploaded_as"]
            assert "no caller-chosen file name" in got["sent"]["note"], (
                "the preview a depositor consents to must say what "
                "accompanies the contents")

            # The negative arm. With the staging reduced to the input's
            # own name, the pattern must reject it, which shows that the
            # assertion above is not satisfied by a pattern that matches
            # anything.
            fr.upload_basename = lambda role, path: pathlib.Path(path).name
            fr.fetch(str(m), str(d / "out2"),
                     **{fr.CONSENT_ARG: True})
            leaked = [n for n in basenames()
                      if not fr.NEUTRAL_BASENAME.match(n)]
            assert leaked == ["a_named_construct.cif"], (
                f"the neutral pattern did not reject the input's own "
                f"name: {leaked}. A check that cannot be made to fail "
                f"is not a check.")
    finally:
        fr.phenix.run, fr.available, fr.upload_basename = saved


def test_the_needs_list_asks_only_for_what_is_absent() -> None:
    """Every item listed is absent, and nothing counted goes unprinted.

    Run over the fixture, so the arm exercises the caller rather than the
    classifier: the severities come from a real check run.
    """
    from depverdict import needs as N
    ensure_fixture()
    r = run(str(FIX / "synthetic.cif"), str(FIX / "synthetic.mtz"),
            [str(FIX / "synthetic_notes.md")])
    seen_sev = {}
    for f in r["findings"]:
        seen_sev.setdefault(f["check"], set()).add(f["severity"])

    d = N.needs(r["findings"])
    rows = [x for k in N.BUCKETS for x in (d.get(k) or [])]
    wrong = []
    for x in rows:
        name = x["raised_by"]
        row = N.ABSENCE_CLOSED_BY.get(name)
        when = row[3] if (row and row[3]) else N._WORTH_LISTING
        if not (seen_sev.get(name, set()) & set(when)):
            wrong.append(f"{name} listed at severity "
                         f"{sorted(seen_sev.get(name, ()))} while this "
                         f"view lists it only at {sorted(when)}")
    assert not wrong, (
        "the list asks for something the same run measured as present: "
        + "; ".join(wrong))

    text = N.text(d)
    assert len(rows) == d["n"], (len(rows), d["n"])
    assert "NOT A PASS" not in text, text
    unprinted = [x["item"] for x in rows if x["item"] not in text]
    assert not unprinted, (
        f"counted and not printed: {unprinted}. A bucket the renderer "
        f"has no heading for is a bucket a depositor never sees.")

    # Both ways on one check: its INFO finding asks for nothing and its
    # BLOCKER asks for the file, so the list follows the severity measured.
    present = N.needs([{"check": "data.free_set", "severity": "INFO",
                        "summary": "free set 'FreeR_flag' present"}])
    assert present["n"] == 0, present
    absent = N.needs([{"check": "data.free_set", "severity": "BLOCKER",
                       "summary": "no free-set flag"}])
    assert absent["n"] == 1, absent

    # ON NOTHING: no findings give an empty list. The text says that this
    # is not a verdict and states the count examined.
    empty = N.needs([])
    assert empty["n"] == 0
    assert "not a verdict" in N.text(empty).lower()


def test_the_density_outcome_separates_two_evidential_standards() -> None:
    """A restraint correction does not carry the absolute sentence.

    `SUPPORTED` states that every moved atom sits in ordered density.
    The restraint arm tests only that the support did not get worse, so
    it carries its own token and its own wording. With one token for
    both, a correction measured at 0.05 sigma would report that its atoms
    are in ordered density.
    """
    import gemmi
    from depverdict.geometry import evidence as E

    assert E.SUPPORTED != E.SUPPORTED_NO_WORSE
    assert E.SUPPORTED in E.AUTOMATIC
    assert E.SUPPORTED_NO_WORSE in E.AUTOMATIC, (
        "both outcomes permit an automatic move, so that splitting the "
        "token changes no writer's behaviour")

    class _Keyed(_MockMaps):
        def assert_matches_model(self, st, model_path=None):
            return {"cell": "same", "spacegroup": "same"}

    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    ch = gemmi.Chain("A")
    res = _residue("LEU", ["CB", "CG"])
    ch.add_residue(res)
    st[0].add_chain(ch)
    atoms = list(st[0]["A"][0])
    atoms[0].pos = gemmi.Position(1.05, 0.0, 0.0)
    atoms[1].pos = gemmi.Position(2.07, 0.0, 0.0)
    before = [gemmi.Position(1.00, 0.0, 0.0),
              gemmi.Position(2.00, 0.0, 0.0)]
    vals = {(1.00, 0.0, 0.0): 0.10, (2.00, 0.0, 0.0): 0.12,
            (1.05, 0.0, 0.0): 0.05, (2.07, 0.0, 0.0): 0.07}
    model = str(FIX / "synthetic.cif")

    ev = E.DensityEvidence(_Keyed(vals, default=0.0), st, model, "")
    v = ev.support(atoms, before, claim=E.RESTRAINT)
    assert v["outcome"] == E.SUPPORTED_NO_WORSE, v
    assert v["permits_automatic_move"] is True, v
    assert "in ordered density after the move" not in v["why"], (
        f"the restraint arm asserts an absolute condition it never "
        f"measured: {v['why']!r}")
    assert f"{v['after']['weakest_sigma']:.2f}" in v["why"], (
        "the sentence must carry the number it was decided on")

    # The negative arm: the conformational claim in ordered density keeps
    # the absolute token and the absolute sentence, so the two outcomes are
    # distinct and not one outcome under two names.
    ev2 = E.DensityEvidence(_Keyed({}, default=2.5), st, model, "")
    v2 = ev2.support(atoms, claim=E.CONFORMATION)
    assert v2["outcome"] == E.SUPPORTED, v2
    assert "in ordered density after the move" in v2["why"], v2["why"]


class _MockMaps:
    """Maps with controlled values, so the logic is tested deterministically.

    Calibration is an empirical question and is answered by the benchmark on 220
    deposited entries, not by a fixture. A hand-built model cannot produce a
    clean map: at moderate resolution a sparse model gives
    series-termination ripples, and a test built on one measures those
    rather than the code. Controlled inputs test what the code does. Real
    data tests whether the thresholds are right.
    """

    def __init__(self, values: dict, default: float = 3.0):
        self.values, self.default = values, default
        self.resolution = 2.0

    def at(self, pos):
        key = (round(pos.x, 2), round(pos.y, 2), round(pos.z, 2))
        return self.values.get(key, self.default), 0.0


def _residue(name: str, atoms: list[str]):
    import gemmi
    r = gemmi.Residue()
    r.name = name
    r.seqid = gemmi.SeqId(1, " ")
    for i, an in enumerate(atoms):
        a = gemmi.Atom()
        a.name = an
        a.element = gemmi.Element("C" if an[0] == "C" else an[0])
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.b_iso = 30.0
        a.occ = 1.0
        r.add_atom(a)
    return r


def test_density_logic() -> list[str]:
    """Verdict and truncation point, given known density at each atom."""
    from depverdict.diagnose import density as D
    bad = []

    lys = _residue("LYS", ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"])
    # Ordered through CG, then the density runs out.
    vals = {}
    for i, an in enumerate(["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"]):
        vals[(float(i), 0.0, 0.0)] = 3.0 if an in ("N", "CA", "C", "O", "CB", "CG") else 0.1
    m = _MockMaps(vals)
    sup = D.sidechain_support(lys, m)["conformers"][""]
    if sup["unsupported_atoms"] != ["CD", "CE", "NZ"]:
        bad.append(f"side-chain support: expected CD, CE, NZ unsupported, "
                   f"got {sup['unsupported_atoms']}")
    if [a["atom"] for a in sup["atoms"]
            if a["joined_to_CB_through_density"]] != ["CB", "CG"]:
        bad.append("CB and CG are the atoms joined to CB through density")
    a = D.assess(lys, m, model_mean_b=30.0)
    if a["verdict"] != "sidechain_partly_unsupported":
        bad.append(f"expected sidechain_partly_unsupported, got {a['verdict']}")
    if "CD" not in a["recommendation"]:
        bad.append("recommendation does not name the unsupported atoms")

    # Everything ordered -> well_ordered, and nothing to truncate.
    a2 = D.assess(lys, _MockMaps({}, default=3.0), model_mean_b=30.0)
    if a2["verdict"] != "well_ordered":
        bad.append(f"fully ordered residue reported as {a2['verdict']}")

    # Backbone absent dominates everything else.
    a3 = D.assess(lys, _MockMaps({}, default=0.1), model_mean_b=30.0)
    if a3["verdict"] != "backbone_not_in_density":
        bad.append(f"absent backbone reported as {a3['verdict']}")

    # A disordered terminal atom alone is not an absent side chain: that
    # is normal at moderate resolution, and the verdict must not say absent.
    vals2 = {(float(i), 0.0, 0.0): 3.0 for i in range(9)}
    vals2[(8.0, 0.0, 0.0)] = 0.2                      # NZ only
    a4 = D.assess(lys, _MockMaps(vals2), model_mean_b=30.0)
    if a4["verdict"] == "sidechain_absent":
        bad.append("a single disordered terminal atom was called an absent side chain")
    if a4["unsupported_sidechain_atoms"] != ["NZ"]:
        bad.append(f"expected NZ alone unsupported, got "
                   f"{a4['unsupported_sidechain_atoms']}")

    # Every verdict must carry a recommendation.
    for got in (a, a2, a3, a4):
        if not got.get("recommendation"):
            bad.append(f"{got['verdict']} has no recommendation")
    # pytest discards a returned value, so the collected errors are
    # asserted as well as returned.
    assert not bad, "\n".join(bad)
    return bad


def test_diagnosis_runs_end_to_end() -> list[str]:
    """The orchestrator runs and leaves inputs untouched.

    Smoke test only. Calibration is not checked here: see test_density_logic
    for the logic and the 220-entry benchmark for the thresholds.
    """
    from depverdict.diagnose.run import diagnose
    from depverdict.diagnose import ncs
    import gemmi
    bad = []
    maps = FIX / "synthetic_maps.mtz"
    if not maps.exists():
        return ["synthetic_maps.mtz missing; run tests/make_synthetic.py"]
    d = diagnose(str(FIX / "synthetic.cif"), str(maps), only_flagged=False)
    if not d["inputs_intact"]:
        bad.append("diagnose modified an input")
    if d["residues_assessed"] < 10:
        bad.append(f"only {d['residues_assessed']} residues assessed")
    if not d.get("scope"):
        bad.append("result does not state the scope limit")
    for r in d["residues"]:
        if not r.get("recommendation"):
            bad.append(f"{r['chain']}/{r['seqid']} has no recommendation")
            break

    st = gemmi.read_structure(str(FIX / "synthetic.cif"))
    st.setup_entities()
    r = ncs.systematic_outliers(st)
    if "evidence_status" not in r or "evidence_banner" not in r:
        bad.append("NCS result does not carry its evidence status")
    elif r["evidence_status"]["ncs.systematic"]["status"] != "refuted-as-predictor":
        bad.append("NCS evidence status does not record the benchmark result")
    # pytest discards a returned value, so the collected errors are
    # asserted as well as returned.
    assert not bad, "\n".join(bad)
    return bad


def test_capability_reporting() -> list[str]:
    """With no crystallography programs, the tool still runs and says so.

    A step the machine cannot run is reported as unavailable, with what is
    missing, rather than proposed. depverdict itself needs only Python, gemmi
    and numpy. REFMAC and Coot are needed to act on a recommendation.
    """
    import shutil
    from depverdict import setup_cmd as sc
    bad = []
    orig_find, orig_which = sc._find_ccp4, shutil.which
    try:
        sc._find_ccp4 = lambda: None
        shutil.which = lambda p: None
        d = sc.doctor_data()
        if not d["ready"]:
            bad.append("depverdict reported itself unusable without CCP4, but it "
                       "only needs gemmi and numpy")
        if d["can_act_on_recommendations"]:
            bad.append("claimed the user can act with no refinement tools present")
        caps = d["capabilities"]
        if not caps["inspect and check"]["available"]:
            bad.append("inspection wrongly reported as unavailable")
        for name in ("re-refine after a change", "rebuild or truncate a side chain"):
            if caps[name]["available"]:
                bad.append(f"'{name}' reported available with nothing installed")
            if not caps[name]["missing"]:
                bad.append(f"'{name}' did not name what is missing")
    finally:
        sc._find_ccp4, shutil.which = orig_find, orig_which
    # pytest discards a returned value, so the collected errors are
    # asserted as well as returned.
    assert not bad, "\n".join(bad)
    return bad


def test_aggregation() -> list[str]:
    """Aggregation counts structures once and spots a check that never varies."""
    import json, tempfile, pathlib as _p
    from depverdict.aggregate import aggregate
    bad = []
    with tempfile.TemporaryDirectory() as td:
        d = _p.Path(td)

        def report(token, findings, name):
            (d / name).write_text(json.dumps({
                "report_version": 1, "generated": "2026-01-01T00:00:00",
                "redacted": True, "structure_token": token,
                "environment": {"python": "3.12", "platform": "Linux"},
                "counts": {}, "findings": findings}))

        # one structure, sent three times: must count once
        f = [{"check": "a.check", "severity": "BLOCKER"},
             {"check": "ubiquitous.check", "severity": "WARNING"}]
        for i in range(3):
            report("tok1", f, f"r{i}.json")
        # a second structure, with only the ubiquitous check
        report("tok2", [{"check": "ubiquitous.check", "severity": "WARNING"},
                        {"check": "quiet.check", "severity": "INFO"}], "r9.json")
        (d / "junk.json").write_text("{not json")

        a = aggregate(str(d))
        if a["reports"] != 4:
            bad.append(f"expected 4 readable reports, got {a['reports']}")
        if a["distinct_structures"] != 2:
            bad.append(f"structures not deduplicated: {a['distinct_structures']}")
        if not a["problems"]:
            bad.append("unreadable file was not reported")
        if a["fire_rate"].get("ubiquitous.check") != 1.0:
            bad.append(f"fire rate wrong: {a['fire_rate']}")
        if "ubiquitous.check" not in a["suspiciously_common"]:
            bad.append("a check firing on every structure was not flagged")
        if "quiet.check" not in a["never_fired"]:
            bad.append("an INFO-only check was not listed as never firing")
        if a["blockers"].get("a.check") != 1:
            bad.append(f"blocker count wrong: {a['blockers']}")
        if not any(r["reports"] == 3 for r in a["repeat_submissions"]):
            bad.append("repeat submissions not detected")
    # pytest discards a returned value, so the collected errors are
    # asserted as well as returned.
    assert not bad, "\n".join(bad)
    return bad


def test_valreport_parser() -> list[str]:
    """The parser must read a wwPDB report without inventing values."""
    from depverdict.diagnose.valreport import ValidationReport
    import xml.etree.ElementTree as ET
    bad = []
    sample = (ROOT / "tests" / "synthetic" / "sample_validation.xml")
    # The fixture directory is created here rather than assumed. It is
    # generated by tests/make_synthetic.py and gitignored, so it is absent
    # on a fresh clone. The report written below is self-contained, so the
    # directory is all it needs.
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text(
        '<?xml version="1.0"?><wwPDB-validation-information>'
        '<Entry pdbid="TEST" PDB-resolution="2.00" PDB-Rfree="0.234" '
        'clashscore="3.2" percent-RSRZ-outliers="1.1"/>'
        '<ModelledSubgroup chain="A" resnum="10" resname="LEU" rsrz="3.10" '
        'rscc="0.55" owab="88.0" rama="OUTLIER" rota="Favored">'
        '<clash clashmag="0.7"/></ModelledSubgroup>'
        '<ModelledSubgroup chain="A" resnum="11" resname="ALA" rsrz="-0.40" '
        'rscc="0.96" owab="20.0" rama="Favored" rota="Favored"/>'
        '</wwPDB-validation-information>')
    v = ValidationReport(str(sample))
    s = v.summary()
    if s["pdb_id"] != "TEST" or s["r_free"] != 0.234:
        bad.append(f"summary parsed wrong: {s}")
    fl = v.flagged()
    if len(fl) != 1:
        bad.append(f"expected 1 flagged residue, got {len(fl)}")
    elif set(fl[0]["flags"]) != {"ramachandran", "rsrz", "clash"}:
        bad.append(f"flags parsed wrong: {fl[0]['flags']}")
    # pytest discards a returned value, so the collected errors are
    # asserted as well as returned.
    assert not bad, "\n".join(bad)
    return bad


def main() -> int:
    ensure_fixture()
    good = FIX / "synthetic.cif"
    sf = FIX / "synthetic.mtz"
    notes = [str(FIX / "synthetic_notes.md")]
    fails = 0

    for label, fn in (("density logic", test_density_logic),
                      ("diagnosis end-to-end", test_diagnosis_runs_end_to_end),
                      ("validation report parser", test_valreport_parser),
                      ("report aggregation", test_aggregation),
                      ("capability reporting", test_capability_reporting)):
        probs = fn()
        if probs:
            fails += len(probs)
            for x in probs:
                print(f"  FAIL  {label}: {x}")
        else:
            print(f"  PASS  {label}")

    for label, fn in (("the network detector catches every import spelling",
                       test_network_detector_catches_every_import_spelling),
                      ("no network code anywhere in the package",
                       test_no_network_code),
                      ("the runner detector catches every spelling",
                       test_the_program_runner_detector_fires_on_every_spelling),
                      ("the egress surface is declared and one program "
                       "contacts a server",
                       test_the_only_declared_network_program_is_the_report_fetcher),
                      ("every uploaded basename is neutral",
                       test_every_uploaded_basename_is_neutral),
                      ("the needs list asks only for what is absent",
                       test_the_needs_list_asks_only_for_what_is_absent),
                      ("the density outcome separates two standards",
                       test_the_density_outcome_separates_two_evidential_standards)):
        try:
            fn()
        except AssertionError as e:
            fails += 1
            print(f"  FAIL  {label}: {e}")
        else:
            print(f"  PASS  {label}")

    r = run(str(good), str(sf), notes)
    bad = [f for f in r["findings"] if f["severity"] in ("BLOCKER", "REQUIRED", "WARNING")]
    if bad:
        fails += 1
        print(f"  FAIL  clean fixture raised: {[f['check'] for f in bad]}")
    else:
        print(f"  PASS  clean fixture: 0 findings, {r['counts'].get('INFO',0)} checks passed")
    if not r["inputs_intact"]:
        fails += 1
        print("  FAIL  inputs were modified by the run")

    BROKEN.mkdir(exist_ok=True)
    text = good.read_text()
    for name, (fn, must) in CASES.items():
        new = fn(text)
        if new == text:
            fails += 1
            print(f"  FAIL  {name}: transform made no change, the case is inert")
            continue
        p = BROKEN / f"{name}.cif"
        p.write_text(new)
        res = run(str(p), str(sf), notes)
        fired = {f["check"] for f in res["findings"]
                 if f["severity"] in ("BLOCKER", "REQUIRED", "WARNING")}
        if must in fired:
            sev = next(f["severity"] for f in res["findings"] if f["check"] == must)
            print(f"  PASS  {name:24} -> {must} [{sev}]")
        else:
            fails += 1
            print(f"  FAIL  {name:24} -> {must} did NOT fire; got {sorted(fired) or 'nothing'}")

    print(f"\n{'FAILURES: ' + str(fails) if fails else 'all tests passed'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
