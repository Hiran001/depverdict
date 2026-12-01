# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The report fetcher refuses by default, and the refusal is enforced.

What this establishes: the transfer does not happen without an explicit
declaration, the refused path opens no socket, an absent fetcher is
reported as could-not-run rather than as a clean report, and both
transports carry the same consent argument by its declared name.

Not established here: that a real fetch returns a usable report. No arm
contacts the wwPDB validation service or performs a transfer. A fetch is
exercised by running the command against the service. That is a network
action and requires the caller's consent. The arms are built so that a
transfer attempt would be a test failure rather than an unnoticed
network call.

On nothing: NOT APPLICABLE does not arise. Every arm constructs its own
input, so there is no empty-corpus case.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import socket
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from depverdict import fetch_report as fr          # noqa: E402

MMCIF = """data_test
_entry.id TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N ALA A 1 1.000 2.000 3.000 1.00 20.00
ATOM 2 CA ALA A 1 2.000 3.000 4.000 1.00 20.00
"""

PDB_FORMAT = """HEADER    TEST
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1
ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 20.00
END
"""


class SocketOpened(AssertionError):
    """A socket was opened on a path that must not touch the network."""


class _NoNetwork:
    """Make any socket creation raise, so a transfer cannot happen quietly.

    This is the arm's instrument. Without it an arm that *intended* to
    stay offline and did not would pass: the refusal would be reported
    and the connection would also have been made, and nothing in the
    return value distinguishes those.
    """

    def __enter__(self):
        self._saved = (socket.socket, socket.create_connection)

        def refuse(*a, **k):
            raise SocketOpened(
                "a socket was opened on a path declared network-free")

        socket.socket = refuse
        socket.create_connection = refuse
        return self

    def __exit__(self, *exc):
        socket.socket, socket.create_connection = self._saved
        return False


def _write(d: pathlib.Path, name: str, text: str) -> pathlib.Path:
    p = d / name
    p.write_text(text)
    return p


def test_default_refuses_and_sends_nothing() -> None:
    """Omitting the consent argument raises, with no network access.

    The positive arm of the control: the refusal is raised.
    """
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        m = _write(d, "m.cif", MMCIF)
        with _NoNetwork():
            try:
                fr.fetch(str(m), str(d / "out"))
            except fr.UploadRefused as exc:
                msg = str(exc)
                assert fr.CONSENT_ARG in msg, (
                    "the refusal must name the argument that permits it, "
                    "or a reader cannot act on it")
                assert "nothing has been sent" in msg.lower()
            else:
                raise AssertionError(
                    "fetch() proceeded without consent, which is the "
                    "defect this control exists to prevent")
        assert not (d / "out").exists() or not list((d / "out").iterdir()), (
            "the refused path wrote output, so something ran")
    print("  ok   default refuses, names the consent argument, "
          "opens no socket")


def test_consent_false_is_as_refused_as_omitted() -> None:
    """Passing the argument as False refuses too.

    The negative arm for the consent test itself: a check written as
    `if CONSENT_ARG in kwargs` would pass a False and is the obvious
    wrong implementation.
    """
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        m = _write(d, "m.cif", MMCIF)
        with _NoNetwork():
            try:
                fr.fetch(str(m), str(d / "out"),
                         **{fr.CONSENT_ARG: False})
            except fr.UploadRefused:
                pass
            else:
                raise AssertionError(
                    f"{fr.CONSENT_ARG}=False was treated as consent, so "
                    f"the check tests presence rather than truth")
    print(f"  ok   {fr.CONSENT_ARG}=False refuses, so the check reads "
          f"the value")


def test_what_would_be_sent_lists_every_file_and_opens_nothing() -> None:
    """The preview names each file and performs no network access."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        m = _write(d, "m.cif", MMCIF)
        sf = _write(d, "sf.cif", "data_sf\n_x 1\n")
        with _NoNetwork():
            plan = fr.what_would_be_sent(str(m), str(sf))
        assert plan["file_count"] == 2, plan["file_count"]
        assert plan["model"].endswith("m.cif")
        assert plan["structure_factors"].endswith("sf.cif")
        assert plan["maps"] is None
        assert plan["consent_argument"] == fr.CONSENT_ARG
        with _NoNetwork():
            one = fr.what_would_be_sent(str(m))
        assert one["file_count"] == 1, (
            "a model alone must count as one file, not as the previous "
            "call's two")
    print("  ok   the preview counts 2 with structure factors and 1 "
          "without, and opens no socket")


def test_a_pdb_format_model_is_refused_before_any_transfer() -> None:
    """Format is decided from content, and refused locally.

    A `.cif` name holding PDB-format records would pass an extension
    test and be refused by the server, which turns a local error into a
    remote one.
    """
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        m = _write(d, "looks_like_mmcif.cif", PDB_FORMAT)
        with _NoNetwork():
            try:
                fr.fetch(str(m), str(d / "out"),
                         **{fr.CONSENT_ARG: True})
            except fr.InputNotAccepted as exc:
                assert "mmCIF" in str(exc)
            except fr.FetchUnavailable:
                raise AssertionError(
                    "the format check must run before availability, so "
                    "a wrong format is named as such rather than as a "
                    "missing tool")
            else:
                raise AssertionError(
                    "a PDB-format file named .cif was accepted")
    print("  ok   content decides format, and a PDB-format model is "
          "refused locally")


def test_absent_fetcher_is_could_not_run_not_a_pass() -> None:
    """With no fetcher reachable, consent produces COULD NOT RUN.

    The environment without a fetcher is reproduced by replacing the
    locator's answer, because a Phenix installed at an absolute path is
    not hidden by any environment variable.
    """
    saved_which, saved_root = fr.shutil.which, fr.phenix.root
    try:
        fr.shutil.which = lambda *a, **k: None
        fr.phenix.root = lambda: None
        av = fr.available()
        assert av["usable"] is False, av
        assert "why" in av and av["why"], (
            "an unusable fetcher must say why, or the caller cannot "
            "report what was not checked")
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            m = _write(d, "m.cif", MMCIF)
            with _NoNetwork():
                try:
                    fr.fetch(str(m), str(d / "out"),
                             **{fr.CONSENT_ARG: True})
                except fr.FetchUnavailable as exc:
                    assert "Phenix" in str(exc) or "phenix" in str(exc)
                else:
                    raise AssertionError(
                        "an absent fetcher returned something other than "
                        "FetchUnavailable, so an absence could read as a "
                        "clean report")
    finally:
        fr.shutil.which, fr.phenix.root = saved_which, saved_root
    print("  ok   an absent fetcher is COULD NOT RUN, with a stated "
          "reason")


def test_the_consent_argument_is_declared_on_both_transports() -> None:
    """Both surfaces carry the argument, by parsed declaration.

    The parameters are collected from the parsed signature rather than
    by searching the text. A substring search for the name matches the
    call that forwards it, so a parameter deleted from the signature
    would still be found.
    """
    mod = pathlib.Path(__file__).resolve().parents[1] / "depverdict"

    tree = ast.parse((mod / "server.py").read_text())
    declared = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == "fetch_validation_report":
            a = node.args
            declared = {x.arg for x in
                        a.posonlyargs + a.args + a.kwonlyargs}
    assert declared is not None, (
        "fetch_validation_report is not defined in server.py, so the "
        "MCP transport does not carry it")
    assert fr.CONSENT_ARG in declared, (
        f"server.fetch_validation_report does not declare "
        f"{fr.CONSENT_ARG}: found {sorted(declared)}")

    cli = (mod / "cli.py").read_text()
    flag = "--" + fr.CONSENT_ARG.replace("_", "-")
    assert flag in cli, f"the CLI does not declare {flag}"
    assert f'dest="{fr.CONSENT_ARG}"' in cli, (
        f"the CLI flag must land on {fr.CONSENT_ARG} so both transports "
        f"name one thing")

    sig = inspect.signature(fr.fetch)
    assert fr.CONSENT_ARG not in sig.parameters, (
        "fetch() takes consent through **kwargs deliberately, so that a "
        "caller who misspells it gets a TypeError rather than a silent "
        "default")
    print("  ok   both transports declare the consent argument by name, "
          "read from the parsed signature")


def test_a_misspelled_consent_argument_raises() -> None:
    """A near-miss is an error, not a silent refusal-by-default.

    Without this, `i_am_sending_this_to_wwPDB=True` would refuse and the
    caller would read the refusal as the rule working rather than as
    their own typo.
    """
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        m = _write(d, "m.cif", MMCIF)
        with _NoNetwork():
            try:
                fr.fetch(str(m), str(d / "out"),
                         i_am_sending_this_to_wwPDB=True)
            except TypeError as exc:
                assert "unexpected argument" in str(exc)
            else:
                raise AssertionError(
                    "a misspelled consent argument was swallowed")
    print("  ok   a misspelled consent argument raises TypeError")


if __name__ == "__main__":
    test_default_refuses_and_sends_nothing()
    test_consent_false_is_as_refused_as_omitted()
    test_what_would_be_sent_lists_every_file_and_opens_nothing()
    test_a_pdb_format_model_is_refused_before_any_transfer()
    test_absent_fetcher_is_could_not_run_not_a_pass()
    test_the_consent_argument_is_declared_on_both_transports()
    test_a_misspelled_consent_argument_raises()
    print("all arms pass: the transfer is refused by default and the "
          "refusal is enforced")
