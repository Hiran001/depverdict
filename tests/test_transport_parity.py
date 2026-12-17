#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every capability the command line offers is reachable from the server, or
is declared as command-line only with a reason.

An operation is documented as available through both transports. The schema
control, tests/test_one_schema.py, compares the output of one operation
across both interfaces, and that comparison passes while an operation exists
on one interface and not the other. This control compares the inventories.

A capability may legitimately exist on one transport only. It is then
declared here with a reason and printed on every run. An undeclared
difference fails.

With the command line or the server module absent, or with no action or no
tool found in them: NOT A PASS, exit status 2, and the output says that
nothing was compared. Both files are read as source text, so the server's
optional dependency is not needed.

Exit status: 0 parity or declared, 1 an undeclared gap, 2 could not run.

Run: ./.venv/bin/python -I tests/test_transport_parity.py
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLI = ROOT / "depverdict" / "cli.py"
SERVER = ROOT / "depverdict" / "server.py"

#: A command-line action, and the server tool that offers the same
#: capability. `None` means the capability is command-line only, and the
#: string beside it is the reason, which is printed on every run.
EXPECTED = {
    # The archive's own validation is reachable on both transports. An
    # agent driving the tools needs the held-out verdict as much as a
    # person does. Without it the served route could report only what
    # this package measured about its own work.
    "--end-to-end": "end_to_end",
    "--fetch-report": "fetch_validation_report",
    "--what-would-be-sent": "what_would_be_sent",
    "--diagnose": "diagnose_flags",
    # Both transports expose the TLS diagnostic, because an orchestrator
    # choosing between the two repairs needs it as much as a person does.
    "--diagnose-tls": "diagnose_tls",
    "--ligands": "check_ligands",
    "--waters": "review_waters",
    # A deletion both transports expose. It is the one coordinate write
    # that needs no map: an atom at occupancy 0 contributes nothing to
    # Fcalc, so removing it cannot move R. The finding it resolves is a
    # BLOCKER, which an agent running the tool would otherwise have to
    # resolve by hand.
    "--drop-zero-occupancy": "drop_zero_occupancy",
    "--retarget-dictionary": "retarget_dictionary",
    "--fix-real-space": "real_space_fit",
    "--improve": "improve",
    "--what-do-i-need": "what_do_i_need",
    "--omit-site": "omit_site",
    "--refine": "refine",
    "--paired-refinement": "paired_refinement",
    "--diagnose-hand": "diagnose_hand",
    "--relabel-space-group": "relabel_space_group",
    "--carry-free-set": "carry_free_set",
    "--unmerged": "read_unmerged",
    "--expand-tls": "repair_tls",
    "--remove-tls": "repair_tls",
    "--fix-ligands": "fix_ligands",
    "--identify": "identify_components",
    "--compare-reports": "compare_reports",
    "--triage": "triage_report",
    "--fix-geometry": "fix_geometry",
    # The decision, on both transports, so that an agent driving this
    # package can reach the question it is meant to answer and receive
    # the CHOICE record.
    "--advise-unsupported": "advise_unsupported",
    # The ligand-geometry decision, on both transports, for the reason
    # stated above: a report flags a ligand's bonds and the remedy depends
    # on which of two opposite causes it is, so an agent driving this
    # package has to be able to ask. Its three inputs are parameters of
    # the same tool rather than actions of their own.
    "--advise-ligand-geometry": "advise_ligand_geometry",
    "--ligand-dictionary": "advise_ligand_geometry",
    "--candidate-dictionary": "advise_ligand_geometry",
    "--component": "advise_ligand_geometry",
    "--apply-unsupported": "apply_unsupported",
    "--restrain-from-report": "restrain_from_report",
    # The declared escape hatch from the density condition. Both
    # transports expose it, the command line as a flag and the server as
    # fix_geometry's `geometry_only` argument, because a run measured
    # against the restraint library alone is a different claim on either.
    "--geometry-only": "fix_geometry",
    "--geometry": "fix_geometry",
    # The side-chain torsion route: the writing action and the reporting
    # action each have a server tool of the same name.
    "--fix-rotamers": "fix_rotamers",
    "--rotamers": "rotamers",
    # The continuous density fit, in its reporting form. `--fix-real-space`
    # above is the writing form. Both map to `real_space_fit`, which
    # applies when it is given `out_dir` and otherwise reads only.
    "--real-space": "real_space_fit",
    # A modifier of --geometry, not a capability of its own: the server
    # carries it as fix_geometry's `validation_report` argument. It is
    # mapped to that tool rather than declared command-line only, because
    # the capability does exist on both transports.
    "--targets-from-report": "fix_geometry",
    "--doctor": "toolchain",
    "--aggregate": None,
    "--register": None,
    "--prune-waters": "review_waters",
    "--remove-review": "review_waters",
    "--all-residues": "diagnose_flags",
    "--brief": "check_deposition",
    "--strict": "check_deposition",
    "--json": "check_deposition_json",
    "--verbose": "check_deposition",
    "--what-changed": None,
    "--write": None,
    # Modifiers of another action rather than actions of their own: they
    # name no operation, and on the server they are parameters of the
    # tool they modify.
    "--amplitudes": "diagnose_hand",
    "--scaling-log": "read_unmerged",
    # A modifier of the deposition check, carried on the server as the
    # `clashscore` argument of both check_deposition and
    # check_deposition_json. Mapped to the tool rather than declared
    # command-line only, because the capability exists on both transports:
    # it turns on the one arm of the contact check that runs the program
    # the archive's own validation pipeline uses.
    "--clashscore": "check_deposition",
    # Refinement parameters, carried on the server as arguments of the tools
    # that run a refinement: `observation` on both `refine` and
    # `restrain_from_report`, `restraint_sigma` on the latter. Mapped to a
    # tool rather than declared command-line only, because the capability
    # exists on both transports. Each names a choice the caller must make
    # and the result must record: which observation was refined against,
    # and at what sigma the report's targets were imposed.
    "--observation": "refine",
    "--restraint-sigma": "restrain_from_report",
    # Each is a question about one deposition and so belongs on both
    # transports, and each has a tool of its own name on the server.
    "--archive-geometry": "archive_geometry",
    "--declared-standards": "declared_standards",
    "--build-package": "build_package",
    "--check-delivery": "check_delivery",
    # Inputs to --check-delivery, taken by both transports.
    "--deposited-model": "check_delivery",
    "--intended-component": "check_delivery",
}

#: Reasons for a capability that is deliberately command-line only.
ONLY_CLI = {
    "--aggregate": "summarises reports a maintainer has collected on disk; "
                   "it is not a question about one deposition",
    "--register": "writes a client configuration file, which is a setup step "
                  "performed before any server exists to call",
    "--what-changed": ("a modifier of --build-package, carried into the "
                       "manifest; the server tool takes it as a "
                       "parameter of the same name"),
    "--write": "a modifier of --register and shares its reason",
}


def cli_actions() -> set:
    """Every long option the command line defines."""
    s = CLI.read_text()
    return set(re.findall(r'ap\.add_argument\("(--[a-z-]+)"', s))


def server_tools() -> set:
    s = SERVER.read_text()
    return set(re.findall(r"@mcp\.tool\(\)\s*\ndef ([a-z_]+)", s))


results = []


def check(name, ok, detail=""):
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + str(detail)) if detail else ''}")


def main() -> int:
    if not SERVER.is_file() or not CLI.is_file():
        print("the command line or the server module is absent, so nothing "
              "was compared. NOT A PASS.")
        return 2
    actions, tools = cli_actions(), server_tools()
    if not actions or not tools:
        print(f"NOT A PASS: {len(actions)} command-line action(s) and "
              f"{len(tools)} server tool(s) were found, so the comparison "
              f"would pass over an empty set.")
        return 2

    print(f"  {len(actions)} command-line action(s), {len(tools)} server "
          f"tool(s)")

    # Every flag exempted as an input is declared on the server. Listing
    # a flag here states that both transports take it. That is a claim
    # about server.py, so the arm below reads it from server.py.
    INPUT_EXEMPT = {
        "--maps": ("maps",),
        # Two inputs, each backed by a server parameter, which the arm
        # below requires to be declared in a parsed signature.
        # `--structural-ions` carries a distinction that is the
        # depositor's and is not recoverable from the coordinates, so an
        # agent driving the loop needs it as much as the command line
        # does. `--refinement-script` is declared by `diagnose_tls` as
        # `refinement_script`: an agent reading a TLS verdict needs the
        # script, because it is a witness that settles residual against
        # total ADPs where the measured witnesses do not.
        "--structural-ions": ("structural_ions",),
        "--refinement-script": ("refinement_script",),
        "--compare-to": ("compare_to",),
        "--ligand-identity": ("ligand_identity",),
        # A name for a component, taken by `identify_components` and
        # `end_to_end` as `ligand_name`, as the command line takes it with
        # --identify and --end-to-end.
        "--ligand-name": ("ligand_name",),
        "--sf": ("structure_factors",),
        "--reference-sequence": ("reference_sequence",),
        "--rsrz-outliers": ("rsrz_outliers",),
        "--maps-model": ("maps_model",),
        "--decline": ("decline", "declined"),
        "--min-gain": ("min_gain",),
        "--max-cycles": ("max_cycles",),
        # The loop's bar on R-free against the run's input, taken by
        # `improve` and `end_to_end` under the same name.
        "--r-free-max-rise": ("r_free_max_rise",),
        # The loop's choice of test set where a structure-factor mmCIF's
        # status column and free-flag column name different test sets,
        # taken by `improve` and `end_to_end` under the same name; each
        # of the two is checked by name in tests/test_free_set_choice.py.
        "--free-set": ("free_set",),
        "--maps-policy": ("maps_policy",),
        "--i-am-sending-this-to-wwpdb": ("i_am_sending_this_to_wwpdb",),
        # Every input exempted as shared is listed in this dict, so
        # that each one is checked against the signatures in server.py
        # by the arm below.
        "--out-dir": ("out_dir",),
        "--validation-report": ("validation_report",),
        "--notes": ("notes",),
        # The two transports spell this one differently: the command
        # line takes `--libin` and the server parameter is
        # `restraint_dictionary`. Both names are carried so the match
        # is on the server's own spelling rather than on the flag's.
        "--libin": ("libin", "restraint_dictionary"),
        "--ncyc": ("ncyc",),
        "--ligand": ("ligand", "codes"),
        "--expect-smiles": ("expect_smiles", "smiles"),
        "--expect-code": ("expect_code",),
        "--expect-heavy-atoms": ("expect_heavy_atoms",),
        "--allow-ligand-loss": ("allow_ligand_loss",),
    }
    #: Command-line options that have no server counterpart and are not
    #: expected to, each with the reason. A flag reaches this dict only
    #: because it is not a capability, and the arm below reports anything
    #: that is in neither inventory.
    NO_COUNTERPART = {
        "--help": "argparse's own usage output, not a capability",
        "--version": "argparse's own version and licence output, not "
                     "a capability",
        "--report": "writes a shareable feedback file about how the "
                    "checks behaved on this run, for the user to "
                    "read and decide about. There is nothing for a "
                    "caller to receive and nothing is sent",
    }
    # The signature, not the file text. A substring search over
    # server.py also matches a forwarding call such as
    # `maps_model=maps_model`, which is present whether or not the
    # parameter is declared. The parameter names are therefore
    # collected from the parsed function definitions.
    tree = ast.parse(SERVER.read_text())
    params = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs):
                params.add(arg.arg)
    absent = []
    for flag, names in INPUT_EXEMPT.items():
        if not any(n in params for n in names):
            absent.append(f"{flag} (looked for {'/'.join(names)})")
    # Scope. `params` is the union over every function defined in
    # server.py, so this arm establishes that the name is declared by
    # at least one of them. Not assessed here: that each tool needing
    # the flag declares it. For `i_am_sending_this_to_wwpdb`, which
    # two tools take, that per-tool claim is checked against one named
    # function at a time in tests/test_fetch_report.py and
    # tests/test_end_to_end_chain.py.
    check("every input-exempted flag is declared by at least one server "
          "tool (NOT by each tool that needs it: see the note above)",
          not absent,
          "exempted as shared but absent from server.py: "
          + ", ".join(absent) if absent else "")
    # Every declared non-capability gives a reason, so NO_COUNTERPART
    # holds only options that have been considered.
    unexplained = sorted(f for f, why in NO_COUNTERPART.items()
                         if not str(why).strip())
    check("every option declared to have no counterpart gives a reason",
          not unexplained,
          f"declared with no reason: {unexplained}" if unexplained else "")

    # An action that appears in none of the three tables fails.
    undeclared = sorted(a for a in actions
                        if a not in EXPECTED
                        and a not in INPUT_EXEMPT
                        and a not in NO_COUNTERPART)
    check("every command-line action is accounted for, as having a server "
          "counterpart or as declared command-line only",
          not undeclared,
          f"undeclared: {undeclared}" if undeclared else "")

    missing = sorted(a for a, t in EXPECTED.items()
                     if t is not None and a in actions and t not in tools)
    check("every action with a declared counterpart has that tool on the "
          "server", not missing,
          f"absent from server.py: {missing}" if missing else "")

    bad_reason = sorted(a for a, t in EXPECTED.items()
                        if t is None and a not in ONLY_CLI)
    check("every command-line-only capability gives a reason",
          not bad_reason, bad_reason)

    # The guide's tool list is a third inventory, and the one a reader
    # sees. Its stated count and its listed names are compared with the
    # server's tools.
    readme = (ROOT / "GUIDE.md")
    if not readme.exists():
        print("  GUIDE.md is absent, so its inventory was NOT compared. "
              "That is missing coverage, not agreement.")
    else:
        rt = readme.read_text()
        m = re.search(r"The (\d+) tools are (.*?)\nand `([a-z_]+)`\.",
                      rt, re.S)
        if m is None:
            check("the README states its tool inventory in the form this "
                  "control reads", False,
                  "no 'The N tools are ...' sentence was found, so the "
                  "inventory could not be compared")
        else:
            listed = set(re.findall(r"`([a-z_]+)`", m.group(2)))
            listed.add(m.group(3))
            stated = int(m.group(1))
            check("the README's stated tool count equals the number it "
                  "lists", stated == len(listed),
                  f"says {stated}, lists {len(listed)}")
            check("the README's tool list is exactly the server's "
                  "inventory", listed == tools,
                  f"only in README: {sorted(listed - tools)}; only in "
                  f"server: {sorted(tools - listed)}")

    print("\n  declared command-line only:")
    for a in sorted(ONLY_CLI):
        print(f"    {a}: {ONLY_CLI[a]}")

    bad = [i for i, x in enumerate(results) if x is not True]
    print(f"\n  {len(results) - len(bad)} of {len(results)} parity controls "
          f"passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the two transports return "
          "the same ANSWER, which tests/test_one_schema.py compares for one "
          "operation, nor that a tool's arguments match its action's. It "
          "compares the inventories.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
