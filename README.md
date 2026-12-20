# DepVerdict

Deposition-readiness checking and correction for macromolecular crystal
structures.

DepVerdict reads a refined model, its reflection file and its notes. It
reports what the wwPDB will reject, which annotations are missing, and where
the files contradict each other. Given a wwPDB validation report, it corrects
the flagged sites the data supports and declines the rest with the number
that declined each one.

## Quick start

The repository ships a generator for a complete synthetic package, so the
example below needs no experimental data.

```bash
python3 -m venv .venv
./.venv/bin/pip install -e .
./.venv/bin/python tests/make_synthetic.py /tmp/depverdict-tutorial
./.venv/bin/depverdict /tmp/depverdict-tutorial/synthetic.cif \
    --sf    /tmp/depverdict-tutorial/synthetic.mtz \
    --maps  /tmp/depverdict-tutorial/synthetic_maps.mtz \
    --notes /tmp/depverdict-tutorial/synthetic_notes.md \
    --reference-sequence /tmp/depverdict-tutorial/synthetic_reference.fasta
```

```
VERDICT: READY
  MODEL:   the MODEL was NOT assessed: no check that examines it ran, and that is not a clean bill
  BLOCKER: 0  REQUIRED: 0  UPSTREAM: 0  WARNING: 0  UNCHECKED: 0  INFO: 18
```

`READY` is about the files and their annotation. The `MODEL` line is about
the structure. The check reads only and writes nothing.

## Install

Requires Python 3.11 or later. The deposition checks need only `gemmi` and
`numpy`, which `pip install -e .` installs from PyPI, as in the quick start.

```bash
./.venv/bin/depverdict --doctor
```

`--doctor` reports what this machine can run and what each missing piece
would enable. It reports refinement as available only where CCP4 can be run
and the monomer library refinement reads can be built and verified.

| to do this | you need |
|---|---|
| check a deposition, measure density | Python, `gemmi`, `numpy` |
| check ligand chemistry | the wwPDB Chemical Component Dictionary; `--doctor` prints the command that fetches it |
| resolve a SMILES to a CCD code, add a ligand from a SMILES | RDKit: `pip install -e '.[ligand]'` |
| ligand stereochemistry: which stereoisomer a component is, its hand at each center, rebuilding an inverted center | RDKit |
| refine, generate ligand restraints | CCP4 (REFMAC, AceDRG) |
| obtain a validation report from the wwPDB service | Phenix |
| connect an AI assistant | `pip install -e '.[mcp]'` |

[docs/INSTALL.md](docs/INSTALL.md) covers every external program and the
reference data.

## Check a deposition (read-only)

```bash
./.venv/bin/depverdict model.cif --sf data.mtz --notes methods.md
```

| exit | verdict |
|---|---|
| `0` | nothing blocks deposition |
| `1` | a finding blocks deposition (`--strict` adds warnings) |
| `3` | a check could not run for want of an input; the report names it |

`--json` prints the same result as data, and `--verbose` lists the checks
that found nothing. Nothing is written. [docs/INPUTS.md](docs/INPUTS.md)
lists what each check reads.

## Correct and refine before deposition

`--improve` runs the decision loop on a copy of the model. It needs the
reflection file and a new output directory outside every input's tree.

```bash
./.venv/bin/depverdict model.cif --sf data.mtz --maps maps.mtz \
    --validation-report report.xml --improve --out-dir run1
```

Each cycle applies one operation chosen by the package's policy, measures
the result against the data, and keeps or rolls it back by criteria
registered before the first cycle. The run writes into `--out-dir`:

| file | what it holds |
|---|---|
| `run_record.json` | the stop reason, the final model, every input conversion |
| `decision_log.jsonl` | one row per cycle: the operation, its evidence, the verdict |
| `DECISION_LOG.md` | the same log, readable |
| `cycle_registration.json` | the criteria registered before the first cycle |

The validation report must describe the starting model. A report that names
a different residue than the model carries at any position is refused before
anything runs, and so is a report none of whose rows the model carries.
Rows on residues the model no longer carries, such as removed
waters, are counted and do not refuse.

**The R-free bar.** Where the run's REFMAC measures both, a kept cycle may
raise R-free against the run's input by at most `--r-free-max-rise`. Where
either is not measured the comparison is not made, which is not a pass. The
default is `0.0005`. Any value from `0` to `0.0020`, at no more than four
decimals, is accepted. For a poorly refined model the bar may be relaxed up
to `0.0020`, the tolerance within which the program's own comparison of two
archive reports treats an R-free change as noise. A relaxed bar can keep
more cycles. The bar is measured against the run's input, so once a
whole-model refinement is kept it rarely decides a later cycle.

**Two test sets in one file.** A structure-factor mmCIF whose status column
(`_refln.status`) and free-flag column name different test sets stops the
run before anything is written or sent. The message gives the size of each
set. Choose one with `--free-set status` or `--free-set flag`. The run
record and the decision log carry the choice. A file whose two columns
agree is read as before.

**Sending to the wwPDB service.** `--end-to-end` runs the deposition check,
fetches a report for the input, runs the loop, and fetches a second report
for the result. It sends the model and the structure factors to the wwPDB
validation service, so it is refused unless `--i-am-sending-this-to-wwpdb`
is given.

```bash
./.venv/bin/depverdict model.cif --sf data.mtz --what-would-be-sent
./.venv/bin/depverdict model.cif --sf data.mtz --end-to-end \
    --out-dir run2 --i-am-sending-this-to-wwpdb
```

`--what-would-be-sent` lists every file that would go and opens no
connection. A blocking finding stops the chain before anything is sent. The
exception is atoms at occupancy zero, a readiness item that is reported and
does not stop the chain. The service recalculates R-free on the same free
reflections the loop uses to keep or refuse a change. Its value is therefore
an external cross-check of the loop's choices, not a blind test.

## Optional: an AI assistant through the MCP server

An assistant is not required. Every command above runs without one, and no
language model takes part in a run: the loop's decisions are made by the
program's fixed rules.

```bash
./.venv/bin/pip install -e '.[mcp]'
./.venv/bin/depverdict --register
```

`--register` prints the command that registers the server with Claude Code
where that client is installed, and a configuration block any MCP client
takes. The server's tools mirror the command line's actions, and the refusal to send
without consent applies on both. [AGENT_BRIEF.md](AGENT_BRIEF.md) is the guide an assistant reads,
and [INSTRUCTIONS.md](INSTRUCTIONS.md) gives the rules for which flags to
leave alone.

## Platforms

| platform | as tested |
|---|---|
| Linux | the full suite, refinement included, runs on Linux, and every result reported for this release was produced there. The CI workflow runs the portable suite on Ubuntu with Python 3.11, 3.12 and 3.13 |
| Windows | the CI workflow runs the portable suite on Windows with Python 3.12, without CCP4, the Chemical Component Dictionary or RDKit. A green run says the portable layer runs on Windows, not that refinement was exercised. Refinement on Windows has not been demonstrated. CCP4's restraint libraries are looked for where CCP4 9 keeps them on Windows, and `--doctor` reports refinement only where they can be used. WSL2 with CCP4 installed there runs as Linux |
| macOS | not tested |

## Data handling

Only `--fetch-report` and `--end-to-end` send anything, and both are refused
without `--i-am-sending-this-to-wwpdb`. Every other part of the package runs
locally: no telemetry, no remote lookup, no credential. Inputs are never
modified, and each run reports whether they are intact. The test fixtures
are synthetic.

## License

DepVerdict is licensed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
(`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES`). Academic and other
noncommercial use is free. Commercial use needs a separate license, described
in `COMMERCIAL.md`. CCP4 and Phenix carry their own licenses.

Contact: Lamabadu Warnakulasuriya Patabendige Hiran Malinda,
hiranmalinda001@gmail.com, also for a commercial license.

## Use of AI tools

The author designed the architecture, methods and acceptance criteria of
DepVerdict. The code was written with Claude (Anthropic) as a programming
assistant, under his direction. It is validated through the regression test
suites and the benchmarks. The author is responsible for the software.

## Reference

| document | contents |
|---|---|
| [GUIDE.md](GUIDE.md) | what each layer does, the tutorial on the synthetic package, the decision loop and the end-to-end chain in full, scope and validation, ligands, density and water triage |
| [docs/INSTALL.md](docs/INSTALL.md) | every external program and the reference data |
| [docs/INPUTS.md](docs/INPUTS.md) | the inputs each command reads |
| [CAPABILITIES.md](CAPABILITIES.md) | the checks, operations and options, generated from the source |
| [INSTRUCTIONS.md](INSTRUCTIONS.md) | the rules for deciding which validation flags to leave alone |
| [AGENT_BRIEF.md](AGENT_BRIEF.md) | how an assistant drives DepVerdict |
