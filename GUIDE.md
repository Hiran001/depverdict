# DepVerdict guide

The detail behind [README.md](README.md): what each layer does and has been
validated on, the tutorial on the synthetic package, the decision loop and
the end-to-end chain, ligands, density and water triage. Installation of
the external programs is in [docs/INSTALL.md](docs/INSTALL.md) and the
inputs of each command in [docs/INPUTS.md](docs/INPUTS.md).

## What it does

| | |
|---|---|
| **40 checks in 9 families** | format, entity, metadata, numbers, data, consistency, ligand, density, geometry. Measured over 200 released entries: 47 blocker findings from 3 checks, two of them about the experimental data and the third a format check. Every synthetic defect case is detected |
| **Cross-file comparison** | the coordinate file against the reflection file against the methods text. Neither a single-file tool nor a validation report makes this comparison |
| **Ligand chemistry against the CCD** | identity, atom names, elements, formal charge, obsolete codes, declaration, restraint coverage, covalent links the coordinates imply, and declared links the coordinates contradict. 68 controls, passing in both directions |
| **Density, measured against the map's own empty space** | the threshold is taken from the same map and not from another structure. Unmodeled density is reported as position and volume with the nearest atom and its symmetry code |
| **Refinement and water triage** | REFMAC is driven directly and writes mmCIF. In the decision loop the refined coordinates, occupancies and B factors are written back into the annotated model, so its annotation is kept. A control plants 12 clashing and 12 void waters into a 1233-water entry: 12 of 12 flagged in each class, 0 of the 1233 real ones condemned |
| **TLS displacement parameters, detected and repaired** | a file that states TLS groups and carries no anisotropic displacement parameters is a `BLOCKER`: the archive requires full B factors, and the standalone validation service refuses such a file, so the correction is a precondition for deposition. Two repairs exist and are not interchangeable, because the deposited parameters are either residual or already total. `diagnose_tls` decides which from three witnesses, each of which can decline, and returns `UNDECIDED` unless two agree. `repair_tls` performs either and refuses the one the file's own refinement record contradicts. Neither moves an atom, and both assert it. `tests/test_tls_diagnosis.py`, `tests/test_tls_repair.py`, `tests/test_tls_anisou.py` |
| **The whole chain, judged at both ends** | `--end-to-end` runs the deposition check and the structure-factor test first, fetches a report for the input, runs the local decision loop to saturation, and fetches a second report so that the wwPDB judges the result. A package with a blocking finding, or without structure factors, transfers nothing, because the checks that can stop the chain run before any transfer. The one exception is atoms at occupancy zero (`format.occupancy`): a readiness item for the depositor, reported and not stopped on, because such atoms add nothing to the structure factors and the loop holds them fixed. The chain is one round, bounded at `2` fetches, and nothing that chooses an operation reads the second report, so no operation is tuned against the judge's output. The first report is passed into the decision loop, whose policy reads its rotamer, RSRZ, clash and Ramachandran rows to choose targets. Four of the six judged metrics are therefore target-selected, and a movement in those shows that the intended change reaches the intended classification, not that the structure is better. `DCC_R` and `DCC_Rfree` are not read by the policy and are the candidates for the comparison. Both must be readable from both reports before a verdict is more than `PARTIAL`. `DCC_R` is dropped on any run where a kept operation refines against the data, and on any run whose applied operations were not stated, because R-work is the quantity a reciprocal-space refinement minimizes. `DCC_Rfree` is then the held-out endpoint, since REFMAC withholds the free set from the target function. It is held out of the selection and not of the loop: the archive recalculates R-free on the same free reflections the loop uses to keep or refuse a change, so it is an external cross-check and not a blind test. A model that did not change gets no second fetch, and the outcome states this. A second fetch that could not happen is reported as `NOT_JUDGED` and not as a pass |
| **The validation report, obtained on request** | `--fetch-report` sends the model and, when supplied, the structure factors to the wwPDB validation service and returns its XML, which every reader here takes unmodified. **It is refused unless `--i-am-sending-this-to-wwpdb` is passed**, and `--what-would-be-sent` lists what would go without opening a connection. A report obtained by hand is the same artefact and needs no network |
| **Which flagged residues to leave alone** | given a wwPDB validation report and map coefficients, each flagged residue is assessed against the density. A flag reports the model, and whether the data supports changing it is a separate question. Measured on the wwPDB reports of 220 released entries, over the residues of those that supply a fit value: one Ramachandran outlier in three sits in density too poor to support changing the geometry, against one in twenty-three of the residues the same reports do not flag |
| **Every flag the report reader returns, placed** | each flag lands in exactly one of `8` outcomes, computed from a measurement: an applied operation and its before and after values, the number that declined one, a density verdict at those coordinates, or the absence of an operation for that class. Three denominators are reported separately: coverage over the flags the reader returned, performance over the flags an operation could address, and how much of the report was read, a count over its declared sections that is reported as UNMEASURED where the reader cannot supply it. The PDF reader reconciles each list against the count the report declares for it and counts the declared sections it has no handler for. The XML reader has neither to work from |
| **Covalent geometry and side-chain torsions corrected, or declined with the reason** | `7` rigid operations: a bond angle by rotating the fragment beyond its apex atom, a bond length by translating along the bond, `N-CA-C` as its own case, a collapsed group by superposing the dictionary conformer, an Asn, Gln or His flip, a side-chain torsion rotated onto a target, and a protein side chain's planar group projected onto its best-fit plane with the main chain held. An operation is applied only if the restraint it targeted is satisfied, no restraint that was satisfied is pushed outside tolerance, and no atom it moved gains a clash. `tests/test_geometry_operations.py` holds the operations, `tests/test_report_targets.py` the target selection |
| **Coverage is part of the verdict** | a check with no input reports `UNCHECKED` and the verdict is computed after coverage, so a check that did not run is not read as a pass |

**Inputs are protected from modification by three mechanisms.** Every file a
run reads is registered before any output path is approved, including a file
named inside an operation. Every writer resolves its destination through one
check that refuses a path outside the output directory, a path that is a
registered input, and a symlink or hard link that aliases one. Every input is
re-digested after the last write, and the run fails if any digest moved. The
guarantee covers every file a run is given and every writer in the package.
`tests/test_input_overwrite.py` exercises both.

**One surface sends data off the machine, and it is refused by default.**
`--fetch-report` and `--end-to-end` send the model, and the structure
factors when supplied, to the wwPDB validation service. Both raise unless
`--i-am-sending-this-to-wwpdb` is also passed, and `--what-would-be-sent`
lists every file that would go without opening a connection. Every other
part of the package is local. [Data handling](#data-handling) gives the
full statement and its scope.

**Two stages.** Before a validation report exists, DepVerdict checks the
package for the conditions a report does not carry. This stage needs no
report, and none of the 40 checks reads one. Once a report exists, DepVerdict
places every flag its reader returns and corrects what the evidence supports
correcting.

**An applied edit is reported as awaiting verification.** A correction is
measured against the restraint library, and the flag was raised under the
archive's criterion. An accepted edit therefore reports
`applied_awaiting_verification` until a new validation report shows whether
the flag is still raised.

[Scope and validation](#scope-and-validation) states what each layer has
been validated on and what it requires.

## The Chemical Component Dictionary

The ligand checks read the wwPDB Chemical Component Dictionary, the
dictionary the archive validates a deposition against.

```bash
./scripts/get_ccd.sh          # 113 MB of public reference data from the wwPDB
```

The script is shipped inside the package as well (`depverdict/data/get_ccd.sh`),
so an installed package carries it, and `depverdict --doctor` prints the
command that runs it on that installation. Where no copy is named in
`DEPVERDICT_CCD`, the package takes the fullest copy it finds; where that copy
holds nothing revised in the last 30 days, or carries no revision date,
`--doctor` marks the dictionary line `!!` and every check report that read
it carries a `REFERENCE DATA` warning naming the copy, its age and that
command.

Run it on a machine that has CCP4 as well. CCP4 ships a copy at
`$CCP4/share/libcifpp/components.cif`. That file is libcifpp's bundled
snapshot and ages with the CCP4 release. On one installation the snapshot
was five months old and defined 49,897 components against the archive's
51,389, with 1,492 components present in the archive and absent from the
snapshot and none the other way. `ligand.component_known` reports a code it
cannot find as a `BLOCKER`, so under a stale dictionary a valid released
component is reported as undepositable. DepVerdict therefore uses the local
copy that defines the most components, unless `$DEPVERDICT_CCD` names one. It
states which copy it used, and the date that copy was built, in the evidence
for every such finding, and `--doctor` warns when a fuller copy is present
and unused.

Without the dictionary every other part runs, and the ligand chemistry is
reported as unverified. `--doctor` states which applies.

## Why this exists

Data reduction, phasing and refinement are well served: DIALS and xia2
reduce the data, Phaser with a predicted model usually phases it, REFMAC and
its peers refine it, and PDB-REDO re-refines it. Preparing the deposition is
less well served, and a large share of that work is not crystallography:

- identical chains declared as several entities instead of one
- SEQRES built from the coordinates, hiding disorder and expression tags
- source organism, expression host and crystallization conditions recorded
  in a notebook and in no program's output
- wavelength taken from notes and not from image headers, and disagreeing
- a split mmCIF category, which OneDep rejects outright
- refinement statistics in a header that was not regenerated after the
  coordinates were edited
- a ligand whose provenance in the coordinate file contradicts the Methods

None of these damages a model, each blocks deposition, and none is reported
by a validation report or a refinement program.

### Design principle

A validation report assesses a model against the archive's criteria. It does
not state what the data supports changing. Preparing a deposition asks a
different question: what the package must contain and what in it will
prevent acceptance. A geometric flag may fall on atoms the data does not
place, and changing the geometry there strains the model to satisfy the
report while the improved metric conceals the strain.

**No change is accepted because a metric improved.** The checks read only.
The operations that write coordinates, among them the geometry and torsion
corrections, the ligand edits and the refinement, write into an output
directory the caller names, never beside an input. Each accepts a change on
its own measured conditions. [INSTRUCTIONS.md](INSTRUCTIONS.md) gives the
rules for deciding which flags to leave alone.

## Install

Requires Python 3.11 or later. The deposition checks run on `gemmi`, an
open-source library that installs from PyPI, and need no other program.
Refinement, MolProbity validation and validation-report requests run CCP4
and Phenix, which are installed separately under their own licenses.
`docs/INSTALL.md` lists every external program, what needs it and how to
update it; `docs/INPUTS.md` lists the inputs each command reads.

```bash
./scripts/install.sh
```

The script creates a virtualenv, installs DepVerdict and its dependencies,
runs the test gate, checks the environment and prints how to connect an
assistant. DepVerdict is installed as a package and is not run out of its
source tree, so it is invoked from the directory that holds the data:

```bash
/path/to/depverdict/.venv/bin/depverdict model.cif --sf data.mtz
```

No API key is requested or needed. `--fetch-report`, the surface that sends
data, reaches the wwPDB validation service through Phenix and needs no
credential. An MCP client that drives the tools handles its own credentials.

```bash
./.venv/bin/depverdict --doctor     # what is installed, what to fix
./.venv/bin/depverdict --register   # how to connect an assistant
```

### Toolchain

Acting on the output requires a refinement and rebuilding toolchain.

| to do this | you need |
|---|---|
| inspect, check, measure density | nothing beyond Python, gemmi, numpy |
| check ligand chemistry | a local CCD (`components.cif`), from CCP4 or `scripts/get_ccd.py` |
| resolve a SMILES to a CCD code, add a ligand from a SMILES | RDKit, optional: `pip install -e '.[ligand]'` in the checkout |
| ligand stereochemistry: which stereoisomer a component is, its hand at each declared center, rebuilding an inverted center | RDKit |
| obtain a validation report with `--fetch-report` | Phenix |
| re-refine after a change | **REFMAC** |
| generate restraints for a new ligand | **AceDRG** |
| rebuild or truncate a side chain | **Coot** |
| validate between rounds locally | **MolProbity** |
| fit a ligand into density | **Coot** or `phenix.ligandfit` (outside the scope of DepVerdict) |
| solve a structure from scratch | Phaser, xia2/DIALS (outside the scope of DepVerdict) |

`depverdict --doctor` reports which of these are present, whether each can be
run and what each enables, so that a workflow does not propose a step the
machine cannot run. Phenix is located as the package uses it, through its
setup script, so an installation that is not on `PATH` is reported with its
root and version, and with what uses it.

### Platforms

| platform | as tested |
|---|---|
| Linux | the full suite, refinement included, runs on Linux, and every result reported for this release was produced there. The CI workflow (`.github/workflows/tests.yml`) runs the portable suite on Ubuntu with Python 3.11, 3.12 and 3.13 |
| Windows | the CI workflow runs the portable suite on Windows with Python 3.12, without CCP4, the Chemical Component Dictionary or RDKit; a suite needing one of them, or a POSIX facility, reports that it could not run. Refinement on Windows has not been demonstrated. CCP4's geostd copy is looked for where CCP4 9 keeps it on Windows (`Python39/Lib/site-packages`), under `Lib/site-packages`, or where CCP4's own Python reports it, the rebuilt monomer library is verified with Windows separators, and `--doctor` reports refinement only where that library is built and verified. Under WSL2, with CCP4 installed there, DepVerdict runs as on Linux |
| macOS | not tested |

The rest of this section describes how CCP4 programs are located and run.

The package is pure Python and uses `pathlib`, `shutil.which` and the
platform's own path separator. A POSIX shell is needed only to source CCP4's
setup script (below). Installation locations
for CCP4 and for the Chemical Component Dictionary are searched per
platform, and `$CCP4`, `$CLIBD_MON` and `$DEPVERDICT_CCD` take precedence over
any conventional location. [Scope and validation](#scope-and-validation)
states which platforms the tests run on.

The CCP4 operations need the suite's environment, on every platform.
`refmac5` fails with `Cannot open environ.def` and `acedrg` with
`KeyError 'CBIN'` when `$CCP4` and `$CINCL` are unset, and neither message
names the cause. CCP4 programs are therefore run through the suite's own
setup. Locating the executable is possible everywhere: the resolver searches
the installation root and `bin`, and tries `.exe`, `.bat` and `.cmd` as well
as the bare name. Three states follow. `--doctor` reports which one holds,
and whether each program can be run and not only whether it is present.

1. **A POSIX setup script is present.** DepVerdict enters the suite itself, by
   sourcing `ccp4.setup-sh` in a subshell, and runs the program inside it.
   This covers Linux, macOS, and Windows under WSL. `can_run_ccp4_programs`
   is `true` and each run records `how: subshell`.
2. **The environment is already entered**, meaning `$CCP4` and `$CINCL` are
   both set, as the suite's own setup leaves them. DepVerdict adds no setup
   step and runs the program directly. This route is independent of
   platform and is the only route on native Windows, where refinement has not
   been demonstrated: call `ccp4.setup.bat` in
   the console, then run DepVerdict in that same console.
   `can_run_ccp4_programs` is `true` and each run records `how: direct`.
3. **An installation is present and its environment is not.** On Windows
   this is a suite whose only setup script is `ccp4.setup.bat`, which no
   POSIX shell can source. Refinement, restraint generation and local
   validation are refused with that explanation, and every check that reads
   files runs normally.

The third state is reported as a state of its own, distinct from a working
installation and from no installation. `--doctor` names the batch file it
found and the platform, lists the operations that are unavailable, and marks
each affected capability `installed, and the suite cannot be entered here`,
so a program that is present is not reported as missing. Entering the
suite's environment first moves a Windows host from the third state to the
second. DepVerdict does not translate a batch environment into a POSIX one.

### Scripts

`scripts/get_ccd.py` fetches the Chemical Component Dictionary and runs on
any platform. `scripts/get_ccd.sh` is the same operation for a POSIX shell;
it runs the copy the package carries, `depverdict/data/get_ccd.sh`, which is
what an installed package offers.
The remaining scripts under `scripts/` are development gates and are POSIX
only.

## Use

```bash
# the essentials
./.venv/bin/depverdict model.cif --sf data.mtz

# supplying notes enables the cross-file checks
./.venv/bin/depverdict model.cif --sf data.mtz \
    --notes methods.md deposition_remarks.md

./.venv/bin/depverdict model.cif --verbose   # list passing checks too
./.venv/bin/depverdict model.cif --json      # machine-readable
```

Exit status is 1 if anything blocks deposition, so the command can gate a
workflow. `--strict` also fails on warnings.

### Three ways to run it

**1. On its own.** No assistant and no configuration.

```bash
./.venv/bin/depverdict model.cif --sf data.mtz
```

**2. With an assistant that is already available.** No configuration and no
credentials.

```bash
./.venv/bin/depverdict --brief model.cif --sf data.mtz
```

This prints the rule set and the current state of the files, ready to paste
into any assistant.

**3. As an MCP server**, so that the assistant runs the checks itself.

```bash
claude mcp add depverdict -- /abs/path/.venv/bin/python /abs/path/depverdict/server.py
```

The 47 tools are `end_to_end`, `fetch_validation_report`, `what_would_be_sent`, `check_deposition`, `restrain_from_report`, `apply_unsupported`, `advise_unsupported`, `advise_ligand_geometry`, `check_deposition_json`, `inspect_model`, `toolchain`, `diagnose_flags`, `triage_report`, `fix_geometry`, `real_space_fit`, `rotamers`, `fix_rotamers`, `read_validation_report`, `ncs_consensus`, `check_ligands`, `ligand_identity`, `diagnose_tls`, `ligand_density`, `ligand_restraints`, `identify_components`, `compare_reports`, `fix_ligands`, `diagnose_hand`, `relabel_space_group`, `carry_free_set`, `read_unmerged`, `repair_tls`, `paired_refinement`, `refine`, `review_waters`, `instructions`, `orchestration_brief`, `archive_geometry`, `declared_standards`, `check_delivery`, `build_package`, `drop_zero_occupancy`, `retarget_dictionary`, `improve`, `what_do_i_need`, `omit_site`
and `verify_files`.
`tests/test_transport_parity.py` compares this inventory against the
command line's actions, so a capability present on one transport and absent
from the other fails the test. A capability that is deliberately on one
transport only is declared there with a reason.

The assistant proposes and explains, and the deterministic checks decide. An
assistant reads validation reports, correlates facts across files and
assembles metadata quickly. Its judgement is fallible, so it is not what
accepts a change.

### Tutorial on generated fixtures

No experimental data is needed. `tests/make_synthetic.py` builds a complete
package from an invented sequence and cell: a model, its reflections, map
coefficients, the construct sequence, the methods notes and a sample
validation report.

```bash
./.venv/bin/python tests/make_synthetic.py /tmp/depverdict-tutorial
```

```
wrote /tmp/depverdict-tutorial/synthetic.cif (26074 bytes),
synthetic_reference.fasta, sample_validation.xml,
synthetic.mtz (27192 reflections), synthetic_maps.mtz (14120 reflections),
synthetic_notes.md
```

**Step 1, the deposition check.** The whole package is supplied, so every
check that has an input receives one.

```bash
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

(16 of 40 checks reported nothing to act on; use --verbose to list them)
```

Exit status `0`. The deposition check reads only: nothing is written and no
output directory is involved.

The two lines answer separate questions. `READY` concerns the file and its
annotation. The `MODEL` line concerns the structure, and on this fixture it
states that no check able to object to the structure itself produced a
verdict.

Without `--maps` the same command prints:

```
VERDICT: INCOMPLETE  (1 of 40 checks COULD NOT RUN)
    density.unsupported_atoms
        needs map coefficients; none were supplied to this run, so no atom
        was compared against the experimental density
```

Exit status `3`. This status reports coverage: the checks that ran found
nothing, one check could not run, and the report makes no statement about
what that check covers.

**Step 2, the local decision loop**, which transfers nothing. `--out-dir`
must be a new directory outside every input's tree. The driver refuses any
other, so that a run cannot overwrite what it was given. A PDB-format model
is converted to mmCIF inside `--out-dir` before the first cycle, as the
end-to-end chain converts it, because every edit is a row edit to
`_atom_site`; where the converter (CCP4's `pdb_extract`) cannot run, the run
is refused before anything is written and exits `2`; in `--end-to-end` the
same refusal is the round's record (`execution` `not started`, nothing
judged). `--ligand-name` and
`--ligand-identity` are read by `--identify` and `--end-to-end` only and are
refused here: run `--identify` with them and `--out-dir`, then `--improve`
on the copy it writes.

```bash
./.venv/bin/depverdict /tmp/depverdict-tutorial/synthetic.cif --improve \
    --sf   /tmp/depverdict-tutorial/synthetic.mtz \
    --maps /tmp/depverdict-tutorial/synthetic_maps.mtz \
    --out-dir /tmp/depverdict-tutorial-run
```

```
stopped: not_judged
  the primary criteria were not compared, so nothing was established about
  this cycle and the model was not kept: these criteria were required and
  were not compared, so nothing was established about this cycle:
  total_validation_outliers
  execution       : unjudged
    the loop stopped on 'not_judged', which carries its own registered
    interpretation
  cycles run      : 1
  cycles accepted : 0
  model changed   : False
  model_out: /tmp/depverdict-tutorial/synthetic.cif
  readable_log: /tmp/depverdict-tutorial-run/DECISION_LOG.md
  decision_log: /tmp/depverdict-tutorial-run/decision_log.jsonl
  questions for the depositor (1), each set out in full in DECISION_LOG.md:
    - Do ordered waters belong at these unmodelled peaks?
```

Exit status `3`, and the stop reason is `not_judged`: the run stopped on a
cycle nothing could judge, which is the status the end-to-end route gives the
same stop. The block above is the
output on a machine with CCP4, where the loop runs REFMAC. On this fixture
the policy proposes one whole-model refinement, `refine.refmac`. A cycle is
kept only when every required criterion was compared.
`total_validation_outliers`, one of the criteria that decide a refinement, is
not compared on this fixture, so the cycle is recorded as `NOT_JUDGED` and the
model is not kept. `model_out` is the input path, because no cycle was
accepted and the current model did not advance.

**How a run ends, and what its exit status means.** `--improve` and
`--end-to-end` read a run's stop reason and its execution state from one
table, so the same run exits the same way on both: `0` for a completed run,
`3` for a run that stopped before a verdict of its own or that nothing
judged, and `2` for a run that could not complete. The package's own policy
proposing nothing further is the stop `routes_exhausted`, a completed run,
whatever the last cycle's outcome was; `caller_stopped` is kept for a caller
that decides for itself.

**A refusal names how far its reason reaches, and the loop acts on that.**
An operation refused at one site for a property of the site (a declared
metal, disulfide or covalent link in a zone, an engine that runs elsewhere
and failed on this zone's input) is `DECLINED_AT_SITE`, listed under
`sites_declined`, and the run continues. An operation refused for a reason
that holds anywhere in the model is `ROUTE_CLOSED` and is not proposed again
in that run (`routes_closed`). A refusal of the run's map refreshes the maps
once; a second one closes every operation that reads the map. A tool the
whole loop needs (CCP4, REFMAC, MolProbity, the monomer library, the zone
engine) that is absent or fails on a known-good input built in memory, or a
full disk or refused permission, stops the run on `environment_failed`,
exit status `2`; a tool only one route needs (Phenix, AceDRG, refmacat,
the Chemical Component Dictionary) closes that route. A raise that names no scope closes
that operation, the run continues, and the cycle is listed under
`operations_failed`; a run carrying one has execution
`completed_with_failures` and exit status `3`, so it is not counted as a
completed run.

All written output is inside `--out-dir`: `DECISION_LOG.md`,
`decision_log.jsonl`, `cycle_registration.json` and `run_record.json`, one
`state_<timestamp>_<n>/` directory for each state the loop measured, holding
that measurement's `refmac_keywords.txt`, `refmac.log`, `refined.mmcif`,
`refined.mtz` and `refined.pdb`, and one `iteration_<n>/` directory for each
cycle, holding the operation's output and the recorded state before and
after it.

A row is appended to `decision_log.jsonl` for each cycle that runs. A run in
which no cycle runs writes no such file, and the program reports it as not
written, with that reason. `DECISION_LOG.md` is rendered in both cases.

**A custom restraint dictionary is passed with `--libin`.** `--refine`,
`--improve` and `--end-to-end` accept it, and the loop supplies it to every
operation that declares it. Without one, refinement uses the CCP4 monomer
library, with the 20 standard amino acids aligned to Engh and Huber as
described under [Refinement and water triage](#refinement-and-water-triage). The deposition check reports `ligand.component_known` and
`ligand.restraint_coverage`, so a component that lacks restraints is named
before any coordinate is written. Record the dictionary's identity beside
any result that depends on it.

**A component the monomer library lacks is given a generated dictionary.**
Where a run of the loop has reflections, it lists the non-polymer
components the CCP4 monomer library lacks and the run's own dictionary does
not define, generates a dictionary for each from the CCD with AceDRG
(`ligand.restraints.generate_missing`), caches it under
`generated_dictionaries/` in the run directory, and merges it with the
run's own into the one file every refinement and state measurement reads.
The run record names each under `restraint_dictionaries_generated`, with
its source, the CCD copy it was built from (path, digest and newest
revision), that component's revision date and AceDRG's version: a
generated dictionary is derived input, as current as that copy and that
build. A component AceDRG cannot make a dictionary for is listed there as
could-not-run with the reason, and the refinement declines it as it would
without this step; so is one whose dictionary is not used: its atom names
differ from the CCD's, AceDRG's own log classifier reads DEFECT or NO_LOG,
it defines more than one atom and no bond, or a copy of the component in
the model carries a heavy atom it does not define. A component the library
holds under a reserved file name (`<CODE>_<CODE>.cif`, as for AUX, COM,
CON, LPT and PRN) is found there and not generated. A declared link
between a polymer residue and a component given a generated dictionary is
described by the package's link route, AceDRG in link mode reading that
dictionary, as for a component the run's own dictionary defines.

**The cycle budget is recorded and can be set.** `--max-cycles N` sets it
for the local loop, which is what `--improve` runs and what `--end-to-end`
runs between its two reports. The budget counts the cycles that write a
model that is kept: a cycle declined on evidence, one that wrote nothing,
and a write the judge rolled back do not spend it.
The shipped default is `20` cycles that write a model that is kept, and
no run executes more than `4` times its budget in cycles of any kind, the factor
`CYCLE_CEILING_FACTOR` in `depverdict/refine/cycle.py`. Every run writes both
budgets to `cycle_registration.json`, as `max_cycles` for the registered
default and `max_cycles_for_this_run` for what this run used, so a study
arm's budget is read from the record:

```bash
./.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); \
print(d['max_cycles_for_this_run'], 'of a registered', d['max_cycles'])" \
    /tmp/depverdict-tutorial-run/cycle_registration.json
```

`--max-cycles 0` is a zero-cycle arm: the loop stops before the first cycle
and the stop reason is `budget`. A negative value is refused at the command
line, because a run under a budget of `-1` cannot be matched to any arm. On
the `end_to_end` tool the same parameter takes `-1` for the registered
default, so a caller asking for zero gets zero. On the `improve` tool `0`
selects the registered default. The budget bounds the cycles that write a
model that is kept and not the effort a run spends: two arms registered with one budget
can run between that many cycles and the ceiling above. Comparing arms at
equal effort therefore means comparing the cycles each arm ran,
`cycles_run` in its run record, as well as the budget in its registration.

**The bar on R-free against the run's input can be set.** Every cycle the
loop keeps, whatever the operation, may raise the R-free of the run's input
(or of the model named by `--compare-to`) by at most this bar, where the
package's own REFMAC measures both models. Where either R-free is not
measured the comparison is not made, which is not a pass. The default is
`0.0005`
(`R_FREE_AGAINST_INPUT_MAX_RISE` in `depverdict/refine/cycle.py`).
`--r-free-max-rise VALUE` sets it for `--improve` and `--end-to-end`, and
the `improve` and `end_to_end` tools take it as `r_free_max_rise`. A value
from `0` to `0.0020`, the tolerance within which the program's own
comparison of two archive reports treats an R-free change as noise
(`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`), is accepted at no more than
four decimals, the precision the rise is compared at. Anything else is
refused before anything runs, and nothing is written. `0` allows no rise.
Given to any other action the option is refused, because it would have no
effect there.

```bash
./.venv/bin/depverdict model.cif --sf data.mtz --maps maps.mtz \
    --validation-report report.xml --improve --out-dir run_relaxed \
    --r-free-max-rise 0.0015
```

When it may be relaxed:

| situation | bar |
|---|---|
| a well refined model, or a run to be compared with runs at the default | the default, `0.0005` |
| a poorly refined model, where useful corrections may each cost a little R-free | up to `0.0020` |

For a poorly refined model the bar may be relaxed, up to `0.0020`. That is
the tolerance within which the program's own comparison of two archive
reports treats an R-free change as noise
(`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`). A relaxed bar therefore keeps
no rise, as measured here, that this comparison would count as a change,
and it can keep more cycles. Its cost is the archive's own recalculation,
which uses its own program run: rises measured here at `+0.0003` to
`+0.0016` have been reported by the archive at `+0.0023` to `+0.0026`,
past the comparison's tolerance.

The bar is measured against the run's input, not against the cycle's
input. Once a whole-model refinement is kept and lowers R-free, later
cycles sit below the input's R-free, so the bar rarely decides a later
cycle. Near the bar a decision may not repeat: repeat runs of one input
have kept a cycle at the bar in one run and rolled the same cycle back in
another. The archive recalculates R-free on the same free reflections the
loop uses to keep or refuse a change, so its value is an external
cross-check of the loop's choices and not a blind test.

The bar is recorded wherever a decision rests on it. The run record
carries it under `r_free_max_rise`, with the default, the most allowed and
whether the run's value differs from the default. `cycle_registration.json`
registers the criteria at that bar, every row of `decision_log.jsonl`
carries it, and each verdict's `r_free_against_input_bar` names the bar it
applied. Where it differs from the default, the command's summary, the
tool's reply and `DECISION_LOG.md` state it. A run directory registered
under one bar is refused when a run under another is started in it.

**A reflection file that names two test sets stops the run.** A
structure-factor mmCIF can state its test set twice: `_refln.status` marks a
test reflection `f`, and the free-flag column (`_refln.pdbx_r_free_flag`)
carries a value per reflection. Where the two name different test sets over
the reflections with a measured amplitude or intensity, `--improve` and
`--end-to-end` stop before anything is written or sent. The message gives
the size of each set and, where the model's header reports how many free
reflections its refinement held out, that number and which set it equals. It
informs the choice and makes none. `--free-set status` holds out the
reflections the status column marks `f`. `--free-set flag` holds out the test
set the free-flag column names on its own, the less frequent of its two
values. A missing flag is not a disagreement, because it names no set: a
measured reflection marked `f` without a flag is held out whatever the
choice, any other measured reflection without one is in the working set, and
the run's record counts them. The
`improve` and `end_to_end` tools take the same choice as `free_set`. Where
the free-flag column names no test set of its own, only `status` can be
used, and the message says so. A file whose two columns agree is read
exactly as without the option, and given to any other action the option is
refused. The run record carries the choice under `free_set` with both
sizes, every row of `decision_log.jsonl` carries it, and the summary, the
tool's reply and `DECISION_LOG.md` state it. The other commands that read
the test set of such a file take no choice and refuse it with the same
message: `--refine`, `--paired-refinement`, `--diagnose-hand`,
`--carry-free-set` given it as the flag source, and `--diagnose-tls` where
it refines.

#### A report paired with the wrong model

`sample_validation.xml` describes a different model by design. It names
`LEU` at `A/10` and `ALA` at `A/11`, while the generated model carries `SER`
and `ASP` at those positions. The triage refuses the pair:

```bash
./.venv/bin/depverdict /tmp/depverdict-tutorial/synthetic.cif --triage \
    --validation-report /tmp/depverdict-tutorial/sample_validation.xml
```

```
depverdict: ValueError: no flag in .../sample_validation.xml names a residue
this model carries under the name the report gives it, so the report does not
describe this model (.../synthetic.cif). No triage was produced. 2 flagged
position(s) name a different residue and 0 are absent from the model, of 2
flagged. A/10: report says LEU, model has SER; A/10: report says LEU, model
has SER.
```

Exit status `2`, and no triage. A report paired with the wrong model would
attach every residue verdict to the wrong residue, and a session identifier
does not identify a model, so the pairing is tested against the coordinates.

The counts in the message are over flags and not over positions, so `A/10`
is listed twice: it carries an RSRZ flag and a Ramachandran flag, and the
comparison receives one row per flag. One position disagrees here, not two.
`A/11` does not appear, because the report raises no flag against it, so its
`ALA` is never compared with the model's `ASP`. The refusal reports on the
flags it was given and is not a survey of the model.

The decision loop refuses the same pair before it starts, on every route.
It compares every residue row the report carries, not only the flagged
ones, so both positions disagree there:

```bash
./.venv/bin/depverdict /tmp/depverdict-tutorial/synthetic.cif --improve \
    --sf /tmp/depverdict-tutorial/synthetic.mtz \
    --validation-report /tmp/depverdict-tutorial/sample_validation.xml \
    --out-dir /tmp/depverdict-tutorial-wrong-report
```

```
depverdict: the run could not be performed: the validation report
.../sample_validation.xml does not describe the model this run starts from
(.../synthetic.cif): 2 of 2 residue row(s) name a different residue than the
model carries at that position (A/10: report says LEU, model has SER; A/11:
report says ALA, model has ASP), and 0 agree. No row of the report was read,
nothing was run and no directory was created. Supply the report generated from
these coordinates.
```

Exit status `2`, and no output directory is created. A row naming a residue
the model does not carry at all, such as a water removed after the report
was made, is counted and does not refuse. A report none of whose rows is at
a position the model carries is refused, as the triage refuses it.

To run the triage on real inputs, supply the report that was computed from
the model being checked. `tests/test_report_matches_model.py` holds the
controls for both directions, including that a matching report is accepted.

#### Which reflection file each route takes

| route | MTZ | reflection mmCIF |
|---|---|---|
| the deposition checks, `--sf` | read | read |
| the local refinement route, `--improve` and `--refine` | read | read, converted to an MTZ inside `--out-dir` |
| the wwPDB validation service, `--fetch-report` and `--end-to-end` | refused | required |

The service takes mmCIF for the model and for the reflections. An MTZ is
refused with `structure factors must be mmCIF for this service`, and the
input check runs before anything is staged or sent, so a fetch with an MTZ
transfers nothing. Convert it, or omit it, in which case the report carries
no data-related metrics. The fixtures above ship an MTZ, so the tutorial
uses the two local routes.

### Answering a validation report

```bash
# place every flag the reader returns, with the density as evidence
./.venv/bin/depverdict model.cif --triage \
    --validation-report report.pdf --maps maps.mtz

# what the covalent geometry needs, and what each operation would do
./.venv/bin/depverdict model.cif --geometry

# take the targets from the report instead of the restraint library
./.venv/bin/depverdict model.cif --geometry --targets-from-report \
    --validation-report report.pdf

# apply them, into a directory that is never an input
./.venv/bin/depverdict model.cif --geometry --fix-geometry --out-dir fixed/
```

**The output names the list that selected the targets.** The restraint
library decides what is an outlier by its own standard deviations, which are
tighter than the archive's. The report decides by what the archive flagged.
The two lists differ, so a bond can be an outlier against one and not the
other, and a result is reproducible only with its source stated. With
`--targets-from-report` the library supplies only the value to move toward.

**Two things a report row does not supply are counted.** A row names no
alternate conformation, so a residue modeled in more than one is skipped
and counted, and no conformer is targeted that the row does not name. A
planarity row names a group and not atoms, so it becomes a whole-component
idealization, a larger move than the row describes. Converted and skipped
rows sum to the rows read.

**Each flag class is addressed by the operations registered for it.** Bond,
angle and planarity flags are addressed by the rigid geometry operations. A
non-rotameric side chain is addressed by the rotamer operation: `--rotamers`
reports the decision for each flagged torsion and `--fix-rotamers` applies it.
The operation abstains more often than it acts. A torsion is moved only where
a strict majority of the copies of that molecule hold one conformation the
evaluator accepts, that conformation's side-chain density beats the flagged
copy's, and the flagged copy is itself unsupported by the map. An RSRZ flag is
addressed by a real-space refit of the side chain: `--real-space` reports it
and `--fix-real-space` applies it, moving a side chain only where rotating its
torsions gains at least `--min-gain` sigma on its weakest atom and the
MolProbity gate accepts the result. A clash is addressed by an Asn, Gln or His
flip and, in the decision loop, by `geometry.declash`. A flag that meets none
of an operation's conditions is reported with the condition it failed.
Ramachandran and chirality flags have no operation in the triage and are
reported as such, with their counts and the evidence available. Inside the
decision loop a chirality flag is corrected: a standard residue whose CA reads
the D hand by `protein.fix_ca_hand`, and a ligand center at the opposite hand
to its declared component by `ligand.rebuild_hand`. A ligand's placement is
searched on the atoms the inversion leaves in place and, where the component
has a ring system carrying no inverted center, on that ring with every other
atom placed, a covalently linked atom included with its bond to the partner
kept within 0.25 A of the link's ideal. Each correction refines the result
locally, the corrected residue or ligand and the residues in contact with it
free and the coordinates of the rest held (`refine.local.neighbourhood`). That
refinement refines coordinates only: every atom's isotropic residual B, its
occupancy and the TLS tensors are held, and the refinement program's own log
(one overall B, no TLS cycle, the restraint count) and the written model are
checked to show it. In a TLS model a moved atom's written B follows the
group's contribution to its new position, as the TLS model defines it. The
overall scale and bulk solvent still refine, and the free neighborhood's
coordinates move. The same refinement without the correction, the paired
twin, runs beside it, and the judge measures both written models with its own
instruments (criteria version 10). A correction is kept when the model agrees
with the declared component; against its twin, R-free is not worse beyond the
interval for that pair and clashscore is not higher by more than the rule's
bar (`refine.cycle.DECLARED_COMPOSITION_CLASHSCORE_BAR`); R-free is no more than
the bar every operation meets above the run's input, where both were
measured (`refine.cycle.R_FREE_AGAINST_INPUT_MAX_RISE`); and the clash
contacts in MolProbity's own contact list (overlap at least
`refine.cycle.LOCAL_CONTACT_OVERLAP_A`, the clashscore's definition) that
involve at least one atom the correction moved, as its record names them,
number at most `refine.cycle.LOCAL_CONTACT_BAR` more; and the twin against
the cycle's input meets the same two bars. A twin that could not be measured,
or a contact list that could not be read, leaves the cycle not judged, and a
deciding difference within `refine.cycle.AT_THE_BAR_CLASHSCORE` of a
clashscore bar or `refine.cycle.AT_THE_BAR_R_FREE` of an R-free bar, or of
exactly `refine.cycle.LOCAL_CONTACT_BAR` contacts at the moved atoms, is
labeled AT_THE_BAR in the record and the decision log. The paired interval
reads the observed amplitude under the label the refinement program carried
it through, which on reflections from the archive's structure-factor mmCIF
is `FP`, and its free set is the class with the free-flag value the
refinement program used, read from its log (REFMAC switches from 0 to 1
where the class 0 holds most reflections). Where a pair's R-free was
measured on both models and a calculated-amplitude definition was compared
with the program's printed R-free and none reproduced it, the R-free bar
for that pair is the package's declared R-free tolerance
(`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`), and the row, its reason, the
twin's record, the decision log and any depositor question that quotes
the reason label it as the fallback. An exception inside the interval
computation leaves the cycle not judged, with the exception named, and a
pair with no map coefficients, or no definition that could be compared,
has no bar.
The atoms the
correction moved are the ones its record names under `moved_atoms`: the
atoms the operation itself wrote at a new position, with their hydrogens.
An atom of the residue or component that only the cycle's local refinement
moves afterwards is not in that set, on either model, and the refined omit
reading, which reads every placed atom, can therefore name more atoms than
the count. Once a run has kept a hand correction and none is left to
propose, the loop proposes the whole-model refinement (`refine.refmac`, B
factors and TLS as that refinement treats them, every ligand held in place)
once more, judged as a refinement, where its own conditions hold on the
model as it then stands. Where that cycle is rolled back or not proposed, or
a correction is kept after it, a corrected atom keeps the B it had at the
wrong hand unless a later kept operation refines B. The
density reported is the refined omit reading at each corrected atom's original
and corrected position, with its definition in the decision log, and it does
not decide. A residue declared D is never corrected, and a site in alternate
conformations, or one whose correction would break a declared bond to another
residue, is left undecided for the depositor. A residue whose CA still reads
the D hand at the end of a run is put to the depositor as a question, and so
is a ligand whose hand still differs from its declared component, each naming
every attempt the loop made with its outcome, the judge's reason, the contacts
it added against its twin in MolProbity's own list, the clash contacts at the
atoms it moved on the corrected model and on the twin, and the refined omit
reading per atom. A kept correction whose corrected atoms read lower, on
average, on the refined omit map than the atoms it replaced, whose model
carries more contacts in that list than its twin, or which carries more
clash contacts at the atoms it moved than its twin, is put to the depositor
as well, with every per-atom reading, every added contact, the two counts at
the moved atoms and every contact counted there on both models.

### The end-to-end chain

`--end-to-end` compares the wwPDB report for the input with the report for
the model the local loop produced.

**The comparison carries a state as well as a direction.** The two reports are
`comparable`, `not_comparable` where a comparability field such as the
resolution moved past its declared tolerance, or `unestablished` where a
report does not carry that field or carries a value outside its declared
domain. An absent field is therefore not read as evidence that the two reports
describe the same experiment. A metric value outside its physical range (a
negative R factor, an R factor above 1, or a percentage outside 0 to 100) is
named and refused. This range check guards against malformed input. A verdict
that a comparability or domain state reduced is marked as downgraded, with the
stronger claim that was available and the reason it was not made.

**Which map describes each judged model is declared.** A request to the
validation service carries the model and the structure factors only, never
a map. `--maps-policy stage_specific` (the default) pairs each judged model
with a map of that model for the local decisions; `--maps-policy
common_reference` uses one supplied map for both as a declared fixed
reference. `maps_local` in the result records which map described each
model; `maps_sent` records what the requests carried, which is no map.

## What it checks

| family | examples |
|---|---|
| `format` | split mmCIF categories, `_entry.id`, parse failures, TLS groups stated without anisotropic displacement parameters |
| `entity` | chains grouped into one entity, SEQRES present and describing the construct, uncleaved tags |
| `metadata` | source organism, expression host, crystallization conditions, wavelength, beamline, detector, temperature; ions with no source in the experiment |
| `data` | cell and symmetry agreement between model and reflections, resolution, free-set presence and size |
| `numbers` | R-free above R-work, plausible gap, values consistent with resolution, atom counts matching, validation reports older than the model |
| `consistency` | wavelength, resolution and R-factors agreeing between the model and the accompanying text; ligand provenance agreeing across files |
| `ligand` | placeholder and unknown component codes, obsolete codes, atom names and elements against the CCD, `_chem_comp` and non-polymer entity declaration, covalent links the coordinates imply and `_struct_conn` does not state, occupancy, restraint coverage, inverted stereocenters |
| `density` | modeled atoms the supplied map does not support, reported per atom |
| `geometry` | pairs of non-bonded atoms closer than the distance at which the wwPDB validation report records a contact |

## Scope and validation

**Scope.** DepVerdict starts from a refined model. Phasing and model building
are outside it. Ligand pose search is outside it: no operation searches for
the position that matches the density, and Coot or `phenix.ligandfit`
perform that search. Acceptance of a deposition is decided by the archive.
An outcome assigned to a flag is a measurement-based placement, and the
scientific decision for a residue remains the crystallographer's.

**Requirements.** Python 3.11 or later, gemmi and numpy. The ligand
chemistry requires a local Chemical Component Dictionary. Refinement,
restraint generation and local validation require CCP4 with its environment
entered. `--fetch-report` and `--end-to-end` require Phenix and mmCIF
inputs. Resolving a SMILES to a code requires RDKit.

**Platforms.** The continuous-integration workflow runs the portable suite,
which needs neither CCP4 nor a Chemical Component Dictionary, on Linux with
Python 3.11, 3.12 and 3.13 and on Windows with Python 3.12. The full test
gate, which includes the CCP4 operations
and the dictionary-dependent ligand suites, runs on Linux. macOS is not
exercised, and running the CCP4 suite on Windows or macOS is not exercised.
REFMAC has been reported reachable through an entered environment on a
Windows host. What DepVerdict reports for each installation state is tested
by planting an installation that carries only a batch setup script, with
the same tree carrying a POSIX script as the opposite arm:
`tests/test_ccp4_platform.py` passes 12 of 12 controls and reports 1 as not
exercised, because the no-installation state cannot be produced on a
machine with CCP4 in a conventional location. The already-entered state has
no planted arm of its own.

**Deposition checks.** The package registers 40 checks over 9 families.
The released-entry cohort is narrower: 26 checks were invoked on it and 22
could run on at least one entry. The `ligand` family is excluded there,
because it needs a local Chemical Component Dictionary, and is measured
separately. Across 200 released entries 47 blocker findings were raised,
from 3 checks: `data.structure_factors_supplied` on 26, `data.free_set` on
16 and `format.tls_needs_anisou` on 5. The first two concern the
experimental data and the third is a format check. The scan was not capped.
A data blocker on a released entry is not automatically a false alarm, and
none of the 47 has been adjudicated, so no false-alarm rate is reported. The
figures are read from `bench/false_positives.json`.
`scripts/check_cohort_figures.py` compares this paragraph with that record
and requires every check that emitted a blocker to be named in it.

`ligand.declared_link` needs no dictionary and was run over the same 200
entries on its own: it raised 0 blocker findings and 2 warnings. Both
warnings are disulfides the archive declares beyond bonding distance, which
the check reports as stretched rather than as a record naming the wrong
atom. The figures are read from `bench/declared_link_cohort.json`, written
by `bench/measure_declared_link_cohort.py`.

Of the 40 registered checks, 40 are constrained by a control that fails when
the check is disabled, and 0 are not.
The figure measures coverage and not correctness: a control that notices a
check was removed does not show that the check computes the right result.
It can err in both directions. It overcounts where a suite exits with a
failure for a reason unrelated to the mutation, which is recorded as a
detection. It undercounts where a suite cannot see the mutation: a suite
whose assertions run in a child interpreter that imports the installed
package rather than the mutated copy, or a suite that reports a failing
assertion as not run. Exit statuses 2 and 3 from a script suite, and 2 to 5
from a pytest suite, are recorded as could-not-run and never as a
detection. `tests/test_suites_can_fail.py` refuses a suite that reports a
failure as not run, and names the suites whose children import the
installed package. The scan covers the whole registry, and
`tests/test_mutation_coverage_record.py` compares the record with the
registry, with the current suite set and with a digest of every file the
scan reads, so that a check, a suite or any other input changed since the
scan is reported. Two controls guard the scan's premise that a
failing suite detected the mutation: a suite credited with detecting every
check withholds the figure, because no single control constrains every check
of a registry whose families do not overlap, and the baseline is re-run at
the end, so that a suite which passed at the start and failed later has its
detections discarded.

**Cross-file checks.** The cohort is assembled from archive coordinate and
reflection files, which carry no accompanying notes, so both
text-consistency checks are recorded as NOT RUN on all 200 entries and have
no rate in that record: `consistency.ligand_provenance` and
`consistency.numbers_across_files`. They have been exercised on one
deposition, which shows that the comparison detects a disagreement and
gives no rate. `CASE_SERIES.md` is the procedure for adding independently
prepared packages, `bench/run_case.py` processes one into a case record and
`bench/summarise_cases.py` reports the series. The selection rule and the
criteria are fixed before a package is processed, a person adjudicates each
finding afterwards, and a rate is reported only over adjudicated findings.
Case records are not committed, because they hold findings on packages that
are unpublished until their structures are released.

A cross-file check counts as run only when a supplied document names a
quantity or component it reads, so coverage is measured on what was
compared. Accompanying text is read as plain text or Markdown. A Word,
OpenDocument, PDF or RTF file is named and refused.

**Density diagnosis.** Each atom is compared against the same map's own
empty space. The thresholds are validated in aggregate and not per decision,
and the cut-off for an absent atom is a chosen value, so each recommendation
is to be checked against the map by a person. The diagnosis reads only.

**Answering a validation report.** Placing a flag is deterministic, and each
outcome is reached from a measurement. `tests/test_triage.py` holds the
placement and `tests/test_report_targets.py` the target selection. The
geometry operations are rigid and preserve every bond length inside the
fragment they move. Each is accepted only if the restraint it targeted is
satisfied, no restraint that was satisfied is pushed outside tolerance, and
no atom it moved gains a clash. These conditions do not measure the fit to
the data, which requires a refinement and a new validation report, so an
applied operation is reported as `applied_awaiting_verification`. The report
and the model arrive as two paths, so the residue identities are compared
and reported: the comparison can refute a pairing and cannot confirm one.

**Refinement and water triage.** `depverdict.refine` runs REFMAC into a
directory the caller names and triages ordered waters on clashes and
density. A synthetic positive control plants 12 clashing and 12 void waters
into a 1233-water entry and flags 12 of 12 in each class while condemning
0 of the 1233 real ones.

**Ligands.** Identity against the wwPDB Chemical Component Dictionary, read
from a local copy, is deterministic: atom names, elements, formal charge,
obsolete codes and declaration are compared with the standard the archive
applies. 68 controls pass in both directions.

The one ligand density verdict that is a blocker is that the ligand is
indistinguishable from empty solvent, which is a failure to distinguish and
not a demonstration that the site is empty. Its registered engineering
criterion is a false-blocker rate at or below `0.01` on real ligands left in
place.
The measurement displaces deposited ligands into a solvent channel of their
own crystal, verified empty atom by atom: it blocked 502 of 527 displaced
ligands, over 34 entries, with 394 ligands skipped by a cap of 40 per entry.
Of 543 left in place, 1 was called unsupported, a false-blocker rate of
0.0018. The weakest band that can be judged is 21-30 heavy atoms at 56 of
61. The criterion bounds how often the blocker fires on a supported ligand
in this benchmark and is not a validation of the decision. The map
coefficients are model-phased, from a refinement that included the ligand,
so the bias favors the ligand and the detection rate is a lower bound on
what an omit map would give. The absence of a density blocker is not
evidence that a ligand is supported.

**NCS consensus.** `ncs_consensus` is not validated as a predictor. A
held-out benchmark on 96 entries found no support for it against that
benchmark's endpoint, whether PDB-REDO left a residue unchanged. That
endpoint is a proxy and not a verified label of structural correctness, so
the result bounds the tool against that comparison only. The evidence status
is attached to every result.

## Data handling

- **One surface sends, and it is refused by default.** `--fetch-report`
  and `--end-to-end` transfer the model, and the structure factors when
  supplied, to the wwPDB validation service. Both raise unless
  `--i-am-sending-this-to-wwpdb` is also passed, so the transfer cannot
  happen through an omitted argument, and `--what-would-be-sent` lists every
  file that would go without opening a connection. A control asserts that
  the refusal fires, that the refused path opens no socket, and that passing
  the argument as `False` refuses too.
- **Every other part of the package is local.** There is no telemetry, no
  lookup of a code or a sequence against a remote service, and no upload on
  any path the caller did not name. No other part of the package contains
  network code. The reference data is a local copy. There is no address to
  configure and no credential to store. An unpublished structure, its target
  and its stage of completion stay on the machine.
- **A report obtained by hand is the same artefact.** Supply a report
  obtained through the standalone service and the package behaves
  identically. The fetcher saves the manual round trip.
- **The statement covers this package's own processing.** A hosted assistant
  driving the tools over MCP receives their output, so whatever a tool
  returns reaches that provider, and the transport belongs to the MCP
  client. Submitting a model to the wwPDB validation service is an upload,
  whether `--fetch-report` performs it or the user does in a separate step.
  The returned report is then a file on the local disk, and no other surface
  sends it anywhere.
- **Inputs are not modified.** Inputs are registered and re-digested after
  every run, and the report states whether they are intact. Writing inside
  an input's directory tree raises.
- **Test fixtures are synthetic**, generated by `tests/make_synthetic.py`
  from an invented sequence and cell. No experimental data is shipped or
  required.

### Usage reports (optional)

```bash
depverdict model.cif --sf data.mtz --report
```

This writes a local file and prints "NOTHING HAS BEEN SENT". The file
contains check names and severities only: no file names, paths, sequences,
coordinates, cell, resolution or ligand identities. It can be read and then
attached to an issue. `--report full` adds the finding text, which can name
residues and components, and prints a warning to read it before sharing.

A group that maintains a copy can collect the reports its users choose to
send in a directory and run:

```bash
depverdict --aggregate ~/collected-reports
```

The summary lists which checks fire most often, which block depositions,
which fire on nearly every structure (usually a sign of a false positive)
and which never fire. Reports from one structure are counted once, and a
structure reported repeatedly is flagged.

## Tests

```bash
./.venv/bin/python tests/test_suite.py
```

The suite asserts that a clean fixture raises nothing and that nine files
with deposition defects reintroduced each fire their designated check,
together with controls on the density logic, the validation report parser
and the declared network surface.

The refinement and water suites need two released PDB entries, which are not
shipped because the repository excludes coordinate files. Those suites
report NOT RUN until the data is present. One command fetches them:

```bash
./.venv/bin/python scripts/get_fixture.py          # fetch what is missing
./.venv/bin/python scripts/get_fixture.py --check  # report, download nothing
```

The entries are chosen by `tests/pick_refine_fixture.py`, whose rule admits
no quantity describing a fit, a resolution or the outcome of a refinement.
Each downloaded model is parsed and refused unless its entry identifier and
atom count match what the fixture recorded, so a truncated download or a
revised entry is rejected. `tests/test_get_fixture.py` plants a wrong atom
count, a wrong entry identifier and a truncated file and asserts each is
refused.

## Density diagnosis of flagged residues

```bash
./.venv/bin/depverdict model.cif --diagnose \
    --maps refined_maps.mtz \
    --validation-report entry_validation.xml
```

The validation report states what is flagged. A geometric flag reports the
model, and whether the data supports changing it is a separate question.
The density verdicts answer that one: they state whether there is density to
refine against before any geometry is altered.

The report can be downloaded from the wwPDB validation server or a OneDep
session and supplied as a file. `--fetch-report` also obtains one, which
transfers the model and is refused unless `--i-am-sending-this-to-wwpdb` is
passed. The artefact is identical either way. `--maps` is a
map-coefficients MTZ (FWT/PHWT and DELFWT/PHDELWT) from the refinement.

For each flagged residue the diagnosis samples every heavy atom, over the
side chain's own bonds and separately for each alternate conformation, and
reports one of:

| verdict | meaning |
|---|---|
| `backbone_not_in_density` | the main chain is below threshold at these coordinates. |
| `sidechain_absent` | CB is below threshold in every conformation present. |
| `sidechain_partly_unsupported` | named side-chain atoms are below threshold. |
| `partially_ordered` | real-space refine and re-measure. |
| `well_ordered` | if flagged, refine against density. Do not idealize geometry. |

The atom list is taken over bonds and not from a name list, so a weak atom
bounds its own branch and no other: a weak ILE CG2 says nothing about CD1,
and one weak atom of an aromatic ring leaves the rest joined through the
ring's second path. Alternate conformations are kept apart by
`(atom name, altloc)` and reported one by one, so the result does not depend
on the order of the atom records.

Every verdict carries the measurement behind it. Density at an atom's
current coordinates does not separate a misplaced atom from a disordered
one, so the recommendation is to inspect the named atoms in the map, and no
verdict instructs a deletion. Density separates atoms the data does not
place from atoms it does. It does not separate an unusual conformation that
the density supports from a modeling error in good density, so a residue
reported `well_ordered` may still be one to leave alone.

**How often a flagged residue is poorly supported** was
measured on 220 released entries with their wwPDB reports. The report is the
standard for both halves: it carries the geometry flags and the wwPDB's own
per-residue density fit. A residue counts as poorly supported when its
real-space correlation is below 0.7 or its real-space Z score is above 2.0.
The rates are over the residues of the 122 reports that supply a fit value.
The other 98 carry none, because their validation run did not include the
electron-density step, so the 122 are not a random subset of the 220.

| residues | poorly supported | n | rate |
|---|---|---|---|
| Ramachandran outliers | 536 | 1607 | **0.334** |
| rotamer outliers | 744 | 8041 | 0.093 |
| clashes | 3624 | 44261 | 0.082 |
| residues the report does not flag | 6623 | 149513 | 0.044 |

One Ramachandran outlier in three is poorly supported, seven and a half
times the rate among unflagged residues. The threshold pair is a chosen
value and moves every row together, so the comparison with the unflagged arm
is the result that does not depend on it. The aggregate over all flags is
0.085 and is dominated by clashes, which are 91% of flags.

`bench/benchmark_density_vs_geometry.py` -> `bench/density_vs_geometry.json`
and `bench/unflagged_control.json`.

## Refinement and water triage

Atoms at occupancy zero are a readiness item for the depositor, not a reason
to stop: `--end-to-end` reports them with their remedy and goes on, and the
decision loop holds them fixed, rolling back any write that moves one,
changes its occupancy or removes it. A negative occupancy or one above 1
still stops the chain before any edit.

- **`refine.refmac`** runs REFMAC against the data. MTZ column labels are
  detected by name, then by column type; map coefficients (`FWT`, `DELFWT`
  and the like) are never taken for the observed amplitude, and a file that
  states observed amplitudes only as one Friedel pair is given a mean
  amplitude, `FMEAN`, in a copy written into the output directory, with the
  method recorded. A run given a file of intensities and no observed
  amplitude (`--improve`, `--end-to-end`, the `improve` and `end_to_end`
  tools) converts them once, before anything reads them, by the
  French-Wilson procedure in CCP4's `ctruncate`, and every refinement and
  state measurement of the run reads the converted file. The run record's
  `reflections_converted` names the program, its version, the command, the
  prior it used and its twinning statements, and the checks the output
  passed: every measured intensity carries an amplitude (systematic
  absences apart), the free flag is the input's per index, and the file
  carries only H, K, L, the flag, F and SIGF.
- **REFMAC refines against the restraint targets the wwPDB report judges
  by.** Every REFMAC process reads CCP4's own monomer library with the 20
  standard amino acids aligned to Engh and Huber 2001: side-chain targets
  from CCP4's copy of geostd, each standard deviation the smaller of the two
  libraries', backbone targets unchanged, one arginine guanidinium plane. The
  library is built once into the cache directory from the installed CCP4,
  verified on every use, and passed as `CLIBD_MON`, and the program's log
  must name it. A refinement whose keywords ask for `weight AUTO` runs at
  half the matrix weight AUTO reaches on the same input (a first pass reads
  it), and `x_ray_weight` in the record carries both values. A model that
  carries hydrogens is refined with them and written with them. Atoms at
  occupancy zero are restrained where they are and written back at their
  input coordinates.
- **A refinement is kept only where nothing the archive guards got worse.**
  In the decision loop a whole-model refinement is kept where R-free, which
  a refinement must have measured on both models, does not rise past the
  cycle's interval or past the tolerance of the program's own comparison of
  archive reports, MolProbity's clashscore and rotamer outlier percentage are each
  not worse, the total of validation outliers does not rise, and a local
  count of polymer standard-geometry outliers, listed by the report's rules
  under CCP4's own cctbx, does not rise. That count shares Engh and Huber
  with the aligned library, so a fall in it is partly by construction;
  clashscore, rotamers and R-free are the independent evidence. A
  refinement whose count cannot be made is not kept and closes the route.
  The count gates the 20 standard amino acids; nucleic acid is outside it,
  and the run record says how many nucleotide residues it did not gate.
  Every cycle the loop keeps, whatever the operation, may raise the R-free
  of the run's input by at most the run's bar: by default
  `refine.cycle.R_FREE_AGAINST_INPUT_MAX_RISE`, `0.0005`, and up to
  `0.0020` where `--r-free-max-rise` sets it (when it may be relaxed is under
  [Tutorial on generated fixtures](#tutorial-on-generated-fixtures)),
  as the package's own REFMAC measures both models; where either R-free was
  not measured that bar is not applied, and the run record lists the cycle
  under `r_free_bar_not_applied_on_kept_cycles`. The loop adds water only to
  a model under-watered for its resolution: waters per polymer residue below
  a quarter of the median of the development inputs in its resolution bin,
  and data no worse than 2.8 A. There it places under a strict rule (the
  interpolated peak, a hydrogen-bond partner at 2.5 to 3.3 A, no new clash,
  no refill of a site the run emptied, and every water keeping its density
  in the map recomputed from the model carrying it), in rounds while each
  round is kept, and R-free against the run's input decides each round
  where it is measured.
  Into any other model it adds none: the unmodeled peaks of the final map
  that satisfy a water picker's bars are put to the depositor as a question,
  to be added in a refinement that refines them. A water or crystallization additive the validation report
  flags is removed only where the map recomputed without it shows its site
  empty; one with density at its site is kept and reported. A component the
  file declares the subject of investigation is never removed, and a file
  that declares none removes no additive. Output goes into a directory the
  caller names, never beside the input, and the inputs are re-hashed
  afterwards to confirm they are unchanged. R and R-free are reported with a
  reading of the free set: a rise in R-free beyond `0.001` marks the result
  as not to be taken as an improvement, a fall is reported as consistent
  with an improvement without establishing one, and a move inside `0.001` is
  reported as no evidence of an improvement. Adding parameters lowers R-work
  almost always, because the model is fitted to those reflections. R-free is
  computed on reflections withheld from the refinement, so it may fall, rise
  or stay flat. No single statistic establishes that a local change was
  correct.
- **`refine.contacts`** computes van der Waals overlap locally, so water
  triage runs before deposition and unpublished coordinates need not be
  submitted to obtain a clash list. Hydrogen bonds are excluded, and overlap
  below 0.4 Å is a close contact and not a clash, following MolProbity's
  convention.
- **`refine.waters`** judges ordered waters on clashes and density and
  returns KEEP, REVIEW or REMOVE with the evidence attached. Density is
  measured relative to the other waters in the same structure, never
  against an imported constant, and density alone never yields REMOVE. A
  serious clash with good density returns REVIEW and names the partner,
  because deleting the water clears the clash whether or not the water is
  the cause.

[Scope and validation](#scope-and-validation) gives the planted-water
control.

## Ligands

```bash
# chemistry, declaration and restraint coverage
./.venv/bin/depverdict model.cif --ligands

# with the density
./.venv/bin/depverdict model.cif --ligands --maps refined_maps.mtz

# an expected compound: resolved to a CCD code, then compared
./.venv/bin/depverdict model.cif --ligands \
    --expect-smiles 'CC(=O)Oc1ccccc1C(=O)O'
```

Exit status is 1 if anything about a ligand blocks deposition.

### Four questions

**Is it the compound its code names?** The answer is deterministic and is
checked against the standard the archive applies. The wwPDB Chemical
Component Dictionary is read from a local copy (CCP4 ships it as
`$CCP4/share/libcifpp/components.cif`, or set `$DEPVERDICT_CCD`). An atom name
absent from the CCD entry for its component is rejected by OneDep. Elements,
formal charge, codes the dictionary marks obsolete or deleted, and
placeholder codes like `UNL` are checked the same way. Metal coordination is
excluded from the comparison on both sides, because coordination cannot be
perceived from coordinates and an induced graph match treats a
reference-only bond as a mismatch. The exclusion is reported with every
result: a metal is matched on its element alone, and the comparison makes no
statement about its environment. Stereocenters are compared as a signed
chiral volume over named neighbors against the CCD's own conformer, the
quantity a refinement program restrains. R and S labels are not computed,
so the result does not depend on an implementation of the ranking rules.

**Is it supported by the experiment?** Needs `--maps`, a map-coefficients
MTZ from the refinement. The 2mFo-DFc and mFo-DFc values are reported per
atom in sigma, so the atoms that are not supported are named.

The map's own standard deviation is the unit, so a usable sigma scale is a
precondition. A map whose coefficients carry no usable variance has no sigma
scale, and one offering two columns under a single label does not identify
which column to read. Either is refused and every residue is reported
unassessed. The difference map is a separate and optional measurement, so a
degenerate one disables that measurement alone, and the reason is recorded
so that an absent mFo-DFc column and a refused one are reported differently.

The per-atom threshold is measured from the same map. Random points at least
6 Angstrom from every atom of every symmetry copy give the distribution of
empty space in that map, and the threshold is its 99th percentile, floored
at the residue-calibrated 0.6 sigma. Across fourteen entries the fraction of
empty points above 0.6 sigma ranged from 0.0015 to 0.0790, a fifty-fold
spread that resolution did not predict, so a fixed cut-off would mean
something different in every map.

Two measurements decide the density verdict. The count test asks whether
more of the ligand's atoms clear the per-atom threshold than the map's own
empty space would put there. It is a comparison and not a conjunction over
every atom, because a conjunction becomes harder to satisfy as the ligand
grows: on ligands placed in verified voids, a per-atom conjunction detected
one of six at 43 heavy atoms. The magnitude test asks whether the ligand's
mean density is above what empty space gives. A ligand that fails the first
and passes the second is reported as `evidence_conflicting`, a WARNING that
carries both numbers, because a severity that refuses a deposition requires
evidence that has decided. Partial occupancy is one ordinary cause of that
pair of results.

A local correlation is reported alongside, at three mask radii, as a
percentile of the same entry's polymer residues measured through the
identical code path. No threshold is applied to it, and it is reported as
corroboration.

The ligand density blocker is produced by `--ligands --maps` and by the
`check_ligands` and `ligand_density` MCP tools.
`depverdict model.cif --sf data.mtz --maps maps.mtz` and
`check_deposition(..., maps=...)` both accept maps and cannot produce it.
On that route the maps add one check, `density.unsupported_atoms`, which
reports per atom which modeled atoms the map does not support and returns
`WARNING`, `INFO` or `UNCHECKED`. No ligand-density check is among the 40
registered checks. Without maps `density.unsupported_atoms` reports
`UNCHECKED` and the verdict is `INCOMPLETE`, which describes the run's
coverage. The deposition checks answer what the archive will reject about
the chemistry and the annotation. A ligand's density verdict has its own
inputs and thresholds, so it is a separate command.

**Is it declared?** `_chem_comp`, the non-polymer entity row, and any
covalent contact the coordinates imply that `_struct_conn` does not state.
An undeclared link is how a covalent inhibitor reaches an annotator as an
unexplained 1.8 Angstrom contact, and how a glycan arrives with no LINK in
the file. Distances are symmetry aware, and a contact to a neighboring
molecule is reported with its symmetry code, because a covalent bond across
a crystal contact is a different claim.

**Will the next refinement keep it?** This is a separate question from
whether the CCD defines the component. The CCP4 monomer library is what
REFMAC reads. A component absent from it is refined unrestrained or dropped,
the usual way a ligand disappears from a refined model. REFMAC's default is
to stop with `===> Error: New ligand`. Under `make newligand noexit`, and in
some other programs, the component is refined with invented geometry or
dropped without an error. The inventory comparison below detects that case.

### Keeping the ligands through refinement

```python
from depverdict.ligand import restraints
restraints.coverage(["ATP", "MY1"])            # what REFMAC knows
restraints.generate("out/", code="ATP")        # AceDRG, into a named directory
restraints.generate("out/", smiles="CC(=O)Nc1ccc(O)cc1", name="PCM")
```

`depverdict.refine.refmac.run()` compares the ligand inventory before and
after every refinement and raises if an instance, an atom or an element
count did not survive. The loss is an exception and not a line in a report,
so a refinement that drops a ligand stops.

### Editing a ligand

```bash
./.venv/bin/depverdict model.cif --fix-ligands ops.json --out-dir fixed/
```

```json
[{"op": "set_code", "chain": "L", "seqid": 1, "code": "UNL", "to": "ATP"},
 {"op": "rename_atoms", "chain": "L", "seqid": 1, "code": "ATP"},
 {"op": "set_occupancy", "chain": "L", "seqid": 1, "altloc": "A", "to": 0.6}]
```

Operations: `set_code`, `rename_atoms`, `set_occupancy`, `set_b_iso`,
`set_altloc`, `remove_atoms`, `remove_instance`, `add_instance`.

DepVerdict applies the operations it is given, in order and all-or-nothing, to
a new file in the directory the caller names, and chooses none of them
itself. It writes `ligand_edits.json` with the operations, the inventory
before and after, and the sha256 of both files.

Every operation identifies its target by `chain` and `seqid`, and optionally
by `code`, `icode` (insertion code), `altloc` and `model`. The insertion
code and the model number are part of the identity, so two residues
differing only by insertion code raise and neither is edited. Alternative
conformations are addressable and must be named for an occupancy change:
writing one occupancy to every conformer of a two-altloc ligand gives a
per-atom total above unity, which OneDep rejects, so DepVerdict refuses it and
states what the total would have been.

The result is checked as well as the writes. A numeric argument is
constrained to a physically meaningful range: occupancy to `[0, 1]`, B
factor to `[0, 999.99]`, the limit of the PDB format's own `%6.2f` field,
and a value that is not finite is refused by name. Component declarations
are reconciled against the coordinates after the edit and not against the
request, so recoding one of two instances keeps the declaration the
untouched instance still needs and reports the new code as needing a row of
its own. Two properties of the whole file are asserted before anything is
written: no atom identity is claimed by two rows, and no position has
alternative conformations that sum past unit occupancy. Both are compared
against the state before the edit, so a file that arrives carrying either
defect is still editable, and the record attributes the defect to the file.

Three properties of an edit:

- The edits are applied as row edits to `_atom_site` inside the original
  document, and the set of mmCIF categories is asserted unchanged before
  anything is written. A model written out through a parser loses
  categories, eight on this package's own fixture, among them the source
  organism, the crystallization conditions, the wavelength and the
  refinement statistics. `_chem_comp` and `_pdbx_entity_nonpoly` are kept in
  step with a code change, because a coordinate file that disagrees with its
  own `_chem_comp` is a wrong annotation on a deposited model.
- `remove_atoms` changes the compound. Truncating a protein side chain
  leaves SEQRES describing the residue. A ligand has no SEQRES, so what is
  left is either a different component with its own code or a partially
  modeled instance, and which it is has to be stated deliberately. The
  operation states this every time, including when the atoms removed were
  ones the density did not support.
- `rename_atoms` with no explicit map derives one from the connectivity, and
  refuses when several mappings differ in ways molecular symmetry does not
  explain. An ambiguity that is only symmetry (the four oxygens of a
  sulfate, the methyls of a tert-butyl) does not block it: the experiment
  cannot tell those atoms apart either, so the assignment among them is a
  naming convention, and the atoms concerned are named in the record.

Edits are mmCIF only. A PDB written back through a parser loses the header,
which a deposition needs, so a PDB input is refused with that reason.

### Adding a ligand from a SMILES

```json
[{"op": "add_instance", "code": "UNL", "chain": "L",
  "centre": [12.3, 4.5, 6.7], "smiles": "CC(=O)Nc1ccc(OCC(F)(F)F)cc1"}]
```

This covers a compound with no entry in the dictionary, the usual case in
inhibitor work, for which no conformer exists to start from. AceDRG builds
one from the chemistry and writes the restraint dictionary in the same run.
Refinement needs that dictionary, or it stops on an unknown monomer. Its
path is in the record.

Three sources for the conformer, in order of preference:

| source | what you get |
|---|---|
| `from_file` | coordinates you already have. The only source with any relationship to the bound pose. The instance is named with `from_chain`, `from_seqid`, `from_icode` and `from_model`, spelled `from_*` because `chain` and `seqid` are the destination. A file holding the component more than once is refused as ambiguous, with the candidates listed. |
| `code` alone | the CCD's own conformer for a known component, with the atom names deposition validates against. |
| `smiles` | a conformer generated from the chemistry, for a compound with no CCD entry. Plus its restraint dictionary. |

A SMILES that resolves to the code supplied uses the CCD's conformer, and
the record states which kind of match it was. Resolution is by InChIKey,
with two fallbacks. The InChIKey skeleton is accepted as a match (same
heavy-atom connectivity, differing only in a stereo, isotope or protonation
layer that this experiment does not observe). For a component InChI cannot
key at all, which includes most organometallics, the heavy-atom formula is
used, and it is weaker evidence. If none of the three resolves, a conformer
is generated. In a sample of CCD components queried with their own deposited
SMILES, about 7 percent do not match their own code on the InChIKey alone,
so the skeleton is consulted and a correct SMILES supplied with its correct
code is not refused.

**A generated conformer is a starting object.** It is one of the
conformations the molecule can adopt and has no relationship to the one it
adopts in the site. For anything with a rotatable bond it is
connectivity-correct and is not a pose. Fit it (Coot, or
`phenix.ligandfit`), refine it with the dictionary, then check it with
`--ligands --maps`. Until then the record labels it a hypothesis written
into a coordinate file.

**A code that already belongs to another component is refused.**
Three-character codes collide often: of `NV1` to `NV9` and `XX1` to `XX9`,
every one is already a released component. Modelling a compound under one
would put a claim in the file that the file does not support. `UNL`, `UNK`
and `UNX` are exempt because they assert nothing about identity, and `UNL`
is the appropriate choice while the code is undecided: it is depositable
with a remark, and OneDep assigns the real code from the chemical
definition.

### What a SMILES can settle

`--expect-smiles` is resolved to a CCD code through an InChIKey comparison
against the dictionary, with a heavy-atom formula fallback for the
components InChI cannot handle (RDKit returns an empty key for HEM, the iron
porphyrin, and for organometallics generally). The modeled ligand is then
compared with each candidate on the heavy-atom skeleton.

A SMILES cannot be verified against the density. It fixes bond order,
aromaticity, tautomer and protonation, and an ordinary X-ray experiment
observes none of those: it observes electron density, from which positions
and elements are inferred. What can be compared is the connectivity, the
element composition, and the configuration at a stereocenter where the
geometry is good enough. Every comparison in the output carries that limit.

RDKit is optional (`pip install -e '.[ligand]'` in the checkout) and is needed only to
go from a SMILES to a code. Without it, a SMILES can still be refuted on
formula and heavy-atom count, which is weaker evidence and is labeled as
such.

### Unmodeled density

With `--maps` carrying difference coefficients, the report lists the
positive difference blobs that the current model does not explain: peak
height, volume at three contour levels, the nearest modeled atom with its
symmetry code, and the distance to the nearest modeled ligand computed over
every symmetry image. A blob belonging to a site in the asymmetric unit is
frequently a symmetry copy of it tens of Angstrom away in the deposited
frame, so that distance is computed over the images and not taken from the
coordinates as they stand.

Volume is given at three levels because a blob's volume depends on the
contour level. A compatibility test is available and is one-directional: a
blob much smaller than a compound refutes it, and a blob large enough does
not support it, because unmodeled density of about the right size is the
normal appearance of disordered solvent, a cryoprotectant and a buffer
component, each more common than the compound of interest.

Nothing is placed into a blob. Fitting a conformer is model building, done
with Coot's ligand search or `phenix.ligandfit`. `fix_ligands` places an
instance only at a coordinate the caller gives or from a supplied file. A
ligand already in the model is moved by refinement: `refine` runs REFMAC
over every atom, the ligand's included, against the data and its restraint
dictionary.
