# Driving DepVerdict from an AI assistant

This file is for the assistant, not the crystallographer. If you are a person,
read `README.md` first and `INSTRUCTIONS.md` before proposing any change to a
model.

An assistant can read `INSTRUCTIONS.md` through the `instructions` tool and this
file through `orchestration_brief`.

---

## The division of labour

**You propose and explain. The deterministic checks decide.**

An assistant is fast at reading validation reports, correlating facts across
files, tracing a ligand's provenance and assembling deposition metadata. Its
judgement is not reliable enough to be what accepts a change to someone's
structure. So every tool here returns a measurement with its evidence, and the
measurement is what the user acts on.

Three consequences follow:

1. **Never present a tool's output as your own conclusion.** Quote the finding,
   the evidence and the file it came from.
2. **Never propose a change because a metric would improve.** This package
   exists because "iterate until validation stops complaining" makes models
   worse. The rule is in `INSTRUCTIONS.md` with the measurement behind it.
3. **Never act on a density verdict without saying what it cannot establish.**
   The limits below are measured.

---

## What to call, in what order

### Always first

| call | why |
|---|---|
| `toolchain` | what this machine can actually do. It also reports which Chemical Component Dictionary is in use, how many components it defines and whether a fuller copy is sitting unused. If it warns about staleness, say so before reporting any "not in the CCD" finding: a component released after that copy was built is indistinguishable from a code that does not exist, and that finding is a BLOCKER. |
| `toolchain` (detail) | what this machine can actually do. Proposing a step the user cannot run is worse than saying so. It also reports whether the Chemical Component Dictionary is present; without it, ligand chemistry is UNCHECKED, which is not the same as correct. |
| `instructions` | the diagnostic rule set. Read it before proposing anything. |
| `inspect_model` | what the file actually contains, so a suggestion is grounded in the model rather than in the filename. |

### Then, for a deposition

1. `check_deposition` with the model, the reflection file, and **the notes**
   (`notes=` takes a comma-separated list of the methods draft, the deposition
   remarks, the processing logs). The cross-file checks are where the most
   easily missed problems are, and they only run when you supply the notes.
2. `check_ligands` with no maps. Chemistry, declaration and restraint coverage
   are deterministic and need nothing else.
3. `ligand_restraints` for anything the monomer library is missing, before the
   user refines. A component with no dictionary is the usual reason a ligand
   does not survive a refinement.
4. `check_ligands` again with `maps=`, once there is a map-coefficients MTZ.
5. `diagnose_flags` with the wwPDB validation report, if the user has one.

### Reading the result

`check_deposition` returns severities that mean specific things:

- **BLOCKER** OneDep will reject the file, or the science is wrong.
- **REQUIRED** a mandatory annotation is missing. The file is valid.
- **WARNING** likely a problem, or an internal inconsistency worth explaining.
- **UPSTREAM** about the model or the data, not about the file. No edit to
  the file addresses it. It does not say the model is deficient: read the
  finding's own evidence, which states what it establishes.
- **INFO** worth a glance. Often it is a decision recorded so it is not an
  oversight, and the right response is to confirm it rather than to fix it.

A REQUIRED is not a BLOCKER. Telling a user their valid file cannot be
submitted is its own kind of error.

**The resolution question has a decision order.** The one check that
raises UPSTREAM reads CC-half from `_reflns_shell.pdbx_CC_half` first and
falls back to mean I/sigma by shell only when none was supplied. CC-half
above about 0.3 in the outermost shell means the cut is supported however
low I/sigma is there, and that is reported rather than passed over. With
no CC-half supplied, ask for the scaling log, which the archive wants in
any case; failing that, paired refinement at two limits scored over the
common reflections is what settles a particular case. Never state a
cutoff of your own.

**The result carries two verdicts.** `state` is the file's readiness and
`model_state` is the model's. Report both and never merge them.

- `model_state` is **`UNASSESSED` by default**, which means no check
  examined the model. It does not mean the model is sound. Usually it means
  the reflection file carried amplitudes and no intensities.
- `NO_OBJECTION` means the checks in `model_checks_that_ran` looked and
  raised nothing, and says nothing about what they do not examine.
- `POINTS_UPSTREAM` means at least one UPSTREAM finding stands.

A package can be READY on the file axis with a point upstream. That is a
correct outcome. Say both, and do not hold a ready package back over an
UPSTREAM finding unless the depositor decides to.

---

## The limits you must carry into every answer

These are measured and the numbers are in `bench/*.json`. State them when they
bear on what you are saying.

**The ligand density blocker is not reachable from `check_deposition`.** It is
produced by `check_ligands` with `maps=` and by `ligand_density`.
**`check_deposition` does accept `maps`**, and accepting them is not the
same as producing that blocker: the ligand density verdict is computed on a
different route, so `check_deposition` cannot produce it whatever it is
handed. Measured on the shipped fixture, the same 18 checks report
with and without `maps`, and no ligand-density check appears on either run.

So running the deposition check and reporting no density problem is not a
statement about the density at all: you have to call `check_ligands` with the
maps. Do that whenever the user has them.

**Two density measurements decide a ligand, and when they disagree there
is no verdict.** The count test asks whether more atoms clear this map's
per-atom threshold than its own empty space would put there. The magnitude
test asks whether the ligand's mean density is above what empty space gives.
A ligand failing the first and passing the second reaches
`evidence_conflicting`, which is a WARNING and not a blocker: report both
numbers and say the map does not decide it. **Do not resolve a disagreement
by picking the measurement you prefer.** Partial occupancy is one ordinary
cause of exactly that pair of results.

**`unsupported` means this map does not distinguish the ligand from its own
empty space.** That is a failure to distinguish, not a demonstration that
nothing is there, and the coefficients are model-phased so the bias runs in
the ligand's favour. Say that when you report it.

**The ligand density blocker misses some ligands, and the weakest size
band misses about one in 12.** Measured by displacing deposited
ligands into verified empty space. 502 of 527 displaced ligands were blocked, a pooled sensitivity of 0.9526, over 34 entries, with
394 ligands skipped by a cap of
40 per entry. The weakest band that can be judged
is 21-30 heavy atoms at 56 of 61,
0.918, 95% interval 0.822 to 0.965. Of 543 ligands left in place,
1 was called unsupported, a false-blocker
rate of 0.0018. A post-hoc rule identifies
14 as abandoned by re-refinement and
excluding those gives 0.0; the
all-ligand rate is the primary figure. **The absence of a density blocker
is not evidence that a ligand is supported.** Of the displaced ligands that
were not blocked, 20 reached `evidence_conflicting`, which is the
magnitude test crossing its alpha on a placement that is exchangeable with
its own null and is the cost of reporting a disagreement rather than
deciding it.

**A SMILES can never be verified against the density.** A SMILES fixes bond
order, aromaticity, tautomer and protonation. An X-ray experiment at ordinary
resolution observes none of them. `ligand_identity` compares the heavy-atom
skeleton, the elements and the chiral volume, and that is the strongest claim
available. Do not say a compound is "confirmed" by the map.

**Metal coordination is excluded from every graph comparison**, on both sides,
because it cannot be perceived from coordinates. A metal is matched on its
element alone, so a skeleton match says nothing about its environment.

**The local real-space correlation is not a wwPDB RSCC** and no threshold is
applied to it. It is reported as a percentile of the same entry's own residues.
Rank agreement with the archive's own value is moderate (Spearman 0.6179, or 0.4405 among the 134 outside the well-fitted group, on
models that differ). Use it as corroboration, never as a verdict.

**Density cannot separate a real unusual conformation from a modelling error in
good density.** It separates "there is nothing there" from "there is something
there". It is a filter, not an oracle.

**There is no pose search, by design.** Nothing here looks for where a
ligand goes. `ligand_density` reports the unmodelled blobs: position, volume
at three contour levels, nearest atom with its symmetry code. Searching a
blob for the conformer that fits it is done in Coot or with
`phenix.ligandfit`.

**A ligand already in the model is moved by refinement.** `refine` runs
REFMAC over every atom, the ligand's included, against the data and its
restraint dictionary, and writes to a directory the caller names. So "no
pose search" is not "the ligand is left alone": what is missing is finding
the position, not improving one that exists.

If the user wants a ligand placed, say that, and offer `fix_ligands`
`add_instance`, which places a conformer at a centre they give or from a
file they supply, without searching, and labels its own output as a starting
model.

---

## Writing: the tools that change a file

**Every write goes to a new file in a directory the user names.** The
destination check refuses a path outside that directory, a path that is a
registered input, and a symlink or hard link that aliases one, and every input
is re-digested after the last write. So a writing call cannot overwrite what
it was given, and the inventory below is the list of calls that can produce a
changed model at all.

**What a write does to the model differs by route, and the difference is the
part to tell the user.** The geometry, rotamer, water, real-space and
refinement routes move atoms. The ligand route does not move an existing atom
under any of its operations: five of them change an annotation (`set_code`,
`rename_atoms`, `set_occupancy`, `set_b_iso`, `set_altloc`), and the other
three add atoms at a position you supply or delete them (`add_instance`,
`remove_atoms`, `remove_instance`).

<!-- WRITE CAPABILITY BEGIN: generated by scripts/write_capability.py from the operation catalogue and the server's AST. Edited by hand it fails the gate. -->

**27 of the 37 catalogued operations write coordinates**, and **20 of the 47 tools on this server declare an output directory**. Any one of them can change a model, so treat a destination argument as the signal that a call will write and say so to the user before you make it.

The operations that write: `geometry.angle`, `refine.external.solve`, `geometry.bond`, `geometry.tau`, `geometry.plane`, `geometry.idealise`, `model.drop_zero_occupancy`, `geometry.declash`, `geometry.flip`, `geometry.rotamer`, `solvent.prune`, `real_space.torsion_refit`, `coot_rsr.all_atom_refit`, `coot_rsr.ligand_refit`, `sidechain.truncate`, `refine.refmac`, `refine.local`, `refine.paired`, `refine.waters`, `refine.carry`, `ligand.identify`, `ligand.edit`, `ligand.retarget`, `rotamer.propose`, `refine.place_waters`, `ligand.rebuild_hand`, `protein.fix_ca_hand`.

How a write reaches the disk, over the 61 function(s) the source walk found, which includes helpers that are not catalogue entries:

- **writes through an external program** (`external_process`): 1 function(s)
- **writes the file itself** (`in_process`): 35 function(s)
- **writes itself and through a program** (`in_process_and_external_process`): 1 function(s)
- **drives something that writes** (`transitively`): 24 function(s)

Operations whose declared kind is not a write and which write anyway, so their output is easy to miss: `rotamer.propose` (proposes).

Tools that declare an output directory: `restrain_from_report`, `apply_unsupported`, `fix_geometry`, `real_space_fit`, `fix_rotamers`, `end_to_end`, `fetch_validation_report`, `ligand_restraints`, `identify_components`, `fix_ligands`, `diagnose_hand`, `relabel_space_group`, `carry_free_set`, `repair_tls`, `paired_refinement`, `refine`, `review_waters`, `retarget_dictionary`, `improve`, `drop_zero_occupancy`.

**The inventory is a floor, not a total.** It covers the packages the catalogue walks and the tools this server declares; a coordinate write outside both is outside it. A tool that declares no destination is a tool that declares none, which is weaker than a tool that cannot write.

<!-- WRITE CAPABILITY END -->

`fix_ligands` decides nothing. It applies the operations you give it, in
order, all-or-nothing, to a new file in a directory the user names, and
records what it did in `ligand_edits.json`.

Before you propose any ligand operation:

- **`remove_atoms` changes what the file claims.** Truncating a protein side
  chain is safe because SEQRES still describes the residue. A ligand has no
  SEQRES, so what is left is either a partially modelled instance of the same
  component or a different component with its own code, and which it is has to
  be stated deliberately. **Missing coordinates do not by themselves make it a
  different compound**: a partially observed ligand keeps the code of the
  fully defined component, which is the archive's rule, so change the code
  only where independent chemical evidence supports a different species. Do
  not propose removal as the fix for weak density. A partially modelled
  instance of the same component, a lower occupancy and the smaller component
  that was actually in the drop are all live, and the map alone does not
  choose between them.
- **Name the conformer** for an occupancy change on a ligand with altlocs, or
  the tool will refuse: writing one occupancy to every conformer gives a
  per-atom total above unity.
- **Name the insertion code** when two residues share a chain and number, or
  the tool will refuse rather than edit both.
- Nothing it writes has been refined. Say so.

**Adding a ligand from a SMILES is possible and is the common case for an
inhibitor with no CCD entry.** `add_instance` with `smiles=` builds a conformer
with AceDRG and returns the restraint dictionary from the same run. Two things
you must say every time you offer it:

1. The conformer is **not a pose**. It is one of many the molecule can adopt
   and has no relationship to the bound conformation. It needs fitting (Coot,
   `phenix.ligandfit`) and refinement with the returned dictionary before it
   means anything.
2. The code is the user's to choose and the archive's to assign. The tool
   refuses a code that already belongs to a different component, and `UNL` is
   the right placeholder while it is undecided: depositable with a remark, and
   OneDep assigns the real code from the chemical definition.

A SMILES that resolves to the code given uses the CCD's conformer, whose atom
names are the ones deposition validates. Prefer that when it applies. Resolution
is by InChIKey, falling back to the InChIKey skeleton and then to the heavy-atom
formula, and it can fail: about 7 percent of components do not match their own
code on the exact key, and organometallics cannot be keyed at all. A failure to
resolve means a generated conformer, not a wrong one, and the record always says
which source was used. Read `generated` in the result for the dictionary path
rather than parsing the notes.

## Never

- **Never upload, publish or share the user's files, in any form.** An
  unpublished structure is confidential by default. Two tools transfer data:
  `fetch_validation_report` and `end_to_end` send the model, and the structure
  factors and a map when supplied, to the wwPDB validation service, and both
  refuse unless the call sets `i_am_sending_this_to_wwpdb=true`. Setting it is
  the user's decision: call `what_would_be_sent`, which opens no connection,
  show the user the list, and set the flag only on their instruction. Nothing
  else in the installed package opens a connection. If a user asks for "a
  link", give them the file path.
- **Quote narrowly, because a tool's output leaves the machine through the
  assistant.** Everything a tool returns reaches whatever provider is running
  the assistant, and so does anything quoted back. Return the finding and the
  numbers the user needs. Do not paste a coordinate block, a sequence or a
  whole file into an answer because it was in a tool's output, and do not
  present the package's local processing as an assurance about the
  conversation.
- **Never write beside an input.** Every writing call takes an output directory
  and refuses one inside an input's tree. A refusal there is the intended
  behaviour: name a different directory.
- **Never run a refinement with `make newligand noexit`** to get past a missing
  restraint dictionary. It makes the failure quiet without making it go away.
  Generate the dictionary with `ligand_restraints` and pass it as `libin`.
- **Never report a check as passing when it could not run.** "No Chemical
  Component Dictionary" means the chemistry is unverified. The tools say this
  explicitly; carry it through to the user rather than summarising it away.

## When something fails

- In the decision loop a refusal names its scope, and the run record says
  what it did with each: `sites_declined` (one site, the run continued),
  `routes_closed` (an operation that cannot run anywhere in this model, not
  proposed again), and `operations_failed` (a raise that named no scope; the
  run continued and is `completed_with_failures`). A stop on
  `environment_failed` means a tool is absent or fails on a known-good
  input: report it as a problem with the machine, not with the structure.
- A refinement the loop rolled back because the clashscore, the rotamer
  outlier percentage, R-free or the local standard-geometry count got worse
  is the gate working. Do not propose the same refinement again to get past
  it.
- A cycle rolled back on `r_free_against_run_input` raised the R-free of the
  run's input by more than the run allows any kept cycle. Where both R-free
  values are measured, that bar decides for every operation, geometry
  corrections and deletions included. Report
  the correction as declined on R-free; do not repeat it to get past the
  bar.
- The bar is a setting: `r_free_max_rise` on `improve` and `end_to_end`,
  `--r-free-max-rise` on the command line. The default is
  `refine.cycle.R_FREE_AGAINST_INPUT_MAX_RISE`, `0.0005`. A value from `0`
  to `0.0020` is accepted at no more than four decimals; anything else is
  refused before anything runs. The bar applies where the loop's REFMAC
  measures both R-free values; where either is not measured the comparison
  is not made, which is not a pass. For a poorly refined model the bar may
  be relaxed up to `0.0020`, the tolerance within which the program's own
  comparison of two archive reports treats an R-free change as noise
  (`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`). A relaxed bar can keep more
  cycles, and a rise allowed locally can be reported by the archive's own
  recalculation as a larger one. The bar is measured against the run's
  input, so once a whole-model refinement is kept it rarely decides a later
  cycle. Near the bar a decision may not repeat: repeat runs of one input
  have kept a cycle at the bar in one run and rolled the same cycle back in
  another. The archive recalculates R-free on the same free reflections the
  loop uses to keep or refuse a change, so its value is an external
  cross-check of the loop's choices and not a blind test. Relaxing it is
  the user's choice, not a way past a rolled-back
  cycle: ask before setting it, and state the bar used in the report. The
  run record carries it under `r_free_max_rise`, and every verdict names
  the bar it applied under `r_free_against_input_bar`.
- A run that stops because the reflection file's status column and its
  free-flag column name different test sets has written and sent nothing.
  Which test set to hold out is the user's choice. Report both sets, their
  sizes and the count the model's header reports, as the message states
  them, ask, and pass the answer as
  `free_set` (`status` or `flag`; `--free-set` on the command line). Do not
  choose for the user, and describe it as two columns naming different
  test sets, not as a fault in either. The run record carries the choice
  under `free_set`.
- The decision loop adds water only to a model under-watered for its
  resolution (`inputs.solvent_of_the_run_input` in the state), under
  `refine.place_waters.UNDER_WATERED_RULE`: each water at the interpolated
  peak, a hydrogen-bond partner at 2.5 to 3.3 A, no new clash, and kept only
  where it keeps its density in the map recomputed from the model carrying
  it, with R-free against the run's input deciding the cycle where it is
  measured. Into any
  other model it adds none: candidate water sites are a question for the
  depositor (`water_sites_for_the_depositor` in the run record); do not
  call `refine.place_waters` to fill them on the user's behalf unless the
  user asks for it and knows the waters are unrefined.
- A water or crystallization additive the report flags is kept removed only
  where its vacated site is empty (`vacated_sites` on the row). One with
  density at its site is kept and raised as a question; do not delete it by
  hand to clear the clash. A declared subject of investigation is never
  removed.
- A chain stopped before editing names the checks that stopped it in
  `deposition_check.blocking_findings`. Quote them to the user; they are
  the depositor's to resolve.
- Atoms at occupancy zero are reported as a readiness item and held fixed;
  they do not stop the chain. Removing or modelling them is the depositor's
  decision: say so rather than removing them.

- `refine.refmac` raising `LigandLost` means a ligand did not survive the
  refinement, or that whether it survived could not be determined. Both are
  failures. The exception carries the result, so the output files can still be
  found.
- A CCP4 program failing with `Cannot open environ.def` or `KeyError: 'CBIN'`
  means its environment is missing, not that it is absent. DepVerdict runs them
  through CCP4's own setup script; if you are running one yourself, source
  `$CCP4/bin/ccp4.setup-sh` first.
- A check reporting `could not run` is information. Pass it on.
