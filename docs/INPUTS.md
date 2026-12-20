# Inputs

This document lists every input DepVerdict accepts, grouped by what the
user wants to do. Each input is named by its command-line flag and by
the parameter name of the MCP server tool where one exists. For each
input it states what the input is, the formats read, whether it is
required, what happens without it, and how to decline it where declining
is possible.

Installation and the external programs each route needs are in
[INSTALL.md](INSTALL.md).

## How DepVerdict treats a missing input

An absent input is reported, never skipped. A check that needs an input
it was not given reports `UNCHECKED` and names the input, and an
`UNCHECKED` check holds the verdict at `INCOMPLETE` rather than `READY`.
A route that cannot proceed without an input refuses at the start and
names it, with exit status 2.

Files are identified by their content, not by their extension or by the
flag they arrived under. A reflection file that carries a refinement's
calculated columns (`FC`, `PHIC`, `FWT`, `DELFWT` and the rest) is read
as a refinement output whatever it is called.

No input is ever modified. Every route that writes needs `--out-dir`
(server: `out_dir`) and refuses a directory inside an input's directory
tree.

### Purposes, and what each requires

The input layer (`depverdict/inputs.py`) declares four purposes. Each names
what it requires, what it uses when given, and which inputs may be
declined. Nothing outside these lists is asked for.

| purpose | requires | uses when given | declinable |
|---|---|---|---|
| `deposit`: a package to be uploaded to the archive | merged observations, free-set flag, construct sequence | map coefficients, unmerged observations, refinement script | sequence, unmerged observations, refinement script |
| `refine`: a refinement against the data | merged observations, free-set flag, refinement script | map coefficients, structural ions | refinement script, structural ions |
| `fit_ligand`: fitting or refitting a component into density | map coefficients | merged observations | none |
| `validate`: reading what the model and its data already say | nothing | merged observations, map coefficients, unmerged observations, refinement script | refinement script |

A defect in a supplied file is reported only for the purposes it is a
defect for. A refinement output supplied as the observations is a defect
for `deposit` and is accepted for `fit_ligand`, because it carries the
map coefficients a fit reads. A reflection file with no recognised
observed columns is a defect for `deposit` and `refine`. A path that does
not exist, a file that cannot be read, a maps file with no map
coefficients, and maps computed from a different model (see `--maps-model`)
are defects for every purpose and cannot be declined.

### Declining an input

A decline says the user will supply the input themselves, for example a
sequence entered in the deposition system. It is recorded, so a waived
input can be told from one nobody considered.

- **Command line.** `--decline NAME`, repeatable. It is read by
  `--check-delivery` only, which inspects for the `deposit` purpose. On
  any other action `--decline` is refused with exit status 2 and nothing
  is run.
- **Server.** `decline="name,name"` on `check_deposition`, which also
  takes `purpose` (default `deposit`), and on `check_delivery`.
- **Names.** `observations`, `free_set`, `sequence`, `maps`, `unmerged`,
  `structural_ions`, `refinement_script`. A name outside this list is
  reported as a note and changes nothing.
- **Rules.** An input the purpose uses but does not require may always
  be declined, and the decline is recorded as waived. An input the
  purpose requires may be declined only where the table above lists it
  as declinable; declining any other required input is reported as a
  problem, and the purpose is not ready.
- **What a decline does not do.** In a delivery check (`deposit`), a
  missing sequence is not a refusal whether or not it is declined: it is
  listed under `not_assessed`, and declining changes the entry to "asked
  for and WAIVED". An input the purpose only uses (map coefficients,
  unmerged observations, the refinement script) is recorded as a note in
  the manifest's input inspection when absent, and under `not_assessed`
  as waived when declined. A decline never turns a refusal into a pass,
  and a declined input is not checked.

The `refine`, `fit_ligand` and `validate` purposes are reachable through
the server tool `check_deposition(purpose=...)`. The command line has no
purpose flag: its input inspection runs inside `--check-delivery` and
`--build-package`, for `deposit`.

### Exit status of the deposition check

| status | meaning |
|---|---|
| 0 | nothing to fix, and coverage was complete |
| 1 | a `BLOCKER` or a `REQUIRED` finding, or a `WARNING` under `--strict` |
| 2 | the program could not run: usage, a missing file, a tool absent, or an input that changed while it was read |
| 3 | `INCOMPLETE`: the checks that ran found nothing to fix, and some could not run |

Other actions document their own status in `depverdict --help`.

## Inputs every route shares

| input | CLI | server | what it is | formats |
|---|---|---|---|---|
| model | positional `MODEL` | `model` | the coordinate file | mmCIF preferred; PDB accepted. A directory is refused. |
| output directory | `--out-dir DIR` | `out_dir` | where any route that writes puts its files | a directory outside every input's directory tree |
| machine-readable output | `--json` | `as_json` on `end_to_end`; `check_deposition_json` | the record as JSON instead of prose | |

A PDB-format model is converted to mmCIF before the checks run, with
`pdb_extract` from CCP4. The conversion carries the source's `LINK`
records into `_struct_conn` and refuses to declare more connections than
the source did. It cannot supply the construct sequence, which a PDB file
does not carry, so `entity.seqres_present` stays unrun for a converted
model. Without `pdb_extract`, the checks that read mmCIF categories
report that they could not run. A charge spelled `2+`, which
`pdb_extract` 3.28 writes, is rewritten as an integer in memory so the
file can be read, and the report says so; the file on disk is unchanged.

One action runs per invocation. Two actions on one command line are
refused with exit status 2.

## 1. Checking a deposition

Routes: `depverdict MODEL` (the deposition check), `depverdict MODEL
--what-do-i-need`, and the server tools `check_deposition`,
`check_deposition_json` and `what_do_i_need`.

| input | CLI | server | what it is and formats | without it |
|---|---|---|---|---|
| merged observations and free-set flag | `--sf FILE` (also `--structure-factors`) | `structure_factors` | the reflections the scaling produced, carrying the free-R flag the refinement held back. MTZ or structure-factor mmCIF. Intensities are preferred to amplitudes. The flag is recognised by a label beginning `FreeR`, `Free_R`, `R-free` or `Rfree`, in any case. | for an X-ray model, `data.structure_factors_supplied` is a `BLOCKER`. The data checks do not run. |
| methods text and deposition remarks | `--notes FILE [FILE ...]` | `notes`, comma-separated | the prose that will accompany the deposition: a methods draft, the deposition remarks, a processing log. Plain text or Markdown. A Word, OpenDocument, PDF or RTF file is named and refused rather than read. | `consistency.numbers_across_files` and `consistency.ligand_provenance` report `UNCHECKED`, so a resolution or wavelength that disagrees between the prose and the files, or a ligand named in one and absent from the other, is not looked for. |
| reference sequence | `--reference-sequence FILE [FILE ...]` | `reference_sequence`, comma-separated | the construct's sequence as FASTA, from outside the model. With two files the first readable one is used. | `entity.reference_sequence` reports `UNCHECKED`: the modelled sequence is compared against nothing outside the coordinate file, so a residue the construct does not contain is not detected. |
| map coefficients | `--maps FILE` | `maps` | the refinement's MTZ carrying `FWT/PHWT` and `DELFWT/PHDELWT` (`2FOFCWT/PH2FOFCWT` is also read). | `density.unsupported_atoms` reports `UNCHECKED`. The absence of that finding is not the absence of unsupported atoms. |
| model the maps came from | `--maps-model FILE`, read by `--check-delivery` only | `maps_model` on `check_deposition` and `check_delivery` | the model the map coefficients were computed from, where that is not the model being checked. | a map cannot be shown to belong to this model, so a density judgement rests on that assumption. Where it is given and its coordinates differ from the model's, the maps are refused for every purpose. The plain command-line check accepts the flag and does not read it. |
| restraint dictionary | `--libin FILE[,FILE...]` | `restraint_dictionary`, comma-separated | the dictionary the refinement used, as AceDRG writes it. Several are merged into one file. | the comparison of its bond orders with the formula the model states reports that it did not run. |
| local clash measurement | `--clashscore` | `clashscore=true` | runs `molprobity.clashscore` from CCP4, the program the archive's pipeline uses. | the contact check reports that the instrument was not run, rather than passing. |
| strictness | `--strict` | | exit 1 on a `WARNING` as well as a `BLOCKER`. | warnings do not change the exit status. |
| listing passes | `--verbose` | `verbose` | also list the checks that passed. | |
| shareable behaviour report | `--report [redacted\|full]` | | writes a JSON report of how the checks behaved into `--out-dir`, or the working directory. Nothing is sent. | nothing is written. |
| purpose and declines | `--decline NAME` with `--check-delivery` only | `purpose`, `decline` on `check_deposition` | see "Purposes" and "Declining an input" above. | the purpose is `deposit` and nothing is waived. |

**Items that are not files.** The source organism, the expression host
and the crystallisation conditions are facts about how the sample was
made, and the collection temperature is often absent from image headers.
No file supplies them and DepVerdict does not ask for one: they are listed
by `--what-do-i-need` as questions only the depositor can answer, and are
entered at deposition. The wavelength, beamline and detector are listed
as values to take from an image header or a processing log.

**The construct sequence inside the model.** The archive requires the
sequence of what was in the crystal, declared in the coordinate file as
`_entity_poly_seq` or `_entity_poly.pdbx_seq_one_letter_code_can`.
`--reference-sequence` is compared against the modelled chains and does
not supply this declaration. Supply the depositor's own mmCIF from the
refinement program, or enter the sequence at deposition and decline
`sequence`.

**The CCD code for every ligand.** `--what-do-i-need` asks for the wwPDB
Chemical Component Dictionary code of every ligand, written in full,
because a laboratory abbreviation and an archive code cannot be told
apart in a coordinate file.

**A current limitation of `--what-do-i-need`.** On the command line it
does not pass `--reference-sequence` to the checks, and the server tool
`what_do_i_need` accepts neither notes nor a reference sequence. Those
routes therefore list the FASTA (and, on the server, the notes) as items
to supply even when they were given. The deposition check run with the
same inputs states whether `entity.reference_sequence` and the
`consistency.*` checks ran.

## 2. Diagnosing validation flags

Routes: `--triage`, `--diagnose`, `--geometry` and `--fix-geometry`,
`--rotamers` and `--fix-rotamers`, `--real-space` and `--fix-real-space`,
`--waters` and `--prune-waters`, `--advise-unsupported` and
`--apply-unsupported`, `--advise-ligand-geometry`,
`--restrain-from-report`, `--diagnose-tls`, `--expand-tls` and
`--remove-tls`, `--diagnose-hand`, `--archive-geometry`,
`--declared-standards`, `--compare-reports` and `--omit-site`. The server
tools carry the same names, with `diagnose_flags` for `--diagnose`,
`triage_report` for `--triage`, `real_space_fit` for both real-space
routes (writing when `out_dir` is given), `review_waters` for the water
routes and `repair_tls` for both TLS repairs.

### The validation report

| | |
|---|---|
| CLI / server | `--validation-report FILE` / `validation_report` |
| what it is | the wwPDB validation report for this model, obtained from the archive or with `--fetch-report` |
| formats | the PDF or the XML, dispatched on content. Reading the PDF needs `pdftotext` (poppler-utils). The density routes (`--diagnose`, `--waters`, `--prune-waters`) read the XML. `--declared-standards` reads the PDF, because the XML does not carry the declared standards. |
| required by | `--triage`, `--restrain-from-report`, `--advise-ligand-geometry`, and `--geometry` with `--targets-from-report` |
| optional for | `--diagnose` (restricts the diagnosis to flagged residues; `--all-residues` assesses every residue), `--rotamers`, `--real-space` (selects the targets; without it every residue carrying a torsion is a target), `--waters`, `--fix-geometry` on the server |
| without it | the routes that require it exit 2 and name it. `--triage` with no report has no flag set to place. |
| on PDF without `pdftotext` | the reader raises rather than return an empty list, which would read as a clean report. Supply the XML instead. |

A report is a statement about one set of coordinates. Pair it with the
model it was computed from.

### The other inputs of this group

| input | CLI | server | what it is and formats | needed by | without it |
|---|---|---|---|---|---|
| map coefficients | `--maps FILE` | `maps` | the refinement's MTZ with `FWT/PHWT` and `DELFWT/PHDELWT` for THIS model | required: `--diagnose`, `--rotamers`, `--fix-rotamers`, `--real-space`, `--fix-real-space`, `--advise-unsupported`, `--apply-unsupported`, `--omit-site`. Optional: `--triage` (adds the density evidence), `--waters` (or the report XML) | the routes that require it exit 2 and name it. `--triage` places flags without density evidence. |
| reflections | `--sf FILE` | `structure_factors` | merged observations, MTZ or structure-factor mmCIF | required: `--fix-geometry` unless `--geometry-only`, `--restrain-from-report` (amplitudes; a file of intensities is named and refused), `--diagnose-hand`. Optional: `--diagnose-tls`, `--expand-tls`, `--remove-tls` (the data's own preference is added as a witness) | `--fix-geometry` refuses to move atoms with neither `--sf` nor `--geometry-only`, and refuses both together. |
| declared no-map run | `--geometry-only` | `geometry_only` | applies geometry operations measured against the restraint library alone | `--fix-geometry` without `--sf` | see above. The result is not a statement that the data supports it. |
| operation list | `--fix-geometry OPS.json` | `operations_json` | a JSON list of operations, or an object with an `operations` list | optional | `--fix-geometry` with no argument applies what `--geometry` proposes. |
| targets from the report | `--targets-from-report` | | takes geometry targets from the report rather than the restraint library; the library supplies only the value to move toward | optional, with `--geometry` and `--validation-report` | the restraint library's targets are used, which are tighter than the archive's. |
| minimum gain | `--min-gain SIGMA` | `min_gain` | the gain on a side chain's weakest atom below which `--fix-real-space` leaves it alone | optional, default `0.3` | the default applies. |
| review waters too | `--remove-review` | `remove_review` | with `--prune-waters`, also delete waters whose verdict is REVIEW | optional, off | only REMOVE waters are deleted. |
| option to apply | `--apply-unsupported trim\|truncate` | `option` | which option of `--advise-unsupported` to carry out; no main-chain atom is removed and SEQRES is untouched | required for that route | |
| report's RSRZ count | `--rsrz-outliers N` | `rsrz_outliers` | the real-space outlier count the report gives, used only to state a contrast | optional | the contrast is omitted. |
| refined-against dictionary | `--ligand-dictionary FILE` | `ligand_dictionary` | the restraint dictionary the model was refined against | required by `--advise-ligand-geometry` | the route cannot tell an atom in the wrong place from a target the archive disagrees with. |
| candidate dictionary | `--candidate-dictionary FILE` | `candidate_dictionary` | a second dictionary to compare; atoms are mapped by graph | optional | the benefit of changing dictionary is not measured. |
| one component | `--component CODE` | `component` | restricts `--advise-ligand-geometry` to one code | optional | every flagged ligand row is taken together. |
| restraint sigma | `--restraint-sigma S` | `restraint_sigma` | overrides the report's sigma for every restrained angle in `--restrain-from-report` | optional | the report's own sigma is used. Record any override beside the result. |
| refinement protocol | `--refinement-script FILE` | `refinement_script` | the REFMAC script or log of the final round (see section 5) | optional for `--diagnose-tls`, `--expand-tls`, `--remove-tls` | the file's own record is one witness fewer; TLS decisions return UNDECIDED unless two witnesses agree. |
| amplitudes | `--amplitudes FILE` | `amplitudes` | for `--diagnose-hand`, where `--sf` holds intensities only | optional | the fit is measured over what `--sf` carries. |
| site before removal | `--omit-site BEFORE CHAIN SEQID` | `model_before`, `chain`, `seqid` | the model that still has the residue; the positional model is the one without it, and `--maps` must come from a model that no longer contains it | required for that route | |
| reports to compare | `--compare-reports R1 R2 [...]` | `reports`, comma-separated | wwPDB validation reports, the input's first and the latest last | needs no model | |

The command line demands the positional model argument for
`--declared-standards` although that route reads only the report. Pass
the model the report belongs to.

**Diagnosis does not write.** `--triage`, `--diagnose`, `--geometry`,
`--rotamers`, `--real-space`, `--waters`, the `--advise-*` routes,
`--diagnose-tls`, `--archive-geometry`,
`--declared-standards`, `--compare-reports` and `--omit-site` read only.
The writing forms (`--fix-*`, `--prune-waters`, `--apply-unsupported`,
`--expand-tls`, `--remove-tls`) and `--restrain-from-report`, which
refines, need `--out-dir`. `--diagnose-hand` writes its refinement
arms into `--out-dir`.

## 3. The improvement loop, the end-to-end chain and validation requests

Routes: `--improve` (server `improve`), `--end-to-end` (server
`end_to_end`), `--fetch-report` (server `fetch_validation_report`) and
`--what-would-be-sent` (server `what_would_be_sent`).

`--improve` runs the decision loop locally and transfers nothing.
`--end-to-end` runs the deposition check first, then obtains a validation
report for the input, runs the same loop, and obtains a second report
where the model changed. It is bounded at two requests. `--fetch-report`
makes one request. `--what-would-be-sent` lists the files a request would
transfer and opens no connection.

### Inputs of the loop (`--improve`, and the loop inside `--end-to-end`)

| input | CLI | server | what it is and formats | status | without it |
|---|---|---|---|---|---|
| reflections | `--sf FILE` | `structure_factors` | merged observations with the free-set flag, MTZ or structure-factor mmCIF | required | `--improve` exits 2: every cycle is judged on quantities recomputed from the data. `--end-to-end` reports the loop as not run and transfers nothing. |
| output directory | `--out-dir DIR` | `out_dir` | where every cycle's model and the decision log are written | required for `--improve`. `--end-to-end` uses the working directory when it is omitted | `--improve` exits 2. |
| validation report | `--validation-report FILE` | `validation_report` | the XML report for this model. The policy chooses targets from its flagged rows. | strongly advised for `--improve`. For `--end-to-end` it is the baseline: given, no first request is made | `--improve` measures nothing and proposes no operation, and says so; this is reported differently from "nothing is indicated". |
| map coefficients | `--maps FILE` | `maps` | the refinement's MTZ for this model | optional | operations that need density evidence decline. |
| observation | `--observation amplitude\|intensity` | `observation` | which observation to refine against where the reflection file states both | required in practice when the file states both, which is the usual case for a scaling output | no R-free and no map are computed, and every density-gated step declines. Nothing chooses on the caller's behalf. |
| refinement protocol | `--refinement-script FILE` | `refinement_script` | the REFMAC script or log of the final round (see section 5) | optional | the loop's whole-model refinement runs under this package's defaults, which may not reproduce the model's own protocol. |
| restraint dictionary | `--libin FILE[,FILE...]` | `restraint_dictionary` | the depositor's dictionary for any component the monomer library does not define | needed when the model has such a component | a refinement the loop proposes stops with "New ligand has been encountered", and so does the zero-cycle refinement that measures R-free: R-free is NOT MEASURED, every comparison with the input is NOT COMPARED, and the run record (`r_free_not_measured`) and the questions for the depositor name the component as REFMAC names it. |
| structural ions | `--structural-ions LIST` | `structural_ions` | which modelled ions are part of the structure, as `CHAIN/SEQID` separated by commas or semicolons, for example `A/301,B/301`; or `none` (also `no`, `nil`) | optional | no ion is declared, and every modelled ion is reviewed against its own difference density and removed only where the map refutes it. The record says that no list was given and the run asks which ions are structural. A declared ion is never removed. `none` is a statement that no ion is structural, recorded as such, and every ion is reviewed. |
| earlier input | `--compare-to MODEL` | `compare_to` | the model an earlier round started from; every cycle's R-free is compared with it on the paired free-set interval. Where its R-free cannot be measured the run proceeds and that comparison is NOT COMPARED on every cycle, never a pass | optional | the run's own input is the reference, so a drift across rounds is not seen. |
| cycle budget | `--max-cycles N` | `max_cycles` | the number of loop cycles allowed | optional | the registered budget applies. A run that stops on the budget says so. |
| test-set choice | `--free-set status\|flag` | `free_set` | which test set to hold out where a structure-factor mmCIF's status column (`_refln.status`) and free-flag column name different test sets: `status` for the reflections marked `f`, `flag` for the free-flag column's own test set | needed only for such a file | the run stops before anything is written or sent, and the message gives the size of each set. A file whose two columns agree is read as without it. A measured reflection marked `f` whose flag is missing is held out whatever the choice. |

**Cycle budget conventions differ by surface.** On the command line, omit
`--max-cycles` for the registered default; `0` stops before the first
cycle; a negative value is refused. On the server, `improve(max_cycles=0)`
selects the registered default, and `end_to_end(max_cycles=-1)` selects
it while `0` stops before the first cycle.

**Structural ions cannot be detected.** A coordination distance does not
separate a zinc held by three cysteines from a sodium near three
carbonyls, so the list is a judgement only the depositor can supply. On
the command line, omitting `--structural-ions` is the way to leave ions
undeclared; `--decline structural_ions` is not available on that route.

### Inputs specific to the end-to-end chain and to validation requests

| input | CLI | server | what it is | status | without it |
|---|---|---|---|---|---|
| consent to transfer | `--i-am-sending-this-to-wwpdb` | `i_am_sending_this_to_wwpdb=true` | permission to send the model and the reflections to the wwPDB validation service (no map is sent) | required for `--fetch-report`; required for `--end-to-end` unless `--validation-report` is given | the request is refused before anything is written or sent. With `--validation-report` and no consent, `--end-to-end` fetches no baseline, makes no request at all, and judges the result locally. |
| baseline report | `--validation-report FILE` | `validation_report` | a report already held for this input | optional | the chain requests one. A report that does not parse, or whose stated R values show it was computed from other coordinates, is refused and nothing runs. |
| maps policy | `--maps-policy stage_specific\|common_reference` | `maps_policy` | which map describes each judged model in the local decisions: a map of that model (default), or the supplied map for both as a declared fixed reference | optional, `--end-to-end` only | `stage_specific`. |
| known ligand identities | `--ligand-identity CHAIN/SEQID=CODE`, repeatable | `ligand_identity`, `"A/301=TAR,B/1=XYZ"` | the CCD code a modelled component is, as the user knows it | optional | every component is identified from its composition, ring state and connectivity before the first request, and recoded only where the model is one current dictionary stereoisomer exactly. A named component is compared with the code given, recoded on an exact match, and otherwise put to the depositor. |
| methods text | `--notes FILE ...` | | passed to the deposition check that opens the chain | optional | the cross-file checks report `UNCHECKED`. |
| request timeout | | `timeout`, seconds, default `900` | how long each request may take | optional | |

**Formats for a request.** The validation service takes mmCIF only, for
the model and for the reflections. `--fetch-report` refuses a PDB-format
model and an MTZ, naming the file. `--end-to-end` converts both before the
first request (the model with `pdb_extract` from CCP4, the reflections
with gemmi) and records the conversion. Without reflections a report
carries no data-related metrics, so `DCC_R` and `DCC_Rfree` come back
empty.

**What is sent.** `--what-would-be-sent` lists every file and the name
each travels under, and states whether the fetcher is available. A file
whose content carries a local path is refused before sending. The report
is written to `--out-dir` (the working directory when omitted) and its
path printed.

**What stops the chain before any transfer.** The deposition check runs
first. A `BLOCKER`, an input that changed while it was read, or the
absence of reflections stops the chain, and no request is spent on it. A
`REQUIRED` annotation still owed is reported and does not stop it.

## 4. Ligand checks and identification

Routes: `--ligands` (server `check_ligands`), `--identify` (server
`identify_components`), `--fix-ligands` (server `fix_ligands`) and
`--retarget-dictionary` (server `retarget_dictionary`). The server adds
`ligand_identity` (resolve a SMILES to a CCD code and an atom-name
mapping), `ligand_density` (per-atom density and unmodelled blobs) and
`ligand_restraints` (restraint coverage, and AceDRG generation into
`out_dir`), which have no separate command-line action.

Every ligand check reads a local copy of the wwPDB Chemical Component
Dictionary (see INSTALL.md). Without one, atom names, elements, formal
charges and obsolete codes are reported as unverified, which is not the
same as correct.

| input | CLI | server | what it is and formats | status | without it |
|---|---|---|---|---|---|
| map coefficients | `--maps FILE` | `maps` | the refinement's MTZ; `FWT/PHWT` for the per-atom density and `DELFWT/PHDELWT` for unmodelled blobs | optional for `--ligands`; required by `ligand_density` | the density assessment is not made. |
| expected compound | `--expect-smiles SMILES` | `expect_smiles` (`check_ligands`), `smiles` (`ligand_identity`, `ligand_restraints`) | the compound believed to be in the crystal. Resolved to a CCD code and compared with each modelled ligand on the heavy-atom skeleton. Bond order, tautomer and protonation are not compared. | optional | nothing is compared against an expectation. Without RDKit installed a SMILES cannot be resolved to a code and is tested on formula and heavy-atom count only, which is weaker and labelled so. |
| expected code | `--expect-code CODE` | `expect_code` | the CCD code expected | optional | |
| expected size | `--expect-heavy-atoms N` | `expect_heavy_atoms` | with `--ligands --maps`, the heavy-atom count of the compound sought. Each unmodelled blob is compared with it in one direction: too small is reported as below the capacity bar (not calibrated); large enough supports nothing. | optional | blobs are reported with their capacity and no comparison. |
| one instance | `--ligand KEY` | `ligand` | restricts output to one instance key as `--ligands` prints it, for example `L/ATP1` | optional | every ligand is reported. |
| restraint dictionary | `--libin FILE[,FILE...]` | `restraint_dictionary` | the dictionary the refinement used, as AceDRG writes it; several are merged | optional | the comparison of its bond orders with the formula the model states does not run. |
| known identities | `--ligand-identity CHAIN/SEQID=CODE`, repeatable | `ligand_identity`, `"A/301=TAR,B/1=XYZ"` | the code a component is, as the user knows it, for `--identify` | optional | every component is identified from its composition, ring state and connectivity. Where two candidates differ only in stereochemistry, both are reported and neither proposed. |
| output directory | `--out-dir DIR` | `out_dir` | with `--identify`, where corrections that map atom for atom are applied to a copy (a code change and an atom rename; no atom moves) | optional for `--identify`; required for `--fix-ligands` and `--retarget-dictionary` | `--identify` reads only. |
| ligand operations | `--fix-ligands OPS.json` | `operations` | a JSON file of operations applied to a copy as written; nothing is decided by DepVerdict | required for that route | |
| dictionaries to reconcile | `--retarget-dictionary CANDIDATE REFERENCE` | `candidate`, `reference`, `comp_id` | renames the candidate dictionary's atoms to the reference's own names, asserting the two describe the same molecule | required for that route | |
| codes to cover | | `codes`, comma-separated; `name` | for `ligand_restraints`, the components whose coverage is reported, or the code to generate | server only | |

**The CCD code is the user's to give.** A laboratory abbreviation can be
a valid code for a different compound, which a coordinate file cannot
reveal. `--identify` detects such a case only where the modelled atom
names match a component exactly. Naming the code with
`--ligand-identity`, or answering the `--what-do-i-need` question,
settles it.

## 5. Refinement

Routes: `--refine` (server `refine`), `--paired-refinement` (server
`paired_refinement`), `--carry-free-set` (server `carry_free_set`),
`--relabel-space-group` (server `relabel_space_group`), `--unmerged` with
`--scaling-log` (server `read_unmerged`) and `--drop-zero-occupancy`
(server `drop_zero_occupancy`). Refinement runs REFMAC from CCP4.

### The refinement protocol

| | |
|---|---|
| CLI / server | `--refinement-script FILE` / `refinement_script` |
| what it is | the refinement program's own command script or log from the final round. PDB-REDO writes one as `*.refmac`; a REFMAC log echoes the same keywords at its head; a CCP4i or CCP4Cloud job keeps the input beside the job. |
| what it states | four things no coordinate file does: whether B factors are isotropic or anisotropic, whether TLS was used, the restraint weight, and the solvent probe radii; also the B restraint weight, scaling and cycle count where present |
| how it is read | lines of the protocol families (`make`, `refi`, `scal`, `solv`, `weig`, `temp`, `bfac`, `damp`, `tlsd`, `ncsr`, `ridg`, `vdwr`, `ncyc`, `sphe`, `exte`) are carried into the run, including external restraints. `@file` includes are followed relative to the script, to a depth of 4; an include that is not found is listed as not applied. Input and output assignments and column labels are left out and listed. |
| status | required by the `refine` purpose, and declinable. Optional on every route that reads it. A file that states no protocol line counts as not supplied. |
| without it | the refinement runs under this package's defaults, and whether the deposited B factors are residual to a TLS contribution or total is undecided. On one measured package a ten-cycle run under the defaults raised R-free by 0.0277 against a model refined under its own protocol. |
| unreadable | `--refine` exits 2 and refines nothing. |
| how to decline | the command line has no decline for it: omitting it runs under the defaults, and `--check-delivery --decline refinement_script` records a waiver for the `deposit` purpose. On the server, `check_deposition(purpose="refine", decline="refinement_script")` records the waiver for the `refine` purpose. |

### The other inputs of refinement

| input | CLI | server | what it is and formats | status | without it |
|---|---|---|---|---|---|
| reflections | `--sf FILE` | `structure_factors` | merged observations with the free-R flag, MTZ or structure-factor mmCIF | required by `--refine`, `--paired-refinement`, `--carry-free-set` (the file that receives the flag) and `--relabel-space-group` | the route exits 2 and names it. |
| output directory | `--out-dir DIR` | `out_dir` | where the refined model, reflections and log are written | required by every route in this section that writes | the route exits 2. |
| observation | `--observation amplitude\|intensity` | `observation` | which observation to refine against where the file states both | required when the file states both | `--refine` refuses such a file rather than choosing. Record which was used beside any number that results. |
| restraint dictionary | `--libin FILE[,FILE...]` | `restraint_dictionary` | the dictionary for any component the monomer library does not define, as AceDRG writes it; several are merged | needed when the model has such a component | a component absent from the monomer library is the usual reason a ligand does not survive refinement; `--refine` then refuses (below). |
| cycles | `--ncyc N` | `ncyc` | refinement cycles | optional; default 10 for `--refine`, 20 for `--paired-refinement` | the default applies. |
| ligand loss | `--allow-ligand-loss` | `allow_ligand_loss` | do not refuse when a ligand instance or atom does not survive the refinement; the loss is still reported | optional | the run is refused (exit 1) if a ligand instance or atom is lost. The output files are still written and named. |
| resolution limits | `--paired-refinement COARSE FINE` | `coarse_limit`, `fine_limit` | two limits, the coarser first. The model is refined at each with one free set and both are scored over their common reflections. | required for that route | |
| free-set source | `--carry-free-set FILE` | `flag_source` (with `intensities` for the receiving file) | the file whose free-R flag is copied into `--sf`, matched on Miller index. A free set is never regenerated. | required for that route | |
| new space group | `--relabel-space-group SG` | `space_group` | rewrites the reflection file's space group only, refused unless every reflection already lies in the new group's asymmetric unit | required for that route | |
| unmerged observations | `--unmerged FILE` | `observations` | `XDS_ASCII.HKL` or an unmerged mmCIF (`_diffrn_refln`). CC-half is computed from it. Also read by `--check-delivery`. | optional; used by the `deposit` and `validate` purposes; declinable | `data.resolution_supported` reads CC-half from the model's own table, or falls back to a mean I/sigma trend, or reports the scaling log as the next step. |
| scaling log | `--scaling-log FILE` | `scaling_log` | an AIMLESS log or an XDS `CORRECT.LP`; its own CC-half outranks a value computed here | optional, with `--unmerged` | CC-half is computed from the observations. |

The command line demands the positional model argument for `--unmerged`,
`--carry-free-set` and `--relabel-space-group`, although these routes
read only reflection files. Pass the model the data belongs to.

## 6. Assembling a package

Routes: `--check-delivery` (server `check_delivery`) and
`--build-package OUT.zip` (server `build_package`). `--build-package` runs
the same checks first and writes nothing if any refuses, so a package
that exists has passed them.

Both inspect the inputs for the `deposit` purpose. A defect in a supplied
file, or missing observations or a missing free-set flag, is a refusal. A
missing sequence is listed under `not_assessed`. Map coefficients,
unmerged observations and a refinement script that were not supplied are
recorded as notes in the manifest's `inputs` record. Any of these that is
declined is listed under `not_assessed` as waived. Any `BLOCKER` from
the deposition checks is a refusal unless accepted with a reason (server
only, below). Standard geometry is measured with Phenix against the
archive's own targets, and any outlier past the archive's bar is a
refusal; on the command line, geometry that could not be assessed is
also a refusal.

| input | CLI | server | what it is | status | without it |
|---|---|---|---|---|---|
| reflections | `--sf FILE` | `structure_factors` | merged observations with the free-R flag | required | refused. |
| restraint dictionary | `--libin FILE[,FILE...]` | `restraint_dictionary` | packaged with the model, and its bond orders compared with the model's formula | optional | the comparison does not run; nothing is packaged for it. |
| methods text | `--notes FILE ...` | `notes`, comma-separated | packaged, and used by the cross-file checks | optional | the cross-file checks report `UNCHECKED`. |
| account of the change | `--what-changed TEXT` | `what_changed` | one line written into the manifest saying what this iteration changed | optional, `--build-package` | the manifest carries no account. |
| deposited model | `--deposited-model FILE` | `deposited_model` | the archive's own coordinates for this entry; what the package changed outside its declared work is reported against them | optional, `--check-delivery` | listed under `not_assessed`: what the package altered outside its declared work was not checked. |
| intended component | `--intended-component CODE` | `intended_component` | the component the package meant to change; everything else is reported as unintended | optional, with `--deposited-model` | every change is reported. A code in neither model is a refusal. |
| map coefficients | `--maps FILE` | `maps` | as in section 1 | optional, `--check-delivery` | |
| model the maps came from | `--maps-model FILE` | `maps_model` | as in section 1 | optional, `--check-delivery` | |
| unmerged observations | `--unmerged FILE` | `unmerged` | as in section 5 | optional, `--check-delivery` | recorded as a note in the manifest's `inputs` record; listed under `not_assessed` as waived where declined. |
| refinement protocol | `--refinement-script FILE` | (not a parameter of `check_delivery`) | as in section 5 | optional, `--check-delivery` | recorded as a note in the manifest's `inputs` record; listed under `not_assessed` as waived where declined. |
| declines | `--decline NAME`, repeatable | `decline`, comma-separated | see "Declining an input" | `--check-delivery` only | nothing is recorded as waived. |
| accepted blockers | (no command-line form) | `accept_blocker`: `check=reason` or `check@site=reason`, comma-separated | accepts a `BLOCKER` the depositor resolves outside the coordinate file, recorded in the manifest with its reason. `check@site` accepts only findings at that location. A reason is required, so it cannot contain a comma. An acceptance that matches no finding raises. | optional, `check_delivery` only | every `BLOCKER` is a refusal. |
| geometry requirement | (always on) | `require_geometry`, default `true` | whether geometry that could not be assessed refuses the package | `check_delivery` only | with `false`, an unassessed geometry is recorded under `not_assessed` and does not refuse. |

`--build-package` passes only the model, `--sf`, `--libin`, `--notes` and
`--what-changed` to the checks. To record declines, a deposited-model
comparison or the unmerged data, run `--check-delivery` with them first.

A pass establishes that no unaccepted blocker was raised, that standard
geometry, where assessed, is within the archive's bar, and that what was
checked is recorded in the manifest beside the files. It does not
establish that the model is right or that the archive will agree. Read
`not_assessed` beside `refusals`: a manifest with no refusals can still
record that a comparison was not made.

## Differences between the command line and the server

| subject | command line | server |
|---|---|---|
| purpose of the input inspection | `deposit`, inside `--check-delivery` and `--build-package` | any of the four, through `check_deposition(purpose=...)` |
| declines | `--decline`, on `--check-delivery` only | `decline` on `check_deposition` and `check_delivery` |
| accepting a blocker | not available | `accept_blocker` on `check_delivery` |
| relaxing the geometry requirement | not available | `require_geometry=false` on `check_delivery` |
| refinement script in a delivery check | `--refinement-script` with `--check-delivery` | not a parameter of `check_delivery` or `check_deposition` |
| unmerged data in the deposition check | not read by the plain check | not a parameter of `check_deposition` |
| cycle budget default | omit `--max-cycles` | `improve(max_cycles=0)`; `end_to_end(max_cycles=-1)` |
| restraint generation | no action | `ligand_restraints` with `out_dir` |
| what-do-i-need | reads `--notes`; does not read `--reference-sequence` | reads neither notes nor a reference sequence |
