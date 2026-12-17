# What DepVerdict does

**This file is generated from the source by `scripts/gen_capabilities.py`. Do not edit it.** The counts below are read from the check registry, the policy's own tables, the command-line parser and the server module. The coverage figures are read from `bench/mutation_coverage.json`.

DepVerdict reads a crystallographic deposition before it is sent to the wwPDB, reports what would stop it or is wrong, and where the evidence supports a correction can apply one and judge the result. It never edits an input: every write goes to a new file, and every input is digested before a run and compared after.

| | |
|---|---|
| checks | **40** over **9** families |
| families | consistency, data, density, entity, format, geometry, ligand, metadata, numbers |

The counts in this table are in different units: registered checks, policy rows and decision branches. No sum of them is meaningful, and one capability can appear in more than one of them.

| operations in the policy table | **17** |
| of those, operations that write coordinates | **13** |
| of those, read-only operations that measure or propose | **4** |
| decision branches | **39** |
| checks constrained by a control that fails when the check is disabled | **40** of **40** |

## Severity, and what each level means for a depositor

| severity | rank | meaning |
|---|---|---|
| `BLOCKER` | 0 | the deposition system will reject the file, or the science is wrong |
| `REQUIRED` | 1 | a mandatory annotation is absent; the file itself is valid |
| `UPSTREAM` | 2 | about the model or the data, so the remedy is not an edit to the file |
| `WARNING` | 3 | likely a problem, or an inconsistency worth explaining |
| `UNCHECKED` | 4 | a statement about coverage: nothing was established either way |
| `INFO` | 5 | worth a glance, and the level at which a check states what it measured |

**`UPSTREAM` does not enter the file verdict.** A result carrying only upstream findings is READY and exits `0`, and reports separately that it points upstream. That is deliberate: the finding is about the experiment, not the file.

## The checks

### `consistency` (2)

| check | needs | what it measures |
|---|---|---|
| `consistency.ligand_provenance` | cif, notes | For each non-water HETATM component, finds clauses in the model's crystallisation details and in the accompanying text that name the component and a stage of the experiment (purification, crystallisation, cryoprotection, soaking), and compares the two stage sets. |
| `consistency.numbers_across_files` | cif, notes | Extracts wavelength, resolution, R-work and R-free from the accompanying text by pattern, sentence by sentence, and compares each with the model header. Handles paired statements in either order, percentages, 'from X to Y' history (the final value is compared) and differences introduced by words such as 'by'. |

What these do not establish:

- **`consistency.ligand_provenance`**: Does not interpret negation. A shared stage word is an overlap, not proof of agreement. No finding is emitted for a component that only one source attributes to a stage, or when the model's crystallisation details are empty while notes exist: in those cases nothing was compared and nothing is said. The UNCHECKED finding here does not set measured=False.
- **`consistency.numbers_across_files`**: A disagreement does not say which file is wrong. Agreement on the quantities found says nothing about quantities the patterns did not match. Only four quantities are read. The two UNCHECKED findings here do not set measured=False.

### `data` (6)

| check | needs | what it measures |
|---|---|---|
| `data.cell_and_symmetry` | mtz | Compares the space group and unit cell of the model with those of the reflection file. Space groups are compared as groups through gemmi's extended Hermann-Mauguin symbol, so aliases of one group (H 3 2 and R 3 2) agree and distinct settings of one number stay distinct. |
| `data.completeness` | mtz | Computes overall and outermost-shell completeness from the reflections against the unique set the cell and space group predict, to the resolution the deposition states, in 10 shells of equal reciprocal-space volume. |
| `data.free_set` | mtz | Locates the free-R flag column in the reflection file, reports its convention and the fraction of flagged reflections in the test set, and reports reflections carrying no flag, net of rows the source marks as non-observations in `_refln.status`. |
| `data.resolution` | mtz | Compares the high-resolution limit of the reflection file with the resolution stated in the model header, treating the two directions as different facts. |
| `data.resolution_supported` | mtz | Reads the reflection data as a signal profile. In order: (1) per-shell CC-half from `_reflns_shell.pdbx_CC_half` where stated; (2) otherwise a Friedel-mate intensity correlation between I(+) and I(-) in the reflection file, which is not a CC-half and is excluded from this decision and from the CC* conversion; (3) otherwise mean I/sigma in 10 shells of equal reciprocal-space volume from merged intensities. CC* is printed beside each CC-half. |
| `data.structure_factors_supplied` | nothing | Reports that no reflection file was read, because an X-ray deposition requires experimental data (wwPDB Policies and Processing Procedures, Section A, v5.5, section 1, cited in the finding). |

What these do not establish:

- **`data.cell_and_symmetry`**: A cell within tolerance does not establish that the reflection file is the one the model was refined against. The cell tolerance is a fixed figure, not derived from the data.
- **`data.completeness`**: That the limit should be moved; paired refinement decides. Computed from reflections, not read from `_reflns.percent_possible_obs`, so the journal triggers, which apply to the stated processing figure, are a pointer only. The target is the package's default, which a caller can override: 99 is the median of 200 archive entries, which is why the level is UPSTREAM and not a file severity.
- **`data.free_set`**: Cannot detect a test set that was regenerated after refinement: the file looks the same. Without `_refln.status` the unflagged count is an upper bound. The fraction is of flagged reflections, not of all rows. The '5 to 10 per cent' figure in the text is a stated norm, not a tested bar.
- **`data.resolution`**: Agreement of two numbers is not a statement about the measurements behind them; data.resolution_supported and data.completeness address that. Over 174 paired cohort entries, 18 differ beyond the tolerance, all in the data-extends-beyond direction.
- **`data.resolution_supported`**: Where the cutoff should be, in any branch; it recommends no number and points to paired refinement. The 0.3 floor is stated in the finding as a convention that the cited paper does not support. Amplitudes are not used. Mean I/sigma below 2 is ordinary where the cut was made on CC-half. This is the only check in MODEL_AWARE_CHECKS, so a measured INFO from it gives model_state NO_OBJECTION.
- **`data.structure_factors_supplied`**: Cannot distinguish a file not passed to the run from a file the depositor does not have; the evidence says so. Five registered checks declare the reflection-file requirement.

### `density` (1)

| check | needs | what it measures |
|---|---|---|
| `density.unsupported_atoms` | maps | Samples the 2mFo-DFc map at every non-hydrogen atom and classifies each residue by which atoms fall below a bar measured from this map's own empty space: no main-chain density, a wholly unsupported side chain, or a partly unsupported one. Reports counts and does not act. |

What these do not establish:

- **`density.unsupported_atoms`**: Reports and does not decide what to do; the action depends on what the component is. Not a real-space outlier statistic: it does not compare a residue with its peers.

### `entity` (7)

| check | needs | what it measures |
|---|---|---|
| `entity.atom_connectivity` | cif, ccd | Compares each residue's modelled heavy-atom names, per alternate conformation, with the bond graph of its component in the Chemical Component Dictionary, and reports a heavy atom that has no bonded path through the modelled atoms to the rest of its fragment (an interior hole, which a truncation cannot produce). Leaving atoms are excluded from the dictionary set. |
| `entity.chain_connectivity` | cif | For every pair of residues the file itself places at consecutive ordinals of one polymer entity (`_atom_site.label_seq_id` into `_entity_poly_seq`), measures the separation of the two named link atoms (C to N for peptides, O3' to P for nucleic acids) over compatible altlocs, and reports peptide pairs that are not at covalent separation. |
| `entity.chains_grouped` | cif | Asks whether chains that are copies of one protein are declared as more than one entity. Chains with at least 10 amino acids are clustered by sequence identity, compared by residue number where numbering is available, and the clusters are compared with the protein entities in `_entity_poly`. |
| `entity.reference_sequence` | reference_sequence | Compares the modelled residues of each chain against an external reference sequence supplied as FASTA, which is the only comparison that can see a deposition whose SEQRES and coordinates agree with each other and are both wrong. Every offset placing the chain inside the reference is scored and conflicts are classified by whether X-ray density can separate the pair. |
| `entity.seqres_present` | cif | Checks that the file carries a declared polymer sequence (SEQRES equivalent), without which a disordered residue cannot be told from one never in the construct. |
| `entity.seqres_vs_modelled` | cif | For each polymer entity, compares the declared sequence length with the residues modelled in the best-covered chain of that entity (via pdbx_strand_id), counting interior gaps only where a numbering jump coincides with a broken peptide link. |
| `entity.tag_declared` | cif | Notes when a declared polymer sequence contains a recognisable expression tag or protease site, so the depositor confirms it matches the construct crystallised. |

What these do not establish:

- **`entity.atom_connectivity`**: Not a completeness check: reports no count of absent atoms. Blind to a single absent ring atom, because a ring has two paths. Waters are skipped. A code absent from the local dictionary copy is unknown, not wrong. The archive publishes no criterion for this state.
- **`entity.chain_connectivity`**: Asserts nothing about bond quality and nothing about a numbering gap: a pair flanking an unmodelled region is not asked about. No bar exists for the nucleic link. The bar is the package's own and empirical; the archive publishes none. Because any unclassified pair emits UNCHECKED, a model containing nucleic acid makes this check contribute an INCOMPLETE verdict.
- **`entity.chains_grouped`**: A sequence comparison cannot establish that the archive will reject the entity assignment. Paralogues in large assemblies are legitimately separate entities, hence WARNING above 8 entities or for non-identical chains. Entities whose chains are all shorter than 10 residues are not compared and are counted in the evidence. Nucleic-acid entities are not examined.
- **`entity.reference_sequence`**: Does not decide which is right. The reference may be a different construct carrying a tag, a truncation or a deliberate substitution. A multi-record FASTA is concatenated into one sequence. The alignment is a single ungapped offset, so an insertion or deletion relative to the reference is not modelled.
- **`entity.seqres_present`**: Tests the presence of the tag, not its content: a tag present with a null value returns a row and silences the check. The non-canonical `pdbx_seq_one_letter_code` is not consulted here, although entity.chains_grouped and entity.tag_declared accept it.
- **`entity.seqres_vs_modelled`**: Compares lengths, not residue identities. A pair whose peptide link cannot be measured keeps the author-numbering reading, and no bar exists for the nucleic O3' to P link. The WARNING fires on 3 of 200 released entries.
- **`entity.tag_declared`**: Absence of a finding is not evidence that no tag is present: four literal motifs are searched and nothing else. Does not check whether the tag is modelled.

### `format` (6)

| check | needs | what it measures |
|---|---|---|
| `format.archival_entry` | cif | Notes when the model is an entry already in the PDB archive, so that findings about annotations which older entries predate are read as history rather than as defects. |
| `format.duplicate_category` | cif | Scans the raw mmCIF text per data block for a category whose items appear in more than one non-contiguous run (items interrupted by another category, then resumed), the state left when a refinement appends its restraint dictionary to its own coordinate output. Lines inside a semicolon-delimited text field are skipped. |
| `format.entry_id` | cif | Checks that `_entry.id` exists and equals the name of the first `data_` block, by regular expression over the raw text. |
| `format.occupancy` | nothing | Reads the occupancy of every atom in model 1 (protein, ligand, water and hydrogen) and reports unphysical values, plus groups of two or more alternate conformers whose occupancies do not sum to one. |
| `format.parses` | nothing | States whether gemmi parsed the coordinate file into a structure with at least one model, and if so reports the chain count, atom count and space group. |
| `format.tls_needs_anisou` | cif | Detects a header that states TLS groups while the atoms carry no anisotropic displacement parameters, a state in which it is ambiguous whether the B factors are residual or total. |

What these do not establish:

- **`format.archival_entry`**: Does not verify the accession against the archive. The pattern is syntactic.
- **`format.duplicate_category`**: Says nothing about the coordinates, which are not at issue. The same category in two different data blocks is not reported. The basis for BLOCKER is one observed upload refusal quoted in the finding text ('Duplicate category name chem_comp'), not a published rule.
- **`format.entry_id`**: Reads only the first data block and a non-looped `_entry.id` on one line.
- **`format.occupancy`**: A single partially occupied conformer is legitimate and is not summed or reported. Says nothing about hydrogens at occupancy 1. The altloc key omits the insertion code.
- **`format.parses`**: A successful parse is not a statement that the file is valid for deposition.
- **`format.tls_needs_anisou`**: Does not decide which repair is right (write the TLS contribution in, or remove the records). That is delegated to the diagnose-tls tool. One anisotropic row is enough to silence it, so partial coverage of atoms is not examined. The refusal by the standalone validation service is stated in the finding as an observation from one submission.

### `geometry` (1)

| check | needs | what it measures |
|---|---|---|
| `geometry.close_contacts` | nothing | Two arms. The local arm counts symmetry-aware pairs of non-bonded heavy atoms closer than 2.2 A, the distance at which the wwPDB validation report records a too-close contact, after excluding hydrogens, intra-residue pairs, the polymer bond and its 1-3 pairs, pairs between different altlocs, links declared in `_struct_conn` (or LINK/SSBOND), an atom against its own symmetry image, and residues on a special position. |

What these do not establish:

- **`geometry.close_contacts`**: Says nothing about acceptability or depositability. The local count is a lower bound: hydrogens are not placed and intra-residue pairs are excluded wholesale. Against the archive's own annotation for 200 released entries it recovers 629 of 684 listed pairs and reports 89 pairs the lists do not name.

### `ligand` (11)

| check | needs | what it measures |
|---|---|---|
| `ligand.atom_names` | nothing | Compares each ligand instance's atom names and elements with the dictionary definition of its component, and reports dictionary heavy atoms that are not modelled, after removing those explained by a covalent linkage (a glycosidic bond replacing O1, a peptide bond replacing OXT). |
| `ligand.bond_order_consistency` | nothing | Compares the hydrogen count implied by the bond orders a restraint dictionary declares (valence minus bond orders per heavy atom, with formal charge and multiple valence states for P, S, Se and halogens) with the hydrogen count in the formula the deposition states in `_chem_comp.formula`. A wrong bond order changes hydrogens and not heavy atoms, so no other check sees it. |
| `ligand.chirality` | nothing | For each ligand instance and each alternate conformer separately, computes the signed chiral volume over three named neighbours at every stereocentre the dictionary declares, in the model and in the dictionary's own reference conformer, and reports centres with the opposite sign and centres modelled as planar. Substituents the component's own graph makes interchangeable are excluded from the sign comparison. |
| `ligand.component_known` | nothing | Looks each modelled component code up in the local Chemical Component Dictionary and reports codes that are absent or obsolete. The severity of an absence depends on the age of the dictionary copy, read from its content. |
| `ligand.declared_as_entity` | cif | Checks that each modelled ligand component has a `_chem_comp` row and a `_pdbx_entity_nonpoly` row. Components the file itself assigns to a polymer or branched entity (through label_entity_id and `_entity.type`) are excluded from the second test. |
| `ligand.declared_link` | nothing | Measures every link the model declares, in `_struct_conn` or in LINK and SSBOND records, against its coordinates: whether both named atoms are modelled and whether they sit at bonding distance. The converse of ligand.undeclared_link, and the same measurement the orchestration state records as `declared_links_not_bonded`. |
| `ligand.inventory` | nothing | States what is modelled: every non-polymer, non-water component instance with its heavy-atom count, occupancies and mean B. Instances come from depverdict.ligand.inventory, which selects by HETATM flag and by name so a ligand with a lost flag is still found. |
| `ligand.occupancy` | nothing | Reports a ligand instance whose heavy atoms carry more than one distinct occupancy (rounded to 0.01) with no alternate conformation, the signature of per-atom occupancy refinement on a single conformer. |
| `ligand.placeholder_code` | nothing | Reports a component code that says the compound was not identified. |
| `ligand.restraint_coverage` | nothing | Asks whether the refinement program will know each ligand: looks each component code up in the CCP4 monomer library. |
| `ligand.undeclared_link` | nothing | Finds ligand heavy atoms at covalent bonding distance from an atom of a non-ligand residue, symmetry copies included, with no matching `_struct_conn` row. This is how a covalent inhibitor or a glycan reaches an annotator as an unexplained short contact. |

What these do not establish:

- **`ligand.atom_names`**: A missing atom is not an error on its own: disorder is ordinary. Says nothing about density support. Components absent from the dictionary and placeholder codes are skipped here. Metals have no covalent radius in the table, so coordination is not treated as linkage.
- **`ligand.bond_order_consistency`**: A dictionary cannot be checked against itself; a component with one description is reported as unverified. A difference that survives equal formal charge may be a wrong bond order, a tautomer or an unusual valence, and is not decided here. Against each code's CCD formula, 57 of 34,680 decided monomer-library comparisons differ at equal formal charge.
- **`ligand.chirality`**: Not a CIP (R/S) assignment. A sign disagreement inherits every defect of the dictionary; the planar arm does not. An anomeric carbon takes its third substituent from the next residue and carries no verdict in a per-residue graph. 12 of 200 released entries carry a chirality outlier in the archive's own reports, which is why neither arm blocks.
- **`ligand.component_known`**: An absence is evidence about the local copy first: a component released after the copy was built is indistinguishable from one that does not exist, and the evidence names the file, its build date and its age. Placeholder codes are skipped here.
- **`ligand.declared_as_entity`**: Presence of the rows, not their content. When `_chem_comp` is wholly absent the non-polymer entity test is not run. Without the polymer exclusion the second test warns on 34 of 200 released entries, none of which names a genuine non-polymer entity.
- **`ligand.declared_link`**: Hydrogen bonds, salt bridges, mismatched base pairs and modified-residue rows are counted and not judged. A metal contact between 3.2 and 4.0 A reads as long, is named in the evidence and is not judged. The orchestration state's own call does not pass the `covale_*` row ids, so those links are judged here and not counted by the loop. Whether a link at bonding distance joins the chemically right atoms is not examined. A PDB-format model converted here carries an absent atom's name as unknown, so the finding names the residue and not the atom. The 0.6 A and 4.0 A bars are this package's own. The stretched-disulfide window, 0.88 A past the sulfur radii sum (2.98 A), is the cohort's longest declared disulfide, 2.880 A, plus a 0.1 A margin of this package's choosing. Over the 200-entry released cohort it raises no BLOCKER and 2 stretched-disulfide warnings (bench/measure_declared_link_cohort.py, bench/declared_link_cohort.json).
- **`ligand.inventory`**: An inventory is not a judgement on any ligand. A modified residue inside a chain is listed as a ligand on purpose.
- **`ligand.occupancy`**: Zero and above-one occupancies are not reported here; they belong to format.occupancy, which reads every atom.
- **`ligand.placeholder_code`**: The set is a fixed list of eight codes. A code that is not in the dictionary at all is left to ligand.component_known.
- **`ligand.restraint_coverage`**: Presence in the library is not correctness of the restraints; bond orders are the subject of ligand.bond_order_consistency. The no-library case is INFO, so it does not make the run INCOMPLETE and does not set measured=False.
- **`ligand.undeclared_link`**: Does not decide whether the contact is a real covalent bond or a modelling error. Ligand-to-ligand contacts are skipped. A declared link is matched on the full address of both partners and on the symmetry relation its record states, so a link declared for one copy of a ligand does not stand for another copy; a record whose partners carry no author chain and residue number is matched by component and atom name. The alternate location is not part of the address. Metal coordination is not examined. LINK records of a PDB-format model are read as declarations, as `_struct_conn` rows are. The reactive-group note reads each component's connectivity from the CCD, so a component the CCD here does not hold, or one the scan cannot read, is not scanned and is named.

### `metadata` (3)

| check | needs | what it measures |
|---|---|---|
| `metadata.ion_provenance` | cif | For each non-water HETATM component, searches the recorded crystallisation conditions (`_exptl_crystal_grow.pdbx_details`) and the accompanying notes for a name of that component, because density cannot distinguish species one or two electrons apart (sulfate and phosphate) and the identity has to come from what was in the drop. |
| `metadata.method_scope` | cif | States when `_exptl.method` is not X-ray, so that X-ray-specific annotation is not demanded of an entry that cannot carry it. |
| `metadata.required_fields` | cif | Checks seven annotations that live in a notebook or image header rather than in program output: source organism, expression host, crystallisation conditions, wavelength, beamline, detector, collection temperature. Each is satisfied by a non-null value in any of its listed tags. Emits a coverage line partitioning the seven into present, missing, not applicable and not evaluated. |

What these do not establish:

- **`metadata.ion_provenance`**: A substring match of a component name in the conditions is not proof that the modelled species is the right one. A code absent from the name table is not evidence its source is absent. The match is a lower-cased substring test, not a token match.
- **`metadata.method_scope`**: Nothing here validates non-X-ray metadata. Neutron, fibre and powder diffraction are outside scope because the test is on 'X-RAY' alone.
- **`metadata.required_fields`**: The severity rule is that an item absent from any released entry cannot be REQUIRED. Over 200 released entries, expression host is absent in 7 of 200, crystallisation conditions in 16 of 200 and wavelength in 13 of 200; no count is stated for beamline, detector or temperature. A FASTA-header organism is a candidate and never satisfies the requirement.

### `numbers` (3)

| check | needs | what it measures |
|---|---|---|
| `numbers.atom_counts` | cif | Compares `_refine_hist.pdbx_number_atoms_protein` (and, separately, `pdbx_number_atoms_nucleic_acid`) with a count from the coordinates: non-hydrogen atoms, waters excluded, HETATM excluded except 16 listed modified amino acids, counted once per atom name, with the every-altloc count computed alongside. |
| `numbers.header_freshness` | nothing | Compares file modification times: a supplied validation report that is older than the coordinate file does not describe it. |
| `numbers.r_factors` | cif | Reads R-work and R-free from `_refine` and tests two relations between them that need no reference data: R-free not exceeding R-work, and the size of the gap. |

What these do not establish:

- **`numbers.atom_counts`**: Counting conventions vary across the archive, so a small difference is treated as noise. A match does not establish that other header statistics are current. Residue kind comes from gemmi's tabulated residues plus a fixed list of 16 modified amino acids.
- **`numbers.header_freshness`**: Silence is not a statement that a report is current: nothing is emitted when no report-named file is supplied. Modification time is reset by copying or unpacking, so the comparison can be wrong in either direction. Report content is not read.
- **`numbers.r_factors`**: No expectation of R-free against resolution is applied, deliberately, because no sourced reference distribution is available offline. Does not recompute R from the data, so a header copied from another model is not detected. A missing R is WARNING, not REQUIRED. The 0.010 and 0.080 bars are fixed figures, not derived from a reference distribution.

A check whose declared input is absent is reported `UNCHECKED` and named in the coverage line. It is never read as a pass.

## The operations

| operation | writes coordinates | claims | route | `sf` carries |
|---|---|---|---|---|
| `geometry.apply` | yes | restraint | covalent_geometry | coefficients |
| `geometry.declash` | yes | conformation | declash | observations |
| `geometry.idealise` | yes | conformation | planarity | coefficients |
| `geometry.plane` | yes | restraint | planarity | coefficients |
| `geometry.rotamer` | yes | conformation | rotamer_by_density | coefficients |
| `ligand.identify_component` | no | measures only, moves no atom | component_identity | observations |
| `ligand.rebuild_hand` | yes | declared_composition | ligand_hand | observations |
| `link.resolve_flagged_angle` | no | measures only, moves no atom | link_angle | observations |
| `molprobity.gate` | no | measures only, moves no atom | pre_write_gate | observations |
| `protein.fix_ca_hand` | yes | declared_composition | ca_hand | observations |
| `real_space.apply_fits` | yes | conformation | real_space_refit | observations |
| `refine.external.solve` | yes | restraint | covalent_geometry_by_refinement | observations |
| `refine.place_waters` | yes | conformation | place_waters | coefficients |
| `refine.refmac` | yes | refinement | baseline_refinement | observations |
| `sidechain.residue_evidence` | no | measures only, moves no atom | sidechain_evidence | observations |
| `sidechain.truncate` | yes | deletion | sidechain_truncation | observations |
| `solvent.prune` | yes | deletion | prune_solvent | coefficients |

**`geometry.apply`** (`depverdict.geometry.fix.apply`)

Moves a bond, angle or plane toward the restraint library's ideal. It asserts that a measured value should sit at its ideal, and nothing about where the group belongs. At a standard amino acid inside a polymer a bond or angle is corrected by refining the residues within two of it, stopping short of any residue that is not a standard amino acid, against the map (coot-mini-rsr at 0.3 of its default map weight). The density at every moved atom is recorded and is not a condition. On a driver cycle the refinement is applied wherever the engine ran and the cycle's judge keeps it only where every targeted restraint's |Z| against the library is lower, no restraint of the zone and no peptide-link restraint of the zone and its two junctions goes from inside COLLATERAL_Z to past it, at most 2 contacts at the moved atoms, symmetry mates included, are new or deeper by more than 0.1 A, and the clashscore and the rotamer outliers are no worse. On a call no judge follows (fix_geometry, --fix-geometry) the operation refuses a zone whose target does not reach TARGET_Z, which pushes a restraint or peptide-link restraint past COLLATERAL_Z, or which worsens a contact past the clash bar, symmetry mates included. A declared covalent, disulfide, metal or unknown-type link at any residue of the zone, whatever the partner, and an engine that cannot run, leave the operation not run. The zone route has not been judged by the validation service and the catalogue marks it unvalidated. Elsewhere the move is rigid and the condition is that the density support must not get worse.

- does not establish: Where the group belongs. Six catalogue rows share this callable (geometry.angle, bond, tau, idealise, flip, rotamer), and the catalogue labels tau, idealise, flip and rotamer as claim `conformation`.

**`geometry.declash`** (`depverdict.geometry.declash.resolve`)

refits the side chains a close contact licenses a move for, one refit per residue rather than per contact, and judges the result on the targeted contacts shrinking and on MolProbity's clashscore and rotamer per cent, none of which the refit optimises

**`geometry.idealise`** (`depverdict.geometry.fix.apply`)

regularises one residue's internal geometry onto the restraint library's ideal, which is how a planarity outlier is addressed.

**`geometry.plane`** (`depverdict.geometry.fix.apply`)

projects a protein side chain's planar groups onto their best-fit planes, holding the main chain.

**`geometry.rotamer`** (`depverdict.geometry.fix.apply`)

substitutes a library rotamer at a side chain this package's own evaluator calls an outlier, where a library mode puts the weakest side-chain atom in better density than the modelled conformation and the writer's own evidence test finds every moved atom in ordered density afterwards.

**`ligand.identify_component`** (`depverdict.ligand.identify.identify_for_policy`)

identifies the component whose atom names are the ones modelled, by comparing the modelled name set against the restraint libraries.

**`ligand.rebuild_hand`** (`depverdict.ligand.hand.rebuild_hand`)

rebuilds a component's centres modelled at the opposite hand to its declared definition, from that definition, holding every atom the inversion does not move and any covalently linked atom, with the torsions of the moved atoms chosen on the map, and refines.

**`link.resolve_flagged_angle`** (`depverdict.geometry.link.resolve_flagged_angle`)

Resolves an inter-residue angle to the monomer library's LINK target and reports the ideal, the sigma and the Z. It moves nothing: the rotation the angle route performs walks one component's bond graph, and the fragment to move lies in the other residue.

**`molprobity.gate`** (`depverdict.validate.molprobity.gate`)

Compares clashscore and rotamer outlier per cent either side of a coordinate write and refuses a model on which either rose. Neither quantity is optimised by any operation here, so they can judge one.

- does not establish: That the model is better. The catalogue's gate row (gate.molprobity_write) names another function of the same module, verdict_for_write.

**`protein.fix_ca_hand`** (`depverdict.geometry.ca_hand.fix_ca_hand`)

corrects a standard residue whose CA reads the D hand: HA and the side chain reflected through the plane of N, CA and C, or the side chain built from the library at a rotamer, chosen on the map, then refines.

**`real_space.apply_fits`** (`depverdict.geometry.real_space.apply_fits`)

Searches side-chain torsions continuously against 2mFo-DFc. It asserts that the atoms belong somewhere else, so the recipient site has to support the move in absolute terms.

- does not establish: That a flag will clear: the default route table records none of this route's applied refits clearing a flag, on 1 structure.

**`refine.external.solve`** (`depverdict.refine.external.solve`)

Refines under the report's own target and sigma for each flagged angle, written as REFMAC external restraints, with a control arm carrying none, so that a correction the control also reaches is not credited to the restraint. It asserts that an angle should sit at the value the archive states for it, which is a claim about a measured value and not about where the group belongs.

- does not establish: That the refinement clears a flag: the default route table records 0 applied and no clearance rate for its route, and the catalogue marks the row `unvalidated`.

**`refine.place_waters`** (`depverdict.refine.place_waters.place`)

places an ordered water at each unmodelled positive mFo-DFc lobe at hydrogen-bonding distance from a donor or acceptor, with no close contact and a lobe the size of one atom.

**`refine.refmac`** (`depverdict.refine.refmac.run`)

refines the whole model against the observations under the standard restraints.

**`sidechain.residue_evidence`** (`depverdict.geometry.sidechain.residue_evidence`)

The per-atom density profile in bond order, whether it decays outward, whether the side chain is a ring closing on the main chain, what else is in the pocket, and a recommendation derived from those.

**`sidechain.truncate`** (`depverdict.geometry.sidechain.truncate`)

Removes the side-chain atoms beyond a named one, which is a claim that those atoms were not observed. Neither the operation nor the decision tree chooses the cut point.

- does not establish: That the atoms should be removed. The policy table and the catalogue row sidechain.truncate both label the claim `deletion`. Default route table: 151 applied, cleared None.

**`solvent.prune`** (`depverdict.refine.run.review_waters`)

triages every ordered water against its own neighbours and, when a map is given, against 2mFo-DFc and mFo-DFc sampled at each site, then writes a copy with the unsupported ones removed.

## The decision branches

Each branch asks one question of the state record and returns a recommendation, a no-operation with its reason, or a statement that it does not apply. A branch that fires names the measurement it fired on.

| branch | scope | the question it asks |
|---|---|---|
| `R01_residue_identity_is_not_settled` | row | Question: "Is this residue's identity settled?" |
| `R21_no_branch_decided_this_row` | row | Question: "Did anything here decide this row?" The catch-all. |
| `R02_segment_is_mobile` | row | Question: "Does this flag sit in a segment that is mobile rather than misplaced?" |
| `R03_segment_is_misplaced` | row | Question: "Does this flag sit in a segment that is misplaced rather than mobile?" |
| `R04_segment_signatures_do_not_separate` | row | Question: "Do the two segment signatures disagree, or is the comparison invalid?" |
| `R08_truncation_is_not_available_on_this_residue` | row | Question: "Can this side chain be truncated at all?" |
| `R09_profile_does_not_decay_outward` | row | Question: "Does support decay along this side chain, so that a truncation point exists?" |
| `R10_truncation_is_a_depositor_decision` | row | Question: "Does the evidence support a truncation, and whose call is it?" |
| `R05_real_space_gap_cannot_be_computed` | row | Question: "Can the gap from this residue to the outlier bar be computed at all?" |
| `R06_gap_is_beyond_what_a_refit_reaches` | row | Question: "Is this residue further from the bar than a refit has been measured to reach?" |
| `R11_side_chain_evidence_was_not_supplied` | row | Question: "Is there a per-atom profile for this side chain?" |
| `R07_gap_is_within_what_a_refit_reaches` | row | Question: "Is this residue close enough to the bar that a refit could clear it?" |
| `S09_backbone_geometry_goes_to_a_restrained_refinement` | row | Is this covalent outlier in the main chain? |
| `R12_angle_spans_a_peptide_bond` | row | Question: "Does this angle lie in two residues?" |
| `R14_the_density_refuses_this_correction` | row | Question: "Does the density support moving these atoms?" |
| `R15_geometry_correction_is_indicated` | row | Question: "Is this a per-monomer restraint outlier this package corrects?" |
| `R22_a_flagged_bond_with_no_ceiling_is_still_a_bond_to_correct` | row | Is this a report-flagged bond inside one residue for which no best-case figure was computed? |
| `R23_a_planarity_outlier_is_regularised` | row | Is this a planarity outlier the library defines? |
| `R16_no_density_evidence_for_a_coordinate_edit` | row | Question: "Is there density evidence for an edit that would move atoms here?" |
| `R18_this_class_has_no_operation` | row | Question: "Does any operation in the catalogue address this flag class?" |
| `R19_the_route_needs_more_than_one_copy` | row | Question: "Does the route for this class need a consensus across copies, and are there any?" |
| `R20_the_route_has_no_independent_measurement` | row | Question: "Has the route for this class ever been judged by something that did not select it?" |
| `S01_no_class_was_measured` | state | Question: "Did anything measure the validation flags at all?" |
| `S02_measured_and_the_set_is_empty` | state | Question: "Was every class measured and did every one come back at zero?" |
| `S12_refine_first_when_the_displacement_model_can_be_reproduced` | state | Can the whole model be refined by standard procedure and the result judged on the free set? |
| `S03_the_judge_could_not_be_run` | state | Question: "Is the instrument that judges a coordinate write available?" |
| `S04_unmodelled_density_was_sampled_at_the_atoms` | state | Question: "Was unmodelled positive difference density measured away from modelled atom centres?" |
| `S00_standard_geometry_without_a_report` | state | Question: "Is standard geometry measured, and does it carry a fixed-target outlier, when no validation report has been read?" Reads the package's own standard-geometry section and proposes bond corrections built from its fixed-target rows. |
| `S05_unmodelled_density_means_a_missing_atom` | state | Question: "Is there positive difference density where no atom is modelled?" |
| `S18_a_c_alpha_read_at_the_d_hand_is_corrected_to_its_declared_hand` | state | Does a standard residue's C-alpha read the hand opposite to the one its monomer library entry declares? |
| `S07_correct_the_angles_under_the_report_s_own_targets` | state | Question: "Are there report-flagged angles a refinement under the report's own targets would address?" Builds a target set for a REFMAC refinement restrained to each angle's report mean and sigma. |
| `S13_flagged_angles_off_the_protein_wait_for_the_protein` | state | Are there report-flagged angles on a ligand or other non-polymer residue that a refinement under the report's own targets would address? |
| `S17_a_ligand_centre_at_the_opposite_hand_is_rebuilt` | state | Is a component modelled at the opposite hand to its declared definition at a declared centre? |
| `S16_an_undeclared_ion_its_own_difference_density_refutes_is_removed` | state | Is there a modelled ion the depositor did not declare structural whose own difference density refutes it? |
| `S11_a_clashing_water_the_density_does_not_support_is_removed` | state | Are there report-flagged ordered waters or crystallization additives whose site is empty once they are removed? |
| `S15_ordered_waters_at_unmodelled_difference_density` | state | Is there unmodelled positive difference density where an ordered water would sit? |
| `S08_relieve_the_close_contacts_the_data_licenses` | state | Are there report-flagged close contacts a licensed side-chain refit would relieve? |
| `S14_rotamer_outliers_measured_here_go_to_the_density` | state | Did this package's own evaluator find rotamer outliers that a library rotamer could replace where the density supports it? |
| `S10_the_refinement_cannot_reproduce_this_b_treatment` | state | Can a refinement here reproduce the model's own displacement treatment? |

### When each fires, and what it then returns

**`R01_residue_identity_is_not_settled`**

- fires when: sequence.settled_to_seqid is present, the row has a parseable residue number, and that number is greater than the settled number. Applies to every flag class.
- returns: NOT APPLICABLE.

**`R21_no_branch_decided_this_row`**

- fires when: Always, when no earlier row branch returned a result. Under the defaults that includes: plane rows to which the library correction does not apply; and bond and angle rows that fall out of R15 and R22 when a map was read.
- returns: NO VERDICT; counted in coverage.rows_reaching_no_branch.

**`R02_segment_is_mobile`**

- fires when: The row's chain/number lies in a segment whose verdict, re-derived in policy._segments, is MOBILE: b_multiple >= 2.0, excursion ratio < 1.5, and |local sd ratio - 1| <= 0.2.
- returns: NO OPERATION: the flag is treated as a correct description of disorder.

**`R03_segment_is_misplaced`**

- fires when: Segment verdict MISPLACED: b_multiple < 2.0, finite excursion ratio >= 1.5, sd ratio within 0.2 of 1.
- returns: NOT APPLICABLE: the answering operation is a rebuild and the package has no controlled one.

**`R04_segment_signatures_do_not_separate`**

- fires when: The row lies in a segment whose re-derived verdict is UNDECIDED, NOT COMPARABLE, BOTH SIGNATURES or NEITHER SIGNATURE.
- returns: UNDECIDED.

**`R08_truncation_is_not_available_on_this_residue`**

- fires when: kind == rsrz and sidechain_evidence[where].ring.ring is true.
- returns: NOT APPLICABLE.

**`R09_profile_does_not_decay_outward`**

- fires when: kind == rsrz and sidechain_evidence[where].monotonic.monotonic_outward is exactly False.
- returns: UNDECIDED.

**`R10_truncation_is_a_depositor_decision`**

- fires when: kind == rsrz and sidechain_evidence[where].recommendation.action == "truncation_candidate".
- returns: DEPOSITOR DECISION, naming operation sidechain.truncate and route sidechain_truncation with keep_through and remove_would_be. No catalogue id; never driven.

**`R05_real_space_gap_cannot_be_computed`**

- fires when: kind == rsrz and (a) the row carries no RSRZ value, or (b) rsr_per_rsrz.by_type has no entry for the row's residue type.
- returns: NO VERDICT in both arms.

**`R06_gap_is_beyond_what_a_refit_reaches`**

- fires when: kind == rsrz, a gap exists (rsrz > 2.0 with a calibration), and gap_rsr = (rsrz - 2.0) * rsr_per_rsrz[type] > refit reach (0.0095 unless the record supplies refit_reach.rsr_median).
- returns: NO OPERATION.

**`R11_side_chain_evidence_was_not_supplied`**

- fires when: kind == rsrz and the row's `where` is not a key of sidechain_evidence. It is ordered before R07, so a within-reach row with no side-chain profile stops here.
- returns: NO VERDICT.

**`R07_gap_is_within_what_a_refit_reaches`**

- fires when: kind == rsrz, a gap exists and gap_rsr <= refit reach, and no earlier branch fired: that requires side-chain evidence present, not a ring, not non-monotonic, not a truncation candidate.
- returns: RECOMMEND real_space.apply_fits (catalogue id real_space.torsion_refit, route real_space_refit), kwargs.targets = [[chain, seqid]]; kwargs left empty with a reason when `where` does not parse or carries an insertion code. rank_within_route = (reach - gap_rsr) / reach.

**`R12_angle_spans_a_peptide_bond`**

- fires when: kind == angle and the row's spans_a_peptide_bond is truthy.
- returns: NO OPERATION, naming link.resolve_flagged_angle and route link_angle, and quoting library_ideal, library_sigma, observed and z_library when the row carries them. A second justification (|z| >= 5.0) is added only when it holds.

**`R14_the_density_refuses_this_correction`**

- fires when: The row carries a density dict whose worst_fall_sigma > MAX_FALL_SIGMA (0.30), and the row does not carry standard_polymer_residue True, the geometry writer's own classification (geometry.fix.standard_polymer_residue) that the state record stamps on each covalent-geometry row.
- returns: NO OPERATION.

**`R15_geometry_correction_is_indicated`**

- fires when: kind is angle or bond, the row does not span a peptide bond, and its atoms are not all main-chain atoms. Arm 1: still_past_the_report_s_bar is False. Arm 2: library_correction_applicable is True AND ceiling_against_report is not None AND |ceiling| <= CEILING_CLEARS_Z (4.0) AND (the row carries standard_polymer_residue True OR no worst_fall_sigma on the row OR it is <= 0.30) AND (the row carries a density score OR a map was read for the state).
- returns: Arm 1: NO OPERATION. Arm 2: RECOMMEND geometry.apply, catalogue id geometry.angle or geometry.bond by class, route covalent_geometry, rank_within_route = (4.0 - |ceiling|) / 5.0, kwargs always empty with arguments_not_built_because set. Otherwise nothing and the row continues to R22.

**`R16_no_density_evidence_for_a_coordinate_edit`**

- fires when: kind is angle or bond, not spanning a peptide bond, the row carries no density.worst_fall_sigma, AND state maps_used is not a MEASURED node with a value.
- returns: NO VERDICT.

**`R18_this_class_has_no_operation`**

- fires when: operations_for[row class] is empty. Under the fallback table that is ramachandran.
- returns: NOT APPLICABLE.

**`R19_the_route_needs_more_than_one_copy`**

- fires when: kind == rotamer and n_chains is not None and n_chains <= 1, where n_chains is len(model.chains) counting every chain in the model including solvent and ligand chains.
- returns: NOT APPLICABLE.

**`R20_the_route_has_no_independent_measurement`**

- fires when: The class has at least one operation and every route behind those operations (via ROUTE_OF_OPERATION) has clearance rate None in the route table in use. Under the defaults: rotamer (rotamer_ncs) and clash (flip and declash).
- returns: UNDECIDED.

**`S01_no_class_was_measured`**

- fires when: None of the 7 classes (ramachandran, rotamer, rsrz, clash, bond, angle, plane) resolves to a measured value under validation_flags.
- returns: NO VERDICT.

**`S02_measured_and_the_set_is_empty`**

- fires when: All 7 flag classes resolve to a value and the sum of the values is 0.
- returns: NO OPERATION.

**`S03_the_judge_could_not_be_run`**

- fires when: independent_quality.clashscore is absent from the record or is a NOT MEASURED node. The record's own reason is quoted when present.
- returns: NO VERDICT. It does not suppress any RECOMMEND; those carry precondition.status COULD NOT RUN instead.

**`S04_unmodelled_density_was_sampled_at_the_atoms`**

- fires when: density.unmodelled_positive_density.n_lobes is measured AND bars.exclude_within_A is absent or <= 0.
- returns: NO VERDICT on missing atoms.

**`S00_standard_geometry_without_a_report`**

- fires when: No flag class under validation_flags carries a measured value, AND standard_geometry is a dict with state == "MEASURED" and an integer n_above_bar_fixed_target. Rows come from the first non-empty of above_bar_fixed_target_rows, above_bar_rows, above_bar. Only rows with kind == "bond", not conformation_dependent, with chain, resnum and exactly two atoms become sites.
- returns: NO OPERATION when n_above_bar_fixed_target <= 0. RECOMMEND geometry.apply (catalogue id geometry.bond, route covalent_geometry, kwargs.operations = list of bond sites, where = first site) when at least one site is built. NO OPERATION when the count is above zero and no addressable bond row exists; that sentence states the 40-row cap when the capped list was the source.

**`S05_unmodelled_density_means_a_missing_atom`**

- fires when: n_lobes is measured and bars.exclude_within_A > 0.
- returns: NO OPERATION when n_lobes < 1. NOT APPLICABLE when n_lobes >= 1, stating that no operation in the package adds an atom and quoting strongest_sigma when present.

**`S07_correct_the_angles_under_the_report_s_own_targets`**

- fires when: validation_flags.angle.outliers has at least one row with report_mean not None and a truthy report_stdev. within = usable rows carrying spans_a_peptide_bond == False. todo = within rows whose still_past_the_report_s_bar is not False.
- returns: NO OPERATION when todo is empty. RECOMMEND refine.external.solve (catalogue id refine.external.solve, route covalent_geometry_by_refinement) when todo is non-empty; kwargs.targets holds chain, seqid, icode, atoms, report_mean, report_stdev per row whose `where` parses, otherwise kwargs is empty and arguments_not_built_because is set.

## What is not constrained by a control

`40` of `40` checks are constrained by a control that fails when the check is disabled. These are not:


**That figure can err in both directions.** A control that notices a check was deleted does not show the check computes the right thing. The figure overcounts where a suite exits with a failure for a reason unrelated to the mutation, which is recorded as a kill. It undercounts where a suite cannot see the mutation: a suite whose assertions run in a child interpreter that imports the installed package rather than the mutated copy, or a suite that reports a failing assertion as not run. Exit statuses 2 and 3 from a script suite, and 2 to 5 from a pytest suite, are recorded as could-not-run and never as a kill.

## How it is run

Two surfaces, **91** command-line options and **47** tools over the Model Context Protocol. A capability on one and not the other is declared as such, with its reason, and a control compares the two.

### Command line

| option | what it does |
|---|---|
| `--advise-ligand-geometry` | when a validation report flags a ligand's bonds or angles, report whether the MODEL disagrees with its own restraints or the DICTIONARY disagrees with the archive's reference, as a DECISION with its o |
| `--advise-unsupported` | report the atoms the density does not support as a DECISION with its options and their measured costs, rather than as a finding. |
| `--aggregate` | summarise depverdict reports collected in a directory. |
| `--all-residues` | with --diagnose, assess every residue, not only the flagged ones |
| `--allow-ligand-loss` | with --refine, do not refuse when a ligand does not survive. |
| `--amplitudes` | with --diagnose-hand, a file carrying amplitudes where --sf holds intensities only, as a scaling output does. |
| `--apply-unsupported` | carry out one of the options --advise-unsupported sets out. |
| `--archive-geometry` | measure standard geometry with the instrument the ARCHIVE uses, Phenix MolProbity with the conformation-dependent library, and report both the outliers past its bar and the population sitting just und |
| `--brief` | emit a briefing to paste into any assistant |
| `--build-package` | write the package a depositor receives: the model, the reflections, any restraint dictionary and the notes, with a manifest naming each member and its digest. |
| `--candidate-dictionary` | a second dictionary to compare, for --advise-ligand-geometry. |
| `--carry-free-set` | copy the free-R flag from this file into --sf, matched on Miller index. |
| `--check-delivery` | everything that must hold before a package is handed to a depositor: the deposition checks, the archive's own geometry, and the integrity of the inputs. |
| `--clashscore` | also run molprobity.clashscore, which is the program the archive's own validation pipeline uses and which had no part in choosing any edit this tool makes. |
| `--compare-reports` | compare wwPDB validation reports issue by issue. |
| `--compare-to` | with --improve or --end-to-end: the model an earlier round started from. |
| `--component` | restrict --advise-ligand-geometry to one component code. |
| `--declared-standards` | read the standards a validation report DECLARES on its first page and compare them with what is installed here. |
| `--decline` | an input you will supply yourself, so depverdict stops asking for it: `--decline sequence` where the sequence is entered at deposition. |
| `--deposited-model` | the archive's own coordinates for this entry. |
| `--diagnose` | density-anchored diagnosis: judge validation flags against the electron density. |
| `--diagnose-hand` | decide which hand of an enantiomorphic space group pair the data support, and which file disagrees. |
| `--diagnose-tls` | decide how a TLS-refined model must be fixed: whether the deposited B factors are residual, so the TLS contribution must be written in, or already totals, so the records must be removed. |
| `--doctor` | check this machine has what depverdict needs |
| `--drop-zero-occupancy` | remove every atom at occupancy 0, into --out-dir. |
| `--end-to-end` | the whole chain in order: the deposition check and the structure-factor test FIRST, then a report fetched for the input, the decision loop to saturation, then a second report where the model changed. |
| `--expand-tls` | write the TLS contribution into the displacement parameters, which DECLARES that the deposited B factors are residual. |
| `--expect-code` | with --ligands, the CCD code you expected |
| `--expect-heavy-atoms` | with --ligands --maps, the heavy-atom count of the compound you are looking for. |
| `--expect-smiles` | with --ligands, the compound you believe is in the crystal. |
| `--fetch-report` | obtain a wwPDB validation report for MODEL by sending it to the validation service. |
| `--fix-geometry` | apply geometry operations, into --out-dir. |
| `--fix-ligands` | apply ligand operations from a JSON file to a COPY of the model. |
| `--fix-real-space` | apply what --real-space measures, into --out-dir. |
| `--fix-rotamers` | apply what --rotamers proposes, into --out-dir. |
| `--free-set` | which test set the decision loop of --improve and --end-to-end holds out where the reflection file names two. |
| `--geometry` | covalent geometry against the restraint library: bond lengths, bond angles and planarity, with the operations that would correct each outlier. |
| `--geometry-only` | apply geometry operations WITHOUT measuring them against the experimental data. |
| `--i-am-sending-this-to-wwpdb` | permit the transfer that --fetch-report performs. |
| `--identify` | identify every modelled component from its composition, ring state and connectivity, and propose the code and atom-name corrections. |
| `--improve` | run the decision loop: measure, choose an operation, apply it, re-measure, and KEEP OR ROLL BACK on the judging quantities. |
| `--intended-component` | the component code this package meant to change, for --deposited-model. |
| `--json` | machine-readable output |
| `--libin` | a restraint dictionary (as AceDRG writes). |
| `--ligand` | restrict ligand output to one instance key, as --ligands prints it (for example L/ATP1) |
| `--ligand-dictionary` | the restraint dictionary the model was REFINED AGAINST, for --advise-ligand-geometry. |
| `--ligand-identity` | with --identify or --end-to-end: the CCD code a modelled component is, as the user knows it. |
| `--ligand-name` | with --identify or --end-to-end: the name a modelled component is known by, for example A/301=caffeine. |
| `--ligands` | ligand report: inventory, chemistry against the Chemical Component Dictionary, and restraint coverage. |
| `--maps` | map coefficients MTZ (FWT/PHWT and DELFWT/PHDELWT, as written by REFMAC and friends) |
| `--maps-model` | the model the maps were computed FROM. |
| `--maps-policy` | which map each archive request carries. |
| `--max-cycles` | sets the budget of the local decision loop, which is what --improve runs and what --end-to-end runs between its two reports, as the number of cycles that may write a model that is kept. The shipped default is `20` cycles that write a model that is kept, a write rolled back not counting, and no run executes more than `4` times its budget in cycles of any kind. |
| `--min-gain` | the gain on a side chain's weakest atom below which --fix-real-space leaves it alone (default 0.3). |
| `--ncyc` | with --refine, number of refinement cycles (default 10) |
| `--notes` | methods draft, deposition remarks, processing logs, as PLAIN TEXT or Markdown. |
| `--observation` | which observation to refine against, where the reflection file states BOTH amplitudes and intensities, as an aimless output does. |
| `--omit-site` | is a removed site still occupied? Takes the model that STILL HAS the residue, its chain and its residue number, and judges the site against --maps, which must be computed from a model that no longer c |
| `--out-dir` | where writes go. |
| `--paired-refinement` | settle a resolution-limit question. |
| `--prune-waters` | with --waters, write a copy of the model with the REMOVE waters deleted. |
| `--r-free-max-rise` | the most a cycle of the decision loop that --improve and --end-to-end run may raise the R-free of the run's input and still be kept, where the package's own REFMAC measures both. The shipped default is `0.0005`, and a value from `0` to `0.0020`, the tolerance within which the program's own comparison of two archive reports treats an R-free change as noise, is accepted. |
| `--real-space` | refit each flagged side chain to the DENSITY by rotating its torsions continuously, and report what the map says about the result. |
| `--reference-sequence` | the construct's own sequence as FASTA, to compare the deposition against something it did not produce. |
| `--refine` | refine the model against --sf with REFMAC5, writing only inside --out-dir. |
| `--refinement-script` | the refinement program's own command script or log from the final round. |
| `--register` | show how to connect depverdict to an AI assistant |
| `--relabel-space-group` | rewrite a reflection file's space group, and ONLY that. |
| `--remove-review` | with --prune-waters, also delete the REVIEW waters. |
| `--remove-tls` | remove the TLS records, which DECLARES that the deposited B factors are already total. |
| `--report` | write a shareable report about how the checks behaved. |
| `--restrain-from-report` | correct the angles a validation report flags by REFINING under the report's own target and sigma for each, rather than by rotating each one onto the restraint library's ideal. |
| `--restraint-sigma` | with --restrain-from-report, override the sigma the report states for EVERY restrained angle. |
| `--retarget-dictionary` | rename CANDIDATE's atoms to REFERENCE's own, into --out-dir, so a refinement can read it. |
| `--rotamers` | side-chain torsions the rotamer evaluator flags, with the decision for each: corrected, or left alone with the condition it failed. |
| `--rsrz-outliers` | the real-space outlier count a validation report gives, used only to state the contrast with the unsupported-atom count. |
| `--scaling-log` | with --unmerged, a scaling log whose own CC-half is preferred over the value computed here: an AIMLESS log or an XDS CORRECT.LP. |
| `--sf` | reflection file (MTZ) |
| `--strict` | exit non-zero on warnings as well as blockers |
| `--structural-ions` | which modelled ions are part of the structure, as a comma-separated list of CHAIN/SEQID, for example A/301,B/301. |
| `--targets-from-report` | with --geometry, take the targets from the validation report given to --validation-report rather than from the restraint library. |
| `--triage` | each flag lands in one of 8 outcomes: resolved_verified, applied_awaiting_verification, declined_would_damage, not_assessed, not_supported_by_data, needs_judgement, no_operation, unchecked. |
| `--unmerged` | read CC-half and the data-collection annotations from unmerged observations, an XDS ASCII file or an unmerged mmCIF. |
| `--validation-report` | wwPDB validation report. |
| `--verbose` | also list the checks that passed |
| `--version` | print the version and the licence, and exit |
| `--waters` | triage every ordered water against clashes and, with --maps or --validation-report, against the density. |
| `--what-changed` | one line recorded in the package's manifest saying what this iteration changed. |
| `--what-do-i-need` | list what a depositor still has to supply, divided by who can close it: a file depverdict can use, a question only you can answer, or a file you already have such as an image header. |
| `--what-would-be-sent` | list every file --fetch-report would transfer and exit. |
| `--write` | with --register, write the client config file |

Only one action runs per invocation. An action given alongside another is refused rather than silently losing to whichever appears first in the source.

### Model Context Protocol

| tool | what it does |
|---|---|
| `advise_ligand_geometry` | Why a ligand's bonds or angles are flagged. |
| `advise_unsupported` | What to do with atoms the density does not support. |
| `apply_unsupported` | Carry out one of the options `advise_unsupported` sets out. |
| `archive_geometry` | Standard geometry measured with the instrument the archive uses. |
| `build_package` | Write the package a depositor receives. |
| `carry_free_set` | Copy a free-R flag into a reflection file that has none. |
| `check_delivery` | Everything that must hold before a package is handed to a depositor. |
| `check_deposition` | Check a structure for deposition readiness. |
| `check_deposition_json` | Same checks as check_deposition, returned as JSON for programmatic use. |
| `check_ligands` | Ligands: identity against the CCD, density support, restraint coverage. |
| `compare_reports` | Compare wwPDB validation reports issue by issue, and say whether the latest round still improved. |
| `declared_standards` | The standards a validation report declares, read from its page one. |
| `diagnose_flags` | Judge validation flags against the electron density. |
| `diagnose_hand` | Which hand of an enantiomorphic space-group pair the data support. |
| `diagnose_tls` | How a TLS-refined model must be fixed, decided from the file and data. |
| `drop_zero_occupancy` | Remove every atom at occupancy 0. |
| `end_to_end` | The whole chain, judged by two archive metrics no target selection reads. |
| `fetch_validation_report` | Obtain a wwPDB validation report by sending the model to the service. |
| `fix_geometry` | Correct covalent geometry by rigid operations or a zone refinement. |
| `fix_ligands` | Apply ligand operations to a copy of the model, never in place. |
| `fix_rotamers` | Apply what `rotamers` proposes, then re-run the evaluator on the file that was written. |
| `identify_components` | Identify every modelled component and propose the corrections. |
| `improve` | Run the decision loop. |
| `inspect_model` | Summarise a coordinate file: chains, composition, cell, symmetry, B-factors. |
| `instructions` | The diagnostic rule set. |
| `ligand_density` | Per-atom density for every ligand, plus unmodelled difference blobs. |
| `ligand_identity` | Resolve what the modelled ligands are, as JSON. |
| `ligand_restraints` | Will REFMAC know these ligands, and generate the dictionary if not. |
| `ncs_consensus` | Compare a residue's conformation across NCS copies. |
| `omit_site` | Is a removed site still occupied? Read-only. |
| `orchestration_brief` | How to drive this toolset. |
| `paired_refinement` | Settle a resolution-limit question by comparing two limits properly. |
| `read_unmerged` | CC-half and the data-collection annotations, from unmerged data. |
| `read_validation_report` | Parse a wwPDB validation report: the summary and what it complains about. |
| `real_space_fit` | Refit each flagged side chain to the density by rotating its torsions continuously, and report what the map says about the result. |
| `refine` | Refine the model against the data with REFMAC5. |
| `relabel_space_group` | Rewrite a reflection file's space group, and only that. |
| `repair_tls` | Repair a file that states TLS groups and carries no anisotropic U. |
| `restrain_from_report` | Correct the angles a report flags by refining under its targets. |
| `retarget_dictionary` | Rename `candidate`'s atoms to `reference`'s own. |
| `review_waters` | Triage every ordered water, and optionally write a pruned copy. |
| `rotamers` | Decide, for every side chain a rotamer evaluator flags, whether the evidence supports moving it. |
| `toolchain` | What this machine can do, not merely what is installed. |
| `triage_report` | Place every flag the report reader returns into one outcome. |
| `verify_files` | Record or confirm sha256 digests for files, so accidental modification is detectable. |
| `what_do_i_need` | List what a depositor still has to supply. |
| `what_would_be_sent` | List every file a report fetch would transfer. |

## Scope of this reference

- It states what each check measures and what it needs, not whether the check is correct.
- It does not assess whether a recommendation would improve a structure.
- The `UNCHECKED` and `UPSTREAM` arms are covered only by their definitions above.

The benchmark referred to throughout is a set of released PDB entries, which are public and are named by their accessions in `bench/` so that any figure derived from them can be reproduced.

