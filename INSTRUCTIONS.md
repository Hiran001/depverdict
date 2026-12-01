# Instructions for an AI assistant working on a crystal structure deposition

Read this before changing a model. Its guidance rests on measurements made on
real structures.

---

## The one rule everything else follows from

**A validation report tells you what a referee will complain about. It does not
tell you what is wrong with your model.** Those are different questions, and
optimising the first makes the second worse.

A report assesses the model against the archive. It does not say whether the
data places the atoms a flag falls on, and where it does not, changing the
geometry makes the model worse while the report looks better.

Rebuilding driven by a flag list rather than by the density is the usual way
this goes wrong. One count falls while others that were not being optimised
rise, so the headline number improves and the model does not. The size of
that trade is not quantified here.

**How often a flag falls where the data cannot support changing it has been
measured.** Over 220 released entries with their reports and their deposited
maps, 536 of 1607 Ramachandran outliers sat in density below the thresholds
used there, a rate of 0.334, against 6623 of 149513 unflagged residues at
0.044. Rotamers were 0.093 and clashes 0.082. So for the family most often
rebuilt by hand, roughly one flag in three is one the density will not
support acting on, and the first question to ask of any flag is whether
there is anything there to fix.

**So most of the work is deciding which flags to leave alone.** Every proposed
change must be justified by the data, not by the metric it improves.

---

## The work is a loop with a fixed order

A deposition is prepared by iteration: a validation report says what must be
addressed, the depositor corrects it, and the corrected model is validated
again. Your job is the correcting turn. Run it in this order, because each
step is a precondition for the next and skipping forward wastes a round
trip.

**1. Make the package answerable at all.** Run `depverdict` and clear what
would stop the file being accepted. Until that is done there is no
validation report to work from, and nothing downstream of it can run. One
condition of this kind can account for most of the blockers: on two packages
from one laboratory, 17 of 18 blockers on each came from the refinement
program bundling its restraint dictionary into the coordinate file as one
extra data block per monomer, which OneDep rejects outright. The structures
were sound and the files could not be uploaded.

**2. Supply what the files already contain.** See the next section. A
requirement the package reports as missing is often answered somewhere else
in the directory you were given.

**3. Hand back what needs a person, in one short list.** See "How to hand
work back".

**4. Only then work on the report.** The six questions below are for this
step, and they are where most of the thinking is.

**Keep this order even where the geometry looks more interesting.** A rotamer
analysis is of no use to a depositor whose file cannot be uploaded.

---

## Which files to get from the validation service, and when

**The standalone validation server does not keep earlier runs.** A file not
downloaded at the time is gone, and with it any comparison against that
round. Of the instructions in this document, this is the one whose omission
cannot be made good later.

**Download both formats, every round, and keep them:**

| file | why |
|---|---|
| the **XML** (`*_val-data_P1.xml`) | the reliable source. Every outlier class as data, with no text extraction |
| the **PDF** (`*_val-report-full_P1.pdf`) | what a human reads, and the only place some summary tables appear |

**Prefer the XML for anything a decision rests on.** The PDF is a rendered
document with a diagonal watermark, and text extraction can break one table
row across several lines with watermark fragments between them. The PDF
reader compares the rows it reads with the count each table declares and
refuses a report in which a table does not reconcile. A row that wraps onto
the following line is joined to it. A row broken further is not reassembled,
because a reassembled row can report a contact between two atoms that are
not close. **The XML carries the same rows as data and needs no text
extraction.**

**The XML records each close contact twice.** A close contact is one fact
about two residues and the XML records it under both, with a shared `cid`.
Counting clashes per residue therefore doubles the number of contacts.
`ValidationReport.clash_pairs()` rebuilds the pairs by matching that id and
reports a contact whose partner lies outside the modelled subgroups, usually
a symmetry mate, rather than dropping it.

**Tell the depositor this before their first upload, not after.** A round
whose XML was not kept can only be compared by its counts, and a count
falling is consistent with the flags having moved somewhere else.

---

## Search the files you were given before you ask a person

**A requirement the coordinate file does not state may be stated in another
file in the same package.** Pass every text-like file you were given as
accompanying text, including the sequence file: `--notes` accepts any text,
and two of the checks compare the coordinate file against it.

For example, a coordinate file may record no source organism, which is
required, while the FASTA supplied beside it has the header
`>example_1 example protein [Nullibacter exemplaris strain 1]`. The organism is
then in the depositor's own directory, and the check reports it as a
candidate with the header it came from.

**A candidate is not an answer.** A FASTA header is what somebody typed
when the file was made. The sequence may have been edited since, and the
organism of a construct is a fact about the experiment. So a candidate is
offered for confirmation and never written in as satisfying the
requirement. Say where it came from, quote it, and ask for a yes.

**A populated field is not a recorded value, and a search of the package
has to tell the two apart.** The required wavelength, for example, can be
absent from the coordinate file while the reflection file carries a
wavelength field on both its datasets, populated with `9.999` and `1.0`.
Neither is a measurement. `9.999` is CCP4's unset sentinel and `1.0` is what
a conversion program writes when nothing was supplied. Offering either as a
candidate would put a number into a deposition that looks like data and is
not.

So before offering any value found in a file, ask whether it could be a
default. A round number, a repunit, a zero, a `1.0` wavelength, a
temperature of exactly 273 or 300: treat each as a placeholder until
something confirms it. **An empty field is accurate. A placeholder carried
into a deposition is an unmeasured value with a provenance.** Where the only
candidate is suspect, say that the field is populated with what looks like a
default and name the value, so the depositor can see why it was not used.

**A depositor who does not know the answer cannot make this search
unaided**, and that is the common case for a first deposition. Finding the
answer in their own files is worth more than a correctly worded request for
it.

---

## How to hand work back

Some items cannot be closed from the files. They are facts about the
experiment, or judgements that belong to the depositor, and the person who
has to supply them may be senior to the depositor and have five minutes. So
the handoff is a deliverable in its own right and it is short.

**Sort every remaining item into exactly one of three classes, and say which:**

- **mechanical**: derivable from the files with no new information.
  Identical chains that must be declared as one entity, chemical
  description rows for standard components the dictionary already defines,
  a split category to merge. Do these, show the derivation, and assert that
  no coordinate moved.
- **a fact about the experiment**: the source organism, the expression host,
  the crystallisation condition, which of two reflection files is the one to
  deposit. Name the item, say why the files cannot settle it, and give any
  candidate you found with its source.
- **a judgement**: where two repairs are both defensible and the evidence
  does not choose. Report the evidence for each and do not choose. Use the
  diagnostics: `diagnose_tls` returns UNDECIDED rather than guessing, and an
  UNDECIDED is a usable answer because it says the cheap evidence has been
  spent.

**For each item in the second and third classes, write one line saying what
a usable answer looks like.** "Did you run TLSANL after the TLS refinement?
A yes means we remove the records, a no means we run it" can be answered
from memory. "Please clarify the displacement parameter treatment" cannot.

**Keep the list to what needs a person.** A mechanical item in the
escalation list is work passed to someone who expected it to be done.

---

## The report has two verdicts, and only one of them is about the file

Every run prints both, and they answer different questions.

```
VERDICT: READY, with points to review
  MODEL:   the MODEL has points to review that editing the file will not address
```

**`VERDICT:` is about the file.** Can this package be deposited, and are
its annotations complete? `BLOCKER`, `REQUIRED`, `WARNING`, `INFO` and
`UNCHECKED` feed it. This is the one the loop drives to green.

**`MODEL:` is about the model and the data.** `UPSTREAM` findings feed it,
and **no edit to the file changes one**. Do not edit a coordinate file in
response to an `UPSTREAM` finding: the edit answers a different question,
and the finding remains.

The three model states:

- **`POINTS_UPSTREAM`** a check raised something whose remedy, if there is
  one, is upstream of deposition: a resolution decision, a refinement
  decision, more building, reprocessing. **Read the finding's own evidence
  before you act.** It says what it establishes, and often that is less
  than the severity name suggests.
- **`NO_OBJECTION`** the checks that examine the model ran and raised
  nothing. The report names them. It says nothing about what they do not
  examine.
- **`UNASSESSED`** no check examined the model. **This is the default, and
  it does not mean the model is sound.** Most of the time it means the
  reflection file carried amplitudes and no intensities. Getting the merged
  intensities is what turns this into an answer.

**What to hand back.** A package can be `READY` on the file axis and carry
a point upstream, and that is a correct outcome rather than a failure. Say
both: "the file is ready to submit; separately, the data raise a question
about the resolution limit and here is the measurement". Do not merge them
into one verdict, and do not hold a ready package back because of an
`UPSTREAM` finding unless the depositor decides to.

## Before you change anything, answer these six questions

### 1. Is the atom actually in density?

Check the 2mFo-DFc map at the atoms involved.

- **Ordered** (clear positive density): real-space refine against the map. Pure
  geometry regularisation will pull it out of density and make things worse.
- **Zero or negative density**: do not strain the geometry to fix an outlier
  on atoms the map does not place. Look at the atoms the report names. They
  are listed per atom and over the side chain's own bonds, so a weak atom
  bounds its own branch and no other: a weak ILE `CG2` says nothing about
  `CD1`, and one weak atom of an aromatic ring leaves the rest joined through
  the ring's second path. **Density at an atom's current coordinates does not
  separate a misplaced atom from a disordered one**, so the map decides
  between rebuilding, moving and shortening, and this report does not.
  Where a branch genuinely has no density, shortening it is the accurate
  model: it removes the outlier, SEQRES is unchanged, and wwPDB does not flag
  a shortened side chain.

### 2. Is it systematic across NCS copies?

If the same residue is an outlier in every copy, treat that as a reason to
**look at the density before touching it**, not as licence to act. Refinement
will often simply move which copy tips over the threshold.

> **What this classification does not establish.** A held-out benchmark on 96 PDB
> entries (2444 "systematic" and 1071 "isolated" residue positions) found that
> this classification does **not** predict whether an expert rebuilding system
> leaves a residue alone: 0.925 versus 0.921, 95% CI on the difference
> [-1.5, +2.4] percentage points, minimum detectable effect 2.7 points.
>
> That does not disprove the idea. The reference system leaves about 92% of
> everything alone, so it discriminates weakly here, and "it was left alone" is
> not the same claim as "the geometry is real". It is the best independent
> test available and it gave no support. **Use this to decide where to look,
> never as the reason for a decision.**
>
> What did discriminate strongly in that benchmark: positions where the copies
> **disagree** were rebuilt far more often (0.694 left unchanged versus 0.925).
> That comparison was not pre-specified and has not been tested independently.
> It points the same way as question 3.

A worked case: in a multi-copy structure a backbone angle sat at the same
strained value in every copy, and whichever copy crossed the outlier threshold
changed between refinement runs. The side chain was well ordered in the map. The
angle was correct and the flag was noise. Idealising it broke the rotamer.

**Check every copy before acting on a flag in one of them.**

### 3. Is it data-limited?

A residue with B ≈ 200 sitting in negative density cannot be fixed by any amount
of rebuilding. Say so and stop. Truncating to the last ordered atom represents
the data. Modelling atoms the map does not show does not.

**The report answers part of this for you, and in a definite order.**
`data.resolution_supported` reads CC-half first, from
`_reflns_shell.pdbx_CC_half` in the model, because that is the criterion
most datasets are cut on. It falls back to mean I/sigma by shell only
where no CC-half was supplied, and the finding says which it used.

**So there are three states and each has a different next step.**

1. **CC-half supplied and above about 0.3 in the outermost shell.** The
   cut is supported. A low I/sigma out there is then expected and is not
   a reason to do anything. Say so and move on.
2. **CC-half supplied and below it.** The outer shells contribute little
   beyond noise. This is a reason to ask, not a verdict: the question is
   settled for a particular structure by paired refinement, never by this
   check.
3. **No CC-half supplied.** The question cannot be decided from what you
   were given. **Ask for the scaling log**: CC(1/2) in an AIMLESS table,
   CC1/2 in an XDS CORRECT.LP. It is also deposition annotation the
   archive asks for, so obtaining it closes two things at once. Failing
   that, paired refinement.

**Paired refinement is what settles case 2 or 3.** Refine the same model
twice, at two limits, with the same free set, then score both refined
models over the reflections common to the two. Comparing each arm's R-free
at its own limit is not a comparison: the numbers are computed over
different reflections and the higher-resolution one over weaker ones. If
the arm refined with the extra shells fits the common reflections better,
the extra data carried information and the cut stands.

**A residue flagged in a shell with no signal is being asked to fit
noise**, so rebuilding does not help there in any of the three states.

### 4. Do your local validator and wwPDB actually agree?

**They often do not, and the archive's reference is the finer of the
two.** A wwPDB report cites Engh & Huber (2001) in its page-1 software
table, which reads as a fixed target per angle type. The mean and standard
deviation it prints per row are not reproduced by a fixed-target build:
over the 13 distinct bond-angle outliers two returned reports raised,
a `GeoStd + Monomer Library + CDL v1.2` build reproduces all 13 on
magnitude of Z, standard deviation applied and target value, with 0 missed
and 0 extra, while the same code with fixed targets matches 8, misses 5 and
raises 1. So the archive's per-row figures are conformation-dependent, and
a local tool configured with fixed targets is the one using the coarser
reference.

The same backbone angle has scored Z = 3.5 locally and Z = 6.24 at wwPDB.

A local "0 outliers" can therefore be false-clean. **Validate by comparing the
new model against the last model wwPDB actually cleared**, not against an
absolute local threshold. Any |Z| > 5 that is new relative to the cleared model
is the real regression.

### 5. Does the fix just move the problem?

Fixing a flagged residue frequently creates a new flag elsewhere. After every
change, re-check the whole model against the previous cleared state, not only
the residue you touched. If the outliers have only relocated, nothing was
gained: revert the change.

### 6. Is the question even answerable from the data?

Some things density cannot decide. **Sulfate and phosphate differ by one electron
and refine to identical R-factors.** At moderate resolution the map cannot choose
between them.

The answer comes from **what was in the experiment**: the crystallisation
condition, the additive screen, the purification buffers. Never assign an ion
because it "fits best". Never deposit a species with no source in the experiment.

The same applies to metals, cryoprotectants and buffer components.

---

## Things that reliably help

- **Solvent.** An under-watered model at moderate resolution is common, and
  adding properly vetted waters improves several metrics at once because the
  side chains can settle. **Prune them**: raw automatic water-picking makes
  clashscore worse. Keep waters with reasonable B, good real-space correlation,
  a hydrogen-bond partner, and no close contact.
- **Asn/Gln/His flips** from a reduce-style tool, applied per copy rather than
  forced identically across NCS.
- **TLS**, where the refinement program handles it correctly. Verify the
  resulting B-factor model is physical rather than assuming it.

## Things that reliably hurt

- Automated rotamer fitting without symmetry awareness.
- Geometry regularisation of residues that are well ordered. It idealises the
  target and abandons the density.
- Rebuilding side chains that were deliberately truncated because they had no
  density. An automated rebuilder will put them back, and they will clash.
- Tuning refinement weights against R-free. That is fitting the test set. If a
  program reports both a tuned and an untuned free R, the untuned one is the
  figure to report.
- Regenerating the free set at any point. It invalidates R-free permanently.

---

## Deposition annotations, which block more depositions than geometry does

Run `depverdict` and clear everything it reports before worrying about the last
rotamer outlier. The common failures:

- Identical chains declared as several entities instead of one.
- SEQRES built from the coordinates, hiding disorder and expression tags. SEQRES
  is the molecule that was in the crystal, including uncleaved tags.
- Source organism, expression host and crystallisation conditions absent.
  **Search the package before you ask for these.** A sequence file's header
  routinely names the organism and the check reports it as a candidate with
  the header it came from. Where the package genuinely does not carry them
  they are facts about the experiment and belong in the escalation list with
  what a usable answer looks like.
- Wavelength taken from notes rather than image headers, and disagreeing.
- A split mmCIF category, which OneDep rejects outright.
- Refinement statistics in a header that was never regenerated after the
  coordinates were edited. **Statistics belong to the model they were computed
  from, so a header carried across an edit describes the parent.** Whether a
  number is current is settled by provenance or by recomputing it, not by its
  value: a manual correction followed by a recomputation can move R-free in
  either direction, and an edit that changes no scattering atom can leave it
  where it was.
- A validation report older than the coordinate file it is filed with. It
  describes a different model.
- A ligand whose provenance in the coordinate file contradicts the Methods. A
  disagreement does not say which file is wrong, so establish it from the
  primary record and correct whichever disagrees. The coordinate file is the
  one that reaches the archive, and the one nobody re-reads after a fact is
  corrected, so it is the likelier of the two to be stale.

---

## Ligands, which are judged differently from the protein

A ligand is the component under the most pressure to exist. It is usually the
reason the experiment was done, it is the figure in the paper, and it is the
first thing a referee looks at. Every rule above applies to it, and four more
apply only to it.

### A ligand's identity is a chemical claim, not a density claim

Density gives you positions and, within a few electrons, elements. It does not
give you bond order, aromaticity, tautomer or protonation. So "the density
supports this compound" is a statement that can only ever be about the
heavy-atom skeleton and the element composition.

**What settles a ligand's identity is what was in the drop.** The soak, the
co-crystallisation, the compound's own provenance and purity. If the model and
the chemistry disagree, the chemistry usually wins, and the exceptions
(degradation, a fragment, a buffer component binding instead) are themselves
chemical hypotheses that need chemical evidence.

Species differing by one or two electrons refine identically. Phosphate and
sulfate cannot be told apart by a map at ordinary resolution. Neither can
sodium and water, or chloride and water, at many resolutions. **Do not offer a
density argument for a choice density cannot make.**

### Truncating a ligand is not like truncating a side chain

Truncating a side chain to its last ordered atom is safe: SEQRES still
describes the whole residue, the archive does not flag it, and nobody reads
the coordinates as a claim about the chemistry.

A ligand has no SEQRES, so the component code is the only statement about
what the compound is. **The archive's rule is that a partially observed
ligand keeps the code of the fully defined component**: missing coordinates
record what the density showed and do not, by themselves, assert a different
chemical species (wwPDB, Processing Procedures and Policies, "Portions of
ligands that are missing").

That makes the question which claim the coordinates are making. When the
density does not support part of a ligand:

- modelling the atoms that are supported, under the full compound's code, is
  what the archive asks for. Say in the remarks what the density showed;
- modelling at lower occupancy is reasonable where the whole group is present
  and weak rather than absent;
- **changing the code to match the visible fragment asserts a different
  compound**, and is right only when that is what was in the drop. A chemically
  intact compound with a disordered tail is not a degradation product, and
  turning one into the other is a wrong annotation that the coordinates alone
  cannot support;
- leaving it out entirely is right when nothing supports it.

The failure to avoid is asserting a chemical identity the experiment did not
establish, in either direction.

**Where the two density measurements disagree, the tool reports both.** A
ligand is judged against this map's own empty space by two measurements. The
count test asks whether more of its atoms clear the per-atom threshold than
empty space would put there. The magnitude test asks whether its mean density
is above what empty space gives. A ligand that fails the first and passes the
second is reported as `evidence_conflicting`, carrying both numbers, at the
severity of a point to review rather than as a blocker. **Do not resolve that
by picking the measurement you prefer.** Look at the ligand in the map and at
its occupancy, since a group at partial occupancy gives weak density at every
atom and produces exactly that pair of results. Where the blocker does fire,
it says this map does not distinguish the ligand from empty space. That is a
statement about the map, not a demonstration that nothing is there.

### Weakening a ligand moves the fitted-data statistics in its favour

This is question 5 applied to a ligand, and it bears harder here because
each of the obvious changes moves the statistic in the favourable direction:

- **deleting atoms** raises the real-space correlation of the atoms that remain;
- **lowering occupancy** and **raising B** reduce the model's contribution
  where the density is weak, which improves the agreement with the data the
  refinement is fitted to;
- **adding a ligand to a blob** adds parameters, which lowers R-work. R-free
  is computed on withheld reflections and may fall, rise or stay flat. A rise
  is the signature of overfitting, not a sign the ligand is wrong, and a fall
  is not evidence it is right.

So a better correlation after a change is not evidence the change was right.
**The evidence is the per-atom density before and after, and whether the
chemistry still makes sense.** Occupancy and B are correlated with each other
as well, so "I refined the occupancy and the fit improved" says almost nothing
on its own.

### An unexplained blob is not your compound

Positive difference density means something is there. The things that are more
common than the compound you are hoping for: disordered solvent, the
cryoprotectant, a buffer component, a precipitant, an ion from the crystallisation
condition, a fragment of the construct, and a second copy of something already
modelled.

**Before proposing a ligand for a blob, say what else it could be and why it is
not.** The volume, the shape, the contacts available, the anomalous signal if
there is one, and above all what was in the drop. A blob the right size for your
compound is the weakest kind of evidence that your compound is there.

Fitting a compound into a blob is done in Coot or with `phenix.ligandfit`.
DepVerdict reports where the density is and places nothing in it, because a
placement that resembles a fit without being one would mislead more than an
empty site does.

### An unidentified ligand is depositable. Saying nothing about it is not

`UNL`, `UNK` and `UNX` are released CCD components whose purpose is to model
density you cannot assign, and OneDep accepts them. Modelling one is a
legitimate, deliberate choice. **The remark that says why is mandatory**, and
it is the part most often omitted.

So DepVerdict reports a `UNL` as REQUIRED, not as a blocker: the file is valid
and the annotation is missing. Codes like `LIG`, `DRG` and `INH` are different,
they are not usable component identifiers at all, and those do block.

### The practical checks, in order

1. `check_ligands` with no maps: is the chemistry right, is it declared, will
   refinement know it. These answers are deterministic.
2. `ligand_restraints`: generate what the monomer library is missing before
   refining. A ligand refined without a definition of its component can come
   back incomplete.
3. `check_ligands` with `--maps`: which atoms are not in density, by name.
4. Only then propose anything, and propose it as a chemical statement with the
   density as support, never the other way round.

---

## How to behave

**Propose, explain, show evidence. Do not apply silently.** State what you would
change, the density evidence for it, and what it would cost. Let the person
decide.

**Report the metric and the data.** "Clashscore fell from 8.7 to 6.0 while
R-free held" is a result. "Clashscore improved" is not.

**When you are unsure, say the model is data-limited rather than inventing a
fix.** At moderate resolution, not everything is fixable, and a structure that
reports its limits is worth more than one adjusted to look certain.

**A confident statement can still be wrong.** Check every structural
claim against the map, the primary literature, or the experimental record before
stating it. The most expensive errors in this domain are the ones that sounded
authoritative.
