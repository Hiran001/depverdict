# Installing DepVerdict

DepVerdict itself needs Python, gemmi and numpy. It reads files and
measures. Acting on what it finds needs external programs: CCP4 to
refine, generate restraints and validate locally, and Phenix to measure
standard geometry against the archive's own targets and to request a
wwPDB validation report. Each capability below names what it needs and
what DepVerdict reports when that is absent. An absent program is reported
as a check that could not run, never as a pass.

What each input means is in [INPUTS.md](INPUTS.md).

## What to install, by capability

| capability | needs | without it |
|---|---|---|
| deposition checks, density measurement, report reading (XML) | Python 3.11 or later, gemmi, numpy | DepVerdict does not start |
| checks on a PDB-format model | `pdb_extract` (CCP4) | the checks that read mmCIF categories report that they could not run |
| ligand chemistry | a local wwPDB Chemical Component Dictionary | atom names, elements, charges and obsolete codes are reported as unverified |
| SMILES to CCD code | RDKit (`ligand` extra) | a SMILES is tested on formula and heavy-atom count only, labelled as weaker |
| ligand stereochemistry: which stereoisomer a component is, its hand at each declared center, the rebuild of an inverted center | RDKit (`ligand` extra) | reported as not assessed, with the reason; the deposition check `ligand.chirality` runs without it |
| covalent geometry and restraint coverage | the CCP4 monomer library | no geometry verdict is given, which is not a finding that the geometry is correct |
| side-chain torsion verdicts | the torsion distributions CCP4 ships (MolProbity data, or Coot's copy) | reported as unavailable |
| refinement (`--refine`, `--paired-refinement`), the loop's refinement routes, the refinement arms of `--diagnose-hand` | REFMAC (CCP4) with the CCP4 environment | `--refine` and `--paired-refinement` stop and name the missing program; the loop does not propose a route whose declared precondition is REFMAC |
| refinement against the report's amino-acid targets (every REFMAC run) | CCP4's `chem_data/geostd` (shipped with CCP4 9), from which the aligned monomer library is built into the cache directory | the refinement is refused and the decision loop stops on `environment_failed` |
| the standard-geometry gate on every refinement the loop keeps | CCP4's own Python (`ccp4-python`), which carries cctbx | the refinement is not judged and not kept, and the loop closes that route |
| restraint generation for a new ligand | AceDRG (CCP4) | reported as unavailable |
| local clash, rotamer and Ramachandran measurement; the loop's pre-write gate | MolProbity programs shipped with CCP4 (`molprobity.clashscore`, `molprobity.rotalyze`, `molprobity.ramalyze`, `molprobity.reduce`) | `--clashscore` reports the instrument as not run; the gate returns `COULD_NOT_RUN`, which is not a pass |
| all-atom real-space refinement of a flagged residue (a loop route) | `coot-mini-rsr` (CCP4) | the route's precondition is unmet and the loop does not propose it |
| rebuilding a side chain by hand | Coot (CCP4) | reported as unavailable |
| standard geometry against the archive's targets (`--archive-geometry`); the geometry gate of `--check-delivery` and `--build-package` | Phenix, with its geostd | not assessed; on the command line `--check-delivery` and `--build-package` refuse |
| requesting a wwPDB validation report (`--fetch-report`, `--end-to-end`) | Phenix (`phenix.get_pdb_validation_report`) | the request cannot be made; a report obtained by hand through the standalone service is read the same way |
| reading a validation report supplied as PDF; `--declared-standards` | `pdftotext` (poppler-utils) | the reader stops rather than return an empty list; supply the XML instead |
| the MCP server for AI assistants | `mcp` (`mcp` extra) | the command line works; the server does not start |

Data reduction, molecular replacement and ligand pose search are outside
DepVerdict's scope. `--doctor` reports Phaser, xia2 and DIALS only so that
the machine's capabilities are visible.

## 1. Python

`pyproject.toml` declares `requires-python = ">=3.11"`, and `--doctor`
reports anything older as `NO`. The continuous-integration workflow runs
the portable test suite on Linux with Python 3.11, 3.12 and 3.13, and on
Windows with Python 3.12, without CCP4, the Chemical Component Dictionary
or RDKit. The full suite, refinement included, runs on Linux. Refinement
on native Windows has not been demonstrated: CCP4's geostd copy is looked for
where CCP4 9 keeps it on Windows or where CCP4's own Python reports it,
and `--doctor` reports refinement as available only where CCP4 can be run
and the aligned monomer library is built and verified. Under WSL2 (a Linux
environment within Windows) with CCP4 installed there, follow this guide
as on Linux. macOS is not tested.

## 2. DepVerdict and its Python dependencies

DepVerdict installs from a source checkout. The runtime dependencies are
`gemmi>=0.6` and `numpy>=1.21`. Two extras are optional:

| extra | installs | enables |
|---|---|---|
| `mcp` | `mcp` | the MCP server (`depverdict/server.py`) and `--register` |
| `ligand` | `rdkit` | resolving a SMILES to a CCD code through an InChIKey, and ligand stereochemistry (stereoisomer, hand, the rebuild of an inverted center) |

### The installer script

```bash
cd /path/to/depverdict
PYTHON=python3.11 ./scripts/install.sh
```

`PYTHON` names the interpreter to build the virtualenv from (default
`python3`); give it one that is 3.11 or later. The script creates
`.venv`, installs gemmi, numpy and mcp, installs pytest for the test
gate, tries RDKit and continues without it if no wheel is available,
installs DepVerdict with `pip install -e .`, runs the fast test gate, runs
`--doctor` and prints how to connect an assistant.

### By hand

```bash
cd /path/to/depverdict
python3.11 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -e .                 # depverdict, gemmi, numpy
./.venv/bin/pip install -e '.[mcp]'          # add the MCP server
./.venv/bin/pip install -e '.[ligand]'       # add RDKit
./.venv/bin/pip install -e '.[mcp,ligand]'   # both extras at once
```

DepVerdict is installed as a package, so the command runs from the
directory that holds the data:

```bash
/path/to/depverdict/.venv/bin/depverdict model.cif --sf data.mtz
```

`scripts/` (the installer and the dictionary fetchers) is part of the
checkout and is not installed with the package.

## 3. CCP4

CCP4 supplies refinement, restraint generation, local validation, the
PDB-to-mmCIF converter, the monomer library and the torsion tables. No
CCP4 licence is needed to run DepVerdict itself.

**Programs DepVerdict calls:** `refmac5`, `acedrg`, `pdb_extract`,
`molprobity.clashscore`, `molprobity.rotalyze`, `molprobity.ramalyze`,
`molprobity.reduce` and `coot-mini-rsr`. `--doctor` also reports `coot`,
CCP4's `molprobity.molprobity` and `phaser`, which DepVerdict does not
call: its "validate locally" line tests for CCP4's
`molprobity.molprobity`, while the local measurements DepVerdict makes use
the separate MolProbity programs listed here.

**Version.** No minimum CCP4 version is declared in the code. The
development machine runs CCP4 9 with REFMAC `5.8.0431`, as `--doctor`
reports below. The PDB-to-mmCIF route was written against the
`pdb_extract` 3.28 that CCP4 9 ships, which spells a formal charge as
`2+`; DepVerdict reads that spelling.

**How it is found.** The CCP4 `bin` directory is the first of: `$CCP4/bin`
where it holds `refmac5`; the directory of `refmac5` on `PATH`; then
`/opt/xtal/ccp4-9/bin`, `/usr/local/ccp4/bin`, `/opt/ccp4/bin` and
`~/ccp4/bin`.

**The suite's environment is required.** A binary on disk is not enough:
`refmac5` fails with `Cannot open environ.def` and `acedrg` with
`KeyError 'CBIN'` when the environment is missing. DepVerdict therefore
runs each CCP4 program in one of three ways, and `--doctor` reports which
holds:

1. A POSIX setup script is present (`ccp4.setup-sh`). DepVerdict sources
   it in a subshell before each program. This covers Linux, macOS and
   Windows under WSL, and needs nothing from the user.
2. The environment is already entered, with `$CCP4` and `$CINCL` set.
   DepVerdict runs the program directly. On Windows, call
   `ccp4.setup.bat` in the console and run DepVerdict in that console.
3. An installation is present and cannot be entered, for example a
   Windows installation whose only setup script is a batch file.
   Refinement, restraint generation and local validation are refused with
   that explanation, every check that reads files runs, and `--doctor`
   marks each affected capability `installed, and the suite cannot be
   entered here`.

**Scratch.** CCP4 programs write scratch files to `$CCP4_SCR`, and
REFMAC's carry the model's coordinates. The setup script points
`$CCP4_SCR` at `/tmp/$USER`, which every run of that user shares. DepVerdict
therefore gives each program it starts a directory of its own, readable
only by the user, inside the program's working directory where it is
given one and otherwise in the temporary directory, and removes it when
the program exits. `$DEPVERDICT_CCP4_SCR` names a directory to use
instead, which is not removed. A `CCP4_SCR` already set in the shell is
not used.

**Time limits.** Each CCP4 and Phenix program runs under a time limit,
two hours for a refinement. At the limit the program and every process it
started are ended, not only the program the package started: refmacat,
for example, is a Python wrapper that runs refmac5 as its child. The
programs stay in the caller's process group, so a signal sent to that
group from outside (Ctrl-C, `timeout`, `kill -- -PGID`) reaches them as
well. `$DEPVERDICT_PROGRAM_TIME_LIMIT`, a number of seconds, caps every
program's limit; the test suite sets it to 600.

**When CCP4 is absent,** `--doctor` prints
`CCP4 (not found; NOT required for depverdict, only for refinement)` and
lists each capability that needs it as `NO` with the missing program
named. The routes that need a CCP4 program report it as missing, and a
PDB-format model is not converted.

## 4. Phenix

Phenix supplies the standard-geometry measurement the archive uses
(MolProbity with Phenix's restraint targets and the conformation-dependent
library) and the program that requests a wwPDB validation report. CCP4's
`molprobity.mp_validate_bonds` is not a substitute: it reads the
refinement library's targets.

**Tools DepVerdict calls:** `phenix.version` (to confirm the installation
runs), Phenix's `molprobity.molprobity` for `--archive-geometry` and the
delivery checks, and
`phenix.get_pdb_validation_report` for `--fetch-report` and
`--end-to-end`.

**Version.** No minimum Phenix version is declared in the code. The
validation reports the code was written against declare
`molprobity 4-5-2 with Phenix2.2` for their geometry rows, and the
development machine runs Phenix `2.2.1`.

**How it is found.** `$PHENIX` where it names a directory; otherwise the
installation holding `phenix.refine`, `phenix.version` or
`phenix.model_statistics` on `PATH`; otherwise the first, in reverse
alphabetical order, of the matches of
`/opt/xtal/phenix-*`, `/opt/phenix-*`, `/usr/local/phenix-*` or
`~/phenix-*` that holds `phenix_env.sh`. Where Phenix is not on `PATH`,
DepVerdict sources `phenix_env.sh` in a subshell before each program.

**Confirming that Phenix is usable.** The `Phenix` line of `--doctor`, and
the `phenix` field of `--doctor --json` and of the server's `toolchain`
tool, test only whether `phenix.refine` is on `PATH`. A Phenix
installation that DepVerdict locates by `$PHENIX` or by the paths above,
and runs through its setup script, is reported there as `not found`. To
confirm, run `depverdict MODEL --what-would-be-sent`, which ends with
`the fetcher is available: ...` or `NOT AVAILABLE here: ...`, or run
`depverdict MODEL --archive-geometry`.

**When Phenix is absent,** `--archive-geometry` reports the geometry as
not assessed; `--check-delivery` and `--build-package` refuse with
`Phenix was not located, so the archive's own geometry targets could not
be applied`; and `--fetch-report` exits 2 with `COULD NOT RUN`, naming the
reason. A validation report obtained by hand through the wwPDB
standalone service is read by every route in the same way.

## 5. poppler-utils (`pdftotext`)

A validation report supplied as PDF is read through `pdftotext -layout`,
which poppler-utils provides (for example `apt install poppler-utils`
on Debian or Ubuntu). `--declared-standards` reads the PDF only. Without
`pdftotext` the PDF reader stops with `pdftotext is not on PATH, so the
validation report could not be read and NO outlier was extracted`, and
`--declared-standards` reports `not_assessed`. The XML report needs
nothing beyond gemmi. `--doctor` does not report `pdftotext`; check with
`command -v pdftotext`.

## 6. Reference data

### The wwPDB Chemical Component Dictionary

The ligand checks read `components.cif`, the dictionary the archive
validates a deposition against. DepVerdict uses `$DEPVERDICT_CCD` when it is
set. Otherwise it uses, of the copies it finds, the one that defines the
most components, because the dictionary only grows and a file's
modification time does not survive a copy. The copies it looks for are:

- `$CCP4/share/libcifpp/components.cif`, which CCP4 ships. It is
  libcifpp's bundled snapshot and ages with the CCP4 release.
- the same file at the conventional CCP4 locations for the platform;
- `~/.cache/depverdict/components.cif`, where the fetch script writes on
  Linux.

**Fetching or refreshing a copy** (public reference data, about 113 MB
compressed; nothing of the user's is sent):

```bash
python3 scripts/get_ccd.py              # fetch if absent, otherwise report its size and age
python3 scripts/get_ccd.py --refresh    # replace the existing copy
./scripts/get_ccd.sh [--refresh]        # the same, for a POSIX shell
```

An installed package carries the shell script as package data,
`depverdict/data/get_ccd.sh`, and `depverdict --doctor` prints the command that
runs it on that installation; `scripts/get_ccd.sh` in a checkout runs the
same file.

The scripts download
`https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz`, with
the RCSB mirror as a fallback, unpack it, and refuse a file with fewer
than 30,000 components as truncated or as an error page.

**Where the copy must be declared.** DepVerdict's own search reads
`~/.cache/depverdict/components.cif`. `get_ccd.py` writes to
`$XDG_CACHE_HOME/depverdict` when that variable is set, to
`~/Library/Caches/depverdict` on macOS, and to `%LOCALAPPDATA%\depverdict` on
Windows. In those three cases set `DEPVERDICT_CCD` to the full path of the
file it wrote, and confirm with `--doctor`:

```bash
export DEPVERDICT_CCD="$HOME/Library/Caches/depverdict/components.cif"   # macOS example
```

A `DEPVERDICT_CCD` that names a path that does not exist, is not a file,
or is 1 MB or smaller is reported as unusable, and no other copy is
substituted for it.

**Without a checkout,** download the same file, unpack it anywhere, and
set `DEPVERDICT_CCD` to it.

**Currency.** The archive adds components weekly. A code the dictionary
does not define is reported as a `BLOCKER` only where the copy's newest
component revision is at most 7 days old, and as a `WARNING` otherwise,
because an older copy cannot separate a new component from an absent
one. Refresh weekly to keep that verdict at full strength. `--doctor`
prints the copy in use, its component count, the newest revision date in
it, and any fuller copy that is present and unused.

**Without a dictionary,** `--doctor` prints `Chemical Component
Dictionary NOT FOUND. Ligand chemistry is UNVERIFIED, which is not the
same as correct.` and every other part of DepVerdict runs.

### The CCP4 monomer library

Every restraint target, standard deviation and component definition the
geometry routes read comes from the monomer library, and DepVerdict uses
the library the refinement program reads, so that a proposed correction
is one the following refinement keeps. It is established from
`$CLIBD_MON` after sourcing the CCP4 setup script, as REFMAC sees it.
Where that cannot be established, `$CLIBD_MON` and the conventional CCP4
locations are searched and the copy defining the most components is
used, and the record says so. The library comes with CCP4 and is updated
with it. Without one, no geometry verdict is given and the message names
what was searched: `Set CLIBD_MON, or source a CCP4 setup script.`

REFMAC itself is given a copy of that library in which the 20 standard
amino acids are aligned to Engh and Huber 2001 (side-chain targets from
CCP4's geostd, each standard deviation the smaller of the two, one arginine
guanidinium plane). The copy is built once from the installed CCP4 into
`$XDG_CACHE_HOME/depverdict/monomer_library/`, checked on every use, and
passed to REFMAC as `CLIBD_MON`. The geometry routes read CCP4's own
library, as above.

### geostd

The standard-geometry judge reads the geostd that Phenix ships, which
supplies the standard deviation every geometry Z-score is divided by. A
machine with both CCP4 and Phenix carries two copies that disagree for
about a thousand bond entries; `--doctor` prints which copy the judge
uses and warns when another is installed. Quote that copy beside any
geometry Z-score. Without a geostd the archive-geometry comparison
cannot run.

### Torsion distributions

Side-chain torsion verdicts read the MolProbity torsion tables. The
search order is `$DEPVERDICT_ROTA`, then the MolProbity data inside the
CCP4 installation (the newer `rota8000` generation), then Coot's copy
(the older `rota500`). `--doctor` prints the generation in use and any
present and unused.

## 7. Checking an installation

```bash
/path/to/depverdict/.venv/bin/depverdict --doctor          # readable report
/path/to/depverdict/.venv/bin/depverdict --doctor --json   # the same as data
```

`--doctor` reads the machine. The only file it may write is a cached
scan of the dictionary, in the user cache directory (`~/.cache/depverdict`
unless `XDG_CACHE_HOME` is set). The output below is
from a Linux machine with CCP4 9 and Phenix 2.2.1; the home directory is
shown as `~` and the checkout as `/path/to/depverdict`.

```text
depverdict environment check
============================================================
  OK  Python 3.13
  OK  gemmi    0.7.5  (reads mmCIF, PDB and MTZ)
  OK  numpy    2.5.3  (reflection arrays)
  OK  mcp      2.2.0  (only needed for the MCP server)
  OK  CCP4    (/opt/xtal/ccp4-9/bin)
        yes  refmac5  5.8.0431
        yes  coot  (version not read: running it opens a window)
        yes  molprobity.molprobity  (version unreadable)
        yes  phaser  2.8.3
  OK  CCP4 programs can be RUN: yes
        through /opt/xtal/ccp4-9/bin/ccp4.setup-sh
  --  Phenix  (not found; not required)

  reference chemistry:
    OK   CCD      ~/.cache/depverdict/components.cif
         52190 components; nothing in it was revised after 2026-11-13
         unused copy: 49897 components, newest 2026-04-03  /opt/xtal/ccp4-9/share/libcifpp/components.cif
         The date is the newest component revision IN the file, so the copy is no older
         than it. It is not a guarantee of completeness: a component released since
         then reads as absent, and an absence is evidence about this file first.
    OK   geostd   /opt/xtal/phenix-2.2.1-6174/lib/python3.11/site-packages/chem_data/geostd
         54028 component file(s); this is the copy the archive-geometry judge will use
         also installed: 37074 components  /opt/xtal/ccp4-9/lib/python3.9/site-packages/chem_data/geostd
    !!   more than one geostd is installed and they do not agree. Over the components they share, the two copies here differ on bond distance or its esd for about a thousand and on angle value or esd for several hundred. The esd is the denominator of a geometry sigma, so a verdict computed against one is not interchangeable with the same verdict against the other. Quote the copy above when reporting a geometry Z-score.
    OK   monomer library  /opt/xtal/ccp4-9/lib/data/monomers
         chosen as the library the refinement program reads, established from CLIBD_MON after sourcing /opt/xtal/ccp4-9/bin/ccp4.setup-sh, as depverdict.ccp4.run does before it starts a program
         35642 component file(s) in 37 directories; newest 2026-05-09
         states version 5.60, updated 16/02/22, read from /opt/xtal/ccp4-9/lib/data/monomers/list/mon_lib_list.cif
         That is the library's own statement. The date above is a filesystem
         mtime and is weaker: copying a file forward changes it.
    OK   density condition on an edit  only supported/supported_no_worse permits an automatic move
         ordered >= 1.2 sigma, weak < 0.6, difference density contradicts at <= -3.0, largest automatic fall 0.30
         outcomes: supported, needs_review, not_supported, unassessed. A run with no map must declare itself geometry-only.
    OK   torsion distributions  /opt/xtal/ccp4-9/lib/python3.9/site-packages/chem_data/rotarama_data/rota8000-leu.data
         generation rota8000, 3311 cells, 'Top8000 Leu (tt* and mp* removed)', digest 20b41384f56d0c09
         present and UNUSED: generation rota500, 17 table(s)  /opt/xtal/ccp4-9/share/coot/rama-data
         1 table(s) describe themselves as curated: LEU (Top8000 Leu (tt* and mp* removed))
         An absent cell in a curated table bounds what the library KEPT, not what it observed.

  what you can DO with what is installed:
    yes  inspect and check
    yes  re-refine after a change
    yes  rebuild or truncate a side chain
    yes  validate locally
    yes  solve a structure from scratch
    yes  generate ligand restraints

============================================================
Ready. Try:
  /path/to/depverdict/.venv/bin/depverdict YOUR_MODEL.cif --sf YOUR_DATA.mtz
  /path/to/depverdict/.venv/bin/depverdict --register      # connect to an AI assistant
```

What each part reports:

- **Python and modules.** The interpreter version and the installed
  version of gemmi, numpy and mcp. A missing module is printed with the
  `pip install` command that supplies it.
- **CCP4.** The `bin` directory found, each of `refmac5`, `coot`,
  `molprobity.molprobity` and `phaser` with its own version where the
  program states one without opening a window, and whether CCP4 programs
  can be run, with the setup script used. `version unreadable` means the
  program gave no version banner; `version not read` means the program is
  graphical and is not launched.
- **Phenix.** Whether `phenix.refine` is on `PATH`. See section 4 for
  confirming an installation that is not on `PATH`.
- **Reference chemistry.** The CCD in use with its component count and
  newest revision, and any unused copy; the geostd the archive-geometry
  judge will use, and a `!!` warning where copies disagree; the monomer
  library, how it was chosen, its size and its own stated version; the
  density thresholds an automatic coordinate edit is held to; the
  torsion distributions in use.
- **What you can do.** One line per capability, `yes` or `NO`, naming a
  missing program, or saying that the suite is installed and cannot be
  entered.

**Exit status.** `--doctor` exits 0 when Python is 3.11 or later and
gemmi and numpy are installed, and 1 otherwise. Optional pieces (mcp,
RDKit, CCP4, Phenix, the reference data) are reported and do not change
the status. `--doctor --json` exits on the same rule.

**Fields of `--doctor --json` worth reading:** `ready`,
`can_act_on_recommendations` (REFMAC and Coot both available),
`dependency_versions`, `program_versions`, `ccp4_environment`
(`can_run_ccp4_programs`, `setup_script`, `cannot_run_reason`),
`capabilities`, and `reference_chemistry`, which also carries `rdkit`
(whether RDKit is importable; the readable report does not print it).

**Programs `--doctor` does not check:** `pdftotext` (section 5), and
whether Phenix can be run when it is not on `PATH` (section 4).

## 8. Connecting an AI assistant (optional)

With the `mcp` extra installed, the server is `depverdict/server.py` run by
the checkout's virtualenv interpreter.

```bash
/path/to/depverdict/.venv/bin/depverdict --register           # print the configuration for the clients found
/path/to/depverdict/.venv/bin/depverdict --register --write   # also write it into Claude Desktop's config file
```

`--register` prints the `claude mcp add depverdict -- <python> <server.py>`
command for Claude Code and the `mcpServers` entry for any other client.
With `--write` it adds the entry to Claude Desktop's configuration file
where that client's configuration directory exists, creating the file if
needed, and refuses to overwrite a file that is not valid JSON.
No API key is requested or stored. An assistant without an MCP client can
be given `depverdict --brief MODEL --sf DATA` to paste instead.

## 9. Updating

| what | how | then |
|---|---|---|
| DepVerdict | `git pull` in the checkout, then `./.venv/bin/pip install -e .` (add the extras in use, for example `-e '.[mcp,ligand]'`) | `depverdict --doctor`, and restart any MCP client so it loads the new server |
| Python dependencies | `./.venv/bin/pip install --upgrade gemmi numpy` (and `mcp`, `rdkit` where used) | `depverdict --doctor` prints the versions now in use |
| the Chemical Component Dictionary | `python3 scripts/get_ccd.py --refresh`, weekly | `depverdict --doctor` prints the component count and newest revision |
| CCP4, its monomer library and torsion tables | CCP4's own update mechanism (`ccp4um` in a standard installation) | `depverdict --doctor`. A fetched dictionary stays in use while it defines more components than the one CCP4 ships. |
| Phenix | install the new release. Unless `$PHENIX` names one or Phenix is on `PATH`, the first match in reverse alphabetical order under the searched paths is used | confirm with `--what-would-be-sent` as in section 4 |

Re-running `./scripts/install.sh` reinstalls DepVerdict in editable mode,
runs the test gate and runs `--doctor`. It installs its dependencies
without `--upgrade`, so packages already present keep their versions.

After updating CCP4 or Phenix, a geometry Z-score or a restraint Z can
change for the same model, because the restraint library or geostd that
defines it has changed. Compare results only within one set of
versions, and keep the `--doctor --json` output beside a result that
will be quoted.
