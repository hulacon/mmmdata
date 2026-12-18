---
title: Load the data with mmmget
parent: Tools
nav_order: 1
---

# Load the data with mmmget

`mmmget` is a Python package that loads analysis inputs from your copy of
the dataset: the preprocessed runs, their confound regressors, the stimulus
features of what was on screen, and single-trial betas. You ask for data by
subject, task and model name rather than by path, and `mmmget` finds the
files.

This guide follows one path through a copy of the shared dataset
(`mmmdata-share`). Every example below was run on that copy from a plain
`pip install mmmdata`, and the outputs are copied from that run. The
[mmmget reference](code/mmmget) lists every function and option.

## Install and point it at your copy

You need Python 3.11 or newer.

```bash
pip install mmmdata
```

This installs `mmmget` and `mmmview` (see the
[mmmview guide](mmmview-guide)). Tell `mmmget` where your copy is by
setting `MMMDATA_BIDS_ROOT` to its top folder (the one holding `sub-*/` and
`derivatives/`):

```bash
export MMMDATA_BIDS_ROOT=/path/to/mmmdata-share
```

Without it, the first call says that no dataset was found and asks for
the copy's top folder.

## Find runs

`runs()` lists the preprocessed BOLD runs:

```python
>>> import mmmget
>>> runs = mmmget.runs()
mmmget: indexing /path/to/mmmdata-share (first use, or its files changed) ...
mmmget: 43,444 files in 11 s
>>> len(runs)
903
```

The first call indexes your copy, which takes about ten seconds. The index is
kept in `~/.cache/mmmdata` (set `MMMDATA_CACHE_DIR` to move it). Later calls,
in this session or the next, reuse it and take under a second. If files in
the copy change, the next call indexes it again. Nothing is written into
the copy.

Narrow the list with `subject`, `session`, `task` and `run`. Subjects and
sessions take bare labels (`"03"`) or full ones (`"sub-03"`):

```python
>>> tb = mmmget.runs(subject="03", task="TBencoding")
>>> run = tb[0]
>>> run.subject, run.session, run.task, run.run, run.space
('03', '04', 'TBencoding', '01', 'MNI152NLin2009cAsym_res-2')
>>> run.bold.name
'sub-03_ses-04_task-TBencoding_run-01_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz'
>>> run.events.name
'sub-03_ses-04_task-TBencoding_run-01_events.tsv'
>>> run.confounds.name
'sub-03_ses-04_task-TBencoding_run-01_desc-confounds_timeseries.tsv'
```

Each run carries the full paths of its preprocessed BOLD series (`bold`),
brain mask (`mask`), reference image (`boldref`), confounds table
(`confounds`) and raw events file (`events`). A field is `None` when the
copy has no such file for that run.

Runs come in MNI space at 2 mm unless you ask for another. `space="T1w"`
gives each participant's anatomical space:

```python
>>> t1w = mmmget.runs(subject="03", task="TBencoding", space="T1w")
>>> t1w[0].bold.name
'sub-03_ses-04_task-TBencoding_run-01_space-T1w_desc-preproc_bold.nii.gz'
```

## Find any file

`files()` finds files by their BIDS entities and returns a table with one
row per file. Give it a run to stay within that run, and `dataset` to
choose a folder under `derivatives/`:

```python
>>> masks = mmmget.files(run, dataset="fmriprep", suffix="mask")
>>> masks[["space", "res", "desc", "ext"]]
                 space  res   desc      ext
0                  NaN  NaN  brain  .nii.gz
1  MNI152NLin2009cAsym    2  brain  .nii.gz
2                  T1w  NaN  brain  .nii.gz
```

Its columns are `dataset`, `path` and the entities (`sub`, `ses`, `task`,
`run`, `space`, `res`, `desc`, `datatype`, `suffix`, `ext`, and any other
entity the folder uses, such as `stat` for statistical maps). Any entity
can be a filter:

```python
>>> glm = mmmget.files(dataset="nilearn_glm", subject="03", task="TBencoding", stat="z")
>>> len(glm)
8
```

`file()` is the same query when you expect exactly one file. It returns
the file's full path. If more than one file matches, it names them and
the entities that tell them apart:

```python
>>> mmmget.file(run, dataset="fmriprep", suffix="boldref")
LookupError: 4 files match sub-03 ses-04 task-TBencoding run-01 suffix=boldref: ...
They differ in ['space', 'res', 'desc']; filter on one of those
>>> mmmget.file(run, dataset="fmriprep", suffix="boldref", space="T1w").name
'sub-03_ses-04_task-TBencoding_run-01_space-T1w_boldref.nii.gz'
```

## Confound regressors

`confounds()` returns a run's nuisance regressors under a named regime, a
fixed set of fMRIPrep columns plus a drift model:

```python
>>> design = mmmget.confounds(run, regime="base")
>>> list(design.columns.columns)
['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z', 'poly_1', 'poly_2']
>>> design.n_vol, design.n_nss, design.n_regressors, design.dof_resid
(210, 0, 8, 201)
```

`design.columns` has one row per volume. `design.nss` marks the volumes
fMRIPrep flagged as not yet at steady state. They are kept out of the
regressors, so drop those rows, or give each one its own column in a GLM.
`dof_resid` is the degrees of freedom left once the regressors, those
volumes and an intercept are removed.

The regimes:

| regime | regressors |
|---|---|
| `none` | intercept only |
| `drift` | linear + quadratic drift |
| `base` | 6 motion parameters + drift |
| `basecsfwm` | `base` + mean CSF + mean white matter |
| `baseacc6` | `base` + the first 6 aCompCor components |
| `base12fd` | 6 motion + their derivatives + framewise displacement + drift |
| `base12fdcsfwm`, `base12fdacc6`, `base12fdacc20` | `base12fd` + CSF/WM, or 6 or 20 aCompCor components |
| `gsr` | the global signal alone |
| `reference` | 6 motion + 6 aCompCor, with fMRIPrep's cosine drift terms |

To compare a result across regimes, `regimes="standard"` returns the
comparison set the lab uses, one design per regime:

```python
>>> designs = mmmget.confounds(run, regimes="standard")
>>> list(designs)
['none', 'base', 'basecsfwm', 'baseacc6', 'base12fdacc20', 'gsr']
```

For other columns of the fMRIPrep table, pass `columns=` and get them as
they are, with no drift model:

```python
>>> fd = mmmget.confounds(run, columns=["framewise_displacement"])
>>> fd.shape
(210, 1)
```

## Stimulus features

`features()` returns a model's features for what a participant saw or
heard. Model names are those in the dataset's stimulus-feature folders;
`mmmview stimfeat SET` lists them for each stimulus set.

**One row per trial.** Given a run, it reads the run's events and returns
one row per stimulus event:

```python
>>> clip = mmmget.features(run, model="clip")
>>> clip.shape
(61, 518)
>>> clip.iloc[:3, :7]
   event_row  onset  duration trial_type stimulus_set          stimulus_id  clip_000
0          0    9.0       3.0      image   shared1000  shared0998_nsd72606 -0.024207
1          2   13.5       3.0      image   shared1000  shared1000_nsd72949 -0.014163
2          4   18.0       3.0      image   shared1000  shared0999_nsd72720  0.041819
```

`event_row` is the event's row in the events file, so you can join the
table back to it.

**One row per volume.** `grain="TR"` places the features on the run's
volumes. They are shifted by the standard hemodynamic delay (4.5 s, which
is 3 volumes at a TR of 1.5 s), so each column is named `<feature>@d3`:

```python
>>> clip_tr = mmmget.features(run, model="clip", grain="TR")
>>> clip_tr.shape
(210, 515)
>>> clip_tr.iloc[8:11, :4]
    volume  onset  clip_000@d3  clip_001@d3
8        8   12.0          NaN          NaN
9        9   13.5    -0.024207      0.06301
10      10   15.0    -0.024207      0.06301
```

The first image came on at 9.0 s, so its features start at the volume
beginning at 13.5 s.

A `coverage@d3` column gives the share of each volume that a stimulus
filled. A volume with no stimulus is NaN, never zero. `delays=[3, 4, 5]`
gives several delays at once, one set of columns per delay.

**One row per stimulus.** Without a run, name the stimulus set
(`shared1000` images, `twp1000` words, or `movies`):

```python
>>> gist = mmmget.features(model="gist", stimulus_set="shared1000")
>>> gist.shape
(1000, 512)
```

When a model has more than one table for a set, `features()` names them
and asks you to choose with `group=`:

```python
>>> mmmget.features(model="lexical_norms", stimulus_set="twp1000")
AmbiguousGroup: model 'lexical_norms' is in several twp1000 groups ['twp1000_word_chunks', 'twp1000_word_words']; pass group= to choose one
>>> words = mmmget.features(model="lexical_norms", stimulus_set="twp1000", group="twp1000_word_words")
>>> words.shape
(1001, 24)
```

What a NaN means for each feature (no face in the image, an unvoiced
sound) is in `df.attrs["mmmget"]["nulls"]`, with the model's version.

## Films and other selections

`select()` names a set of events once: by film, by event type
(`"image"`, `"word"`, `"movie"`...), or by stimulus id. Pass it to any
getter with `select=`. `.runs()` finds the runs that hold those events:

```python
>>> hero = mmmget.select(film="hero")
>>> nat = hero.runs(subject="03")
>>> [r.session for r in nat]
['22']
>>> loud = mmmget.features(nat[0], model="loudness", grain="TR", select=hero)
>>> loud.shape
(204, 8)
>>> loud.iloc[:3, :6]
   volume  onset  event_row trial_type stimulus_id  loudness_db@d3
0     526  789.0         11      movie        hero      -37.299033
1     527  790.5         11      movie        hero      -37.619567
2     528  792.0         11      movie        hero      -36.889800
```

With volumes, the selection keeps the volumes of each event's window,
shifted by the same 4.5 s. With trials, it keeps the selected trials.
The BOLD data is never shifted. Use the `volume` column to index a BOLD
series you load yourself.

## Single-trial betas

`betas()` loads the single-trial response estimates of the trial-based
runs (GLMsingle). Ask for `variant="fmriprep"`, the fit in this copy
(see [below](#what-a-copy-does-not-have-yet) for why):

```python
>>> b = mmmget.betas(run, variant="fmriprep")
>>> b.data.shape, b.shape
((61, 1082035), (97, 115, 97))
>>> b.trials[["session", "run", "onset", "stimulus_id"]].head(3)
  session     run  onset          stimulus_id
0  ses-04  run-01    9.0  shared0998_nsd72606
1  ses-04  run-01   13.5  shared1000_nsd72949
2  ses-04  run-01   18.0  shared0999_nsd72720
```

`b.data` has one row per trial and one column per voxel of the grid
`b.shape`. `b.trials` describes each row. `masked()` keeps the voxels in a
mask on the same grid, such as the run's brain mask:

```python
>>> import nibabel as nib
>>> b.masked(nib.load(run.mask)).shape
(61, 237402)
```

Give a list of runs to stack them, and `select=` to keep some trials:

```python
>>> trials = mmmget.select(trial_type="image")
>>> mmmget.betas(tb[:2], variant="fmriprep", select=trials).data.shape
(122, 1082035)
```

`space="fsaverage6"` gives the same betas as grayordinates (cortical
vertices and subcortical voxels; 89,820 columns), and `b.axis` says which
column is which.

## What a copy does not have yet

Three getters stop with an error that says why, rather than guessing:

| call | what you see | what to do |
|---|---|---|
| `betas(run)` | no betas are catalogued for variant `'fmriprep_nordic'` | pass `variant="fmriprep"`. The default names a fit the dataset does not have |
| `roi(...)` | there is no atlas folder at `.../derivatives/atlases` | the copy has no atlases. With atlases of your own, set `atlases_dir` in an `[mmmget]` table of a config file |
| `events(run)` | open decision D6 | the lab has not settled how conditions are labelled. Read the run's events file yourself, as below |

```python
>>> import pandas as pd
>>> events = pd.read_csv(run.events, sep="\t")
>>> list(events.columns)[:8]
['onset', 'duration', 'onset_actual', 'duration_actual', 'trial_type', 'modality', 'subj_num', 'ses_num']
```

The columns are described in the events file's JSON sidecar, and on the
events folder's page in `mmmview`.

## What a result was built from

Each getter records what it was asked for. When you pass a non-standard
option, such as `variant="fmriprep"`, `columns=` or a selection with a
buffer, the record says so:

```python
>>> mmmget.provenance_records()[-1]
{'getter': 'betas', 'standard': False, 'reason': "variant='fmriprep': not the standard fmriprep_nordic fit (F8)", ...}
```

`mmmget.reset_provenance()` clears the record. `mmmget.write_result()`
writes a table and a chart spec with that record attached, as a page
`mmmview` can show. The [reference](code/mmmget) has the details.

## When something goes wrong

| You see | What to do |
|---|---|
| `No dataset at ...: it has no dataset_description.json` | set `MMMDATA_BIDS_ROOT` to the top folder of your copy |
| `mmmget: indexing ...` on every call | the copy's files are changing, or the cache folder cannot be written; check `~/.cache/mmmdata` or set `MMMDATA_CACHE_DIR` |
| `N files match ...; filter on one of those` | add the entities it names to `file()` |
| `AmbiguousGroup: ... pass group= to choose one` | pass one of the groups it lists |
| `task='...' does not occur in ...; known values: [...]` | labels are exact and case-sensitive (`TBencoding`, not `tbencoding`); use one of the values it lists |
