---
title: mmmview
parent: Tools
has_children: true
has_toc: false
nav_order: 0
---

# mmmview

`mmmview` turns your copy of the dataset into pages in your web browser. Each
folder gets a page that says what it is and what it holds. Each brain map gets
an interactive viewer, and each stimulus-feature table opens as a table or a
dashboard. Nothing is written into your copy: the pages are made as you ask
for them, and the viewers are kept in a cache folder of your own.

This guide follows one path through a copy of the shared dataset
(`mmmdata-share`). Every command below was run on that copy from a plain
`pip install mmmdata`. The [mmmview reference](code/tools_mmmview) lists every
option.

## Install

You need Python 3.11 or newer.

```bash
pip install mmmdata
```

This installs `mmmview`, `mmmget` (the Python loader, see the
[mmmget guide](mmmget-guide)) and nothing from the lab's processing code. A fresh
virtual environment with it is about 420 MB.

## Open your copy

Give `mmmview` the folder your copy is in:

```bash
mmmview /path/to/mmmdata-share
```

It starts a small web server on your machine and opens your browser at the
top of the dataset. The terminal shows the link, for example:

```text
serving /path/to/mmmdata-share

  http://127.0.0.1:8471/?key=Zr8sP1vQe4-wN7cT0yHkL2mAx9dB6uJf

Only someone with this link can open it. Press Ctrl-C to stop.
```

The `key` changes each time `mmmview` starts, and the server refuses any
request without it. That matters on shared machines, where other users can
reach your ports. The pages live as long as the command runs, so press Ctrl-C
to stop it.

![The top page of the dataset: version, one row per folder with what it is, its file count and size, and the participants table behind a click.](images/mmmview/top-page.png)

Every folder page has the same parts, each shown only when it applies:

- **Folders**, with a line on what each one is, and its file count and size.
- **Runs and files**: one row per run, one column per kind of file. A dash
  means that file does not exist for that run.
- **Scan settings** for the runs, and **the same scans elsewhere**: the
  preprocessed and quality-control versions of this folder's runs.
- **Pictures, sound and video**, played in the page.
- **Tables**, with their first rows and what each column means.
- **How to load it in Python** with `mmmget`, and the folder's README.
- **Every file**, so nothing in the folder is hidden.

The table of participants, and each participant's table of sessions, stay
folded until you open them.

![A session's functional folder: a row per run with its BOLD, events, physiology and single-band reference, then the scan settings.](images/mmmview/func-folder.png)

## View a brain map

A **view** button next to a map opens it in an interactive viewer: a
volume over an anatomical image, or a cortical surface. The first click builds
the view, which can take some seconds for a large map, and later clicks reuse
it. Files too large for one page, such as a whole BOLD run or a series of
single-trial betas, get no view button. Their folders still list them.

You can also open one file straight from the terminal:

```bash
cd /path/to/mmmdata-share
mmmview derivatives/nilearn_glm/sub-03/func/sub-03_task-TBencoding_space-T1w_contrast-firstVsLater_stat-z_desc-referenceOLS_statmap.nii.gz
```

This one writes a single HTML file (46 MB) and opens it in your browser.

A volume opens as three slices and a 3D view. Click to move the crosshair,
scroll to change slice, and drag the 3D view to turn it. The panel on the
right shows the value (or, for an atlas, the region) and coordinates at the
crosshair. It also picks which map is shown and sets its opacity and, for
statistical maps, its threshold. On a surface, drag to rotate and scroll to
zoom.

![A volume view: coronal, sagittal and axial slices and a 3D view of an atlas in color over a template brain, with the region at the crosshair and the opacity control on the right.](images/mmmview/volume-view.png)

*An example of the volume view: the Schaefer 2018 atlas (100 parcels, colored
by network) on the MNI152 template brain. Maps from the dataset open the same way.*

## Find results by name

Three commands find results by subject and task instead of by path. Run them
from inside your copy. With fewer names, each one lists what exists.

**GLM contrast maps.** `glm` lists every fit; give a subject and a task to
open them:

```text
$ mmmview glm 03
sub-03  TBencoding   pooled     1 contrasts  space MNI152NLin2009cAsym,T1w,fsnative  desc referenceAR1,referenceOLS  stat effect,t,variance,z
sub-03  floc         ses-03    10 contrasts  space MNI152NLin2009cAsym,T1w,fsnative  desc referenceAR1,referenceOLS  stat effect,t,variance,z
sub-03  motor        ses-30     4 contrasts  space MNI152NLin2009cAsym,T1w,fsnative  desc referenceAR1,referenceOLS  stat effect,t,variance,z

$ mmmview glm 03 TBencoding --space T1w
```

Each view holds one space and statistic (and hemisphere, on a surface), with
every contrast as a layer you can turn on and off. The defaults are the pooled fit, z maps
and the AR(1) model; `--ses`, `--space`, `--desc` and `--stat` choose others.
Names match by their start or any part (`tb` finds `TBencoding`).

**pRF maps** (population receptive fields, from the retinotopy runs):

```text
$ mmmview prf
sub-03  space T1w,fsnative  variants prf,negprf  params R2,angle,eccentricity,exponent,gain,sigma,size
...
$ mmmview prf 06 --space T1w
```

Maps are masked to voxels where the model explains more than a set share of
the variance (`--r2-floor`, in percent).

**Stimulus features.** `stimfeat` lists the stimulus sets, then a set's
models, then opens one:

```text
$ mmmview stimfeat
movie_cues   30 models
movies       49 models  + 65 films (--film), model 'timeline'
shared1000   45 models  + 1 films (--film)
twp1000      16 models  + 2 films (--film)
tb           composed runs: 6 subjects, 477 runs  (mmmview stimfeat tb SUB SES RUN)

$ mmmview stimfeat twp1000
psytwill  psytwill_space_audio psytwill_space
word2psy  clap_text clip_text ebind_text emotion fasttext gpt2_surprisal interaction lexical_norms ...

$ mmmview stimfeat twp1000 lexical_norms
$ mmmview stimfeat movies timeline
```

`stimfeat movies timeline` opens the films' timeline viewer, which comes with
the copy. `stimfeat tb 03 04` lists one session's trial-based runs, each with
its stimulus features laid out on the scan's time grid.

## Feature dashboards need the feature tools

Feature tables always open as tables. The interactive dashboards are drawn by
the programs that computed the features: `viz2psy` (images and video),
`aud2psy` (sound), `word2psy` (text) and `psytwill` (the film timeline).
These are not on PyPI. Where one is missing, the folder page says which
dashboards it would draw and how to install it:

![A stimulus-feature folder whose page says that 28 dashboards need word2psy, gives the install command, and still shows the tables.](images/mmmview/feature-folder.png)

The command says the same thing:

```text
$ mmmview stimfeat twp1000 lexical_norms
word2psy is not installed here. It is not on PyPI; to build the dashboards,
install from GitHub: pip install "word2psy @ git+https://github.com/hulacon/word2psy".
word2psy brings torch. ...
```

Install a tool so that its command is on your `PATH` (for example, into the
activated environment you run `mmmview` from), and the dashboards appear.
`viz2psy`, `aud2psy` and `word2psy` each bring PyTorch and their models'
packages, a large install. `psytwill` is small.

## On a remote machine

If your copy is on a cluster or a server, run `mmmview` there and open the
pages in the browser on your own computer:

- **VS Code with Remote-SSH:** open the printed link; VS Code forwards the
  port for you.
- **Otherwise,** forward the port over SSH from a terminal on your own
  computer, then open the printed link there. `mmmview` prints the command
  when it sees an SSH or SLURM session:

  ```bash
  ssh -N -L 8471:localhost:8471 you@remote.host
  ```

  On a cluster where you run on a compute node, you may need to forward
  through the login node (`ssh -J you@login.host -N -L 8471:localhost:8471 you@node`).

If port 8471 is taken, for example by another `mmmview`, start it with
another port: `mmmview serve /path/to/mmmdata-share --port 0` picks any free
one and prints it.

Use the view buttons on the pages rather than `mmmview FILE` there:
`mmmview FILE` writes an HTML file on the remote machine, which your browser
cannot open unless you copy the file over.

## Where the views go

Views are kept in `~/.cache/mmmview` (set `MMMVIEW_CACHE_DIR` to move it). A
view is rebuilt only when its inputs change. Delete the folder whenever you
like; views are rebuilt on the next click.

A few views come with the copy, inside `viz/` folders, such as the films'
timeline. Those open where they are.

## When something goes wrong

| You see | What to do |
|---|---|
| `port 8471 is already in use` | another `mmmview` is running; stop it, or pass `--port 0` |
| `no feature tree at ...`, `no maps index at ...` | run `glm`, `prf` and `stimfeat` from inside your copy, or pass `--deriv-root /path/to/mmmdata-share/derivatives` |
| `cannot place ...: no such file` | the path is wrong, or relative to another folder; check it with `ls` |
| `... is not installed here` | a feature tool is missing; see [above](#feature-dashboards-need-the-feature-tools) |
| a page asks for its link | open the full link `mmmview` printed; it changes each time it starts |

Exit codes, for scripts: 0 built or opened, 2 the path could not be placed,
3 the viewer could not be built.
