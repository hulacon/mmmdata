# Film features made here

Film features that no *2psy extractor produces live in `[paths] film_features_dir`,
one directory per set and version:

```
<film_features_dir>/
├── <set>/<version>/               tables (.csv) + <set>.meta.json, never rewritten
└── _modelrate/<set>/<version>/    what a model-rated set was built from
    ├── spec/                      the spec as first sent
    ├── batches/<batch id>.json    what was sent, with its estimate and cap
    └── batches/<batch id>.jsonl   every response, as it came back
```

Tables key on the registry's `stimulus_id`, with times in seconds. Every
`.meta.json` gives the inputs or prompt, the code version, and how far the set
has been checked against people: `provisional` (not yet compared with human labels, and
the comparison is planned), `none`, `partial` (something it rests on was
checked), `existing human data` or `new raters`, with a note saying what was
checked.

## Releasing a set

A staged set reaches `derivatives/stimuli_features/movies/` only through
`python -m filmfeatures.release <set> <version>`, which follows Contract B's
rules for sets from producers outside the *2psy suite. Because it writes under
the BIDS root, run it as a job:

```
sbatch scripts/filmfeatures_release.sbatch <set> <version> --dry-run   # check, print the plan
sbatch scripts/filmfeatures_release.sbatch <set> <version> [--record TEXT]
```

- **Time-grid tables** are split per film (`<film>/<stem>.csv` with its sidecar).
- **Other tables** go at set level as `<stem>_<table>.csv`, with `<stem>.meta.json`.
- **A tool's own files** are copied unchanged into `_native/<tool>/`.
- **`<set>.meta.json`** is written last. It lists every file and the
  validation label.

The tree holds one version of a set. A new version replaces the old one's
files; the same version again is refused, and so is any file another producer
wrote. `--withdraw` takes a released version out again (the files its
set sidecar lists, then the sidecar, and any `GeneratedBy` entry no other set
needs); the staged copy stays. Each producer module declares what the release needs in its `CONTRACT`
(stem, labels, windows, nulls); the release refuses a column without a
prefix, a description, a window (time tables) or a null rule for its empty
cells.

## Shots and editing pace

`python -m filmfeatures.editing` calculates them from `[paths] film_cuts_table`.
`shots.csv` has one row per shot, `frames.csv` one per 0.5 s and `films.csv` one
per film. Column meanings are in the `.meta.json`. Dissolves and fades don't
count as cuts, and a cut the detector missed joins two shots into one. Misses
are more common in some films than others, so check `editing_n_rejected` before
comparing two films' pace.

To add back cuts the detector turned down but a later check confirmed, pass
`--added-cuts <csv>` with columns `stimulus_id` and `time`, one row per
rejected candidate at its time in the cuts table, and `--version` for the new
version. Anything else in the file is an error. `films.csv` then counts the
added cuts in `editing_n_added`.

## Causal links between events

`python -m filmfeatures.causal --run <dir> --tag <method_model> --prompt-file <txt>`
stages narRaters' causal-link ratings (Chen lab; non-commercial research
licence) as the set `causal-links`. `--run` is the rating driver's directory
(layout in the module docstring). `links_<level>` has one row per event pair
any run linked, with the number of runs and the mean rating; `events_<level>`
has each event's degree and weighted degree, averaged over runs and z-scored
within the film. A self-pair is dropped, and a pair rated twice in one run is
counted once; the sidecar counts both. narRaters' input and output workbooks
are staged under `_native/narraters/`.

## Ratings by a Claude model

The code is `src/python/modelrate`. It needs the `anthropic` package and an API
key in a file only you can read (`chmod 600`). Don't export the key: that moves
other Claude tools onto the same bill.

1. **Write** a spec and check it: `python -m modelrate check <spec dir>`.
2. **Pilot** about 50 random units:
   `python -m modelrate pilot <spec dir> --cap-usd 5 --key-file <file>`, then
   `fetch` once the batch ends. Read the answers against the film.
3. If the prompt needs changing, give the spec a new version and pilot again.
4. **Estimate** the rest from what the pilot cost: `python -m modelrate estimate <spec dir>`.
5. **Submit** under an agreed cap, then `fetch`. `submit` needs at least 20
   answered calls in the same spec version, so a new version (even a larger
   set with the same prompt) gets its own pilot first.
6. **Build** the table: `python -m modelrate build <spec dir>`.

Run from `src/python`, or with the repo installed. `pilot` and `submit` are the
only commands that cost money. `--root` and `--registry` default to the
dataset config; in an environment that can't load it, pass both.

### The cap

`--cap-usd` is the most one spec version may cost in all, counting what it has
already spent. Nothing is sent if the estimate doesn't fit under it.

- **Before a pilot** nothing is known about output length, so the estimate is a
  ceiling: the counted input, with every call writing `max_tokens`. The real
  cost is usually far lower. To pilot under a small cap, lower `max_tokens`,
  but leave room for the model's thinking, which counts as output.
- **After a pilot** the estimate is the measured mean cost per call, plus three
  standard errors or 10 %, whichever is larger. It needs at least 20 calls.

The cap is checked before sending. It can't stop a batch that is already
running. Prices are in `modelrate.cost.PRICES` with the date they were read;
check them before a large run.

### The spec

A directory with `rating.toml` and a units table. Questions are written as in a
[human labeling task](human-labels.md), and answers are checked by the same rules.

```toml
set_id     = "example-shots"
version    = "0.1.0"
title      = "What each shot shows"
model      = "claude-opus-5-5"
effort     = "medium"
max_tokens = 4000
repeats    = 1
units      = "units.tsv"
system     = "You describe shots from films. Judge only what is visible."
prompt     = "These frames are from one shot, in order. Answer each item."

[questions.scale]
type    = "choice"
prompt  = "How close the camera is to the main subject."
choices = ["close", "medium", "wide", "unclear"]

[questions.people]
type   = "int"
prompt = "How many people are visible, up to 10."
min    = 0
max    = 10
```

The units table (TSV) has one row per thing to rate:

| column | |
|---|---|
| `unit_id` | 1–56 letters, digits, `_` and `-`; unique |
| `stimulus_id` | as in the stimulus registry |
| `onset`, `offset` | seconds; both or neither |
| `images` | image files in order, joined by `\|`, relative to the spec |
| `text` | text shown before the prompt |

### Rules

- Once sent, a spec version is fixed, images included. A change needs a new version.
- A response that stopped early or broke a question's rules is kept but not
  used. The call is sent again once, then listed as having no valid answer.
  Nothing is filled in.
- `submit` and `pilot` refuse to run while a batch hasn't been fetched, so
  nothing is paid for twice.
