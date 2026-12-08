# Human labels

How a labeling task is written down, and how raters' answers become a table.
The code is `src/python/labels`.

1. **Write** a task spec and check it: `python -m labels check <task dir>`.
2. **Publish** it: `python -m labels publish <task dir>` freezes the spec and
   writes the form file to upload to the collection site.
3. Raters answer on the form, and the answers are exported as one file.
4. **Ingest** the export: `python -m labels ingest <export> --dry-run`, then
   without `--dry-run`.
5. **Read** the table: `labels.read_ratings("<task id>")`.

Run from `src/python`, or with the repo installed. The labels directory is
`[paths] labels_dir` in `config/base.toml` and must exist.

```
<labels_dir>/
├── tasks/<task_id>/<spec_version>/    task.toml + items table, never edited
├── forms/<task_id>.json               what the form is drawn from
├── exports/<time>.json                every export ingested, unchanged
└── ratings/<task_id>/
    ├── ratings.tsv                    accepted answers, one row per answer
    ├── ratings.json                   which export and which specs built it
    ├── refused.tsv                    rows that broke their spec, and why
    └── notes.tsv                      gaps, overlaps and long segments
```

## The task spec

A directory with `task.toml` and an items table. There are two shapes.

**`rate`**: the same questions about each item.

```toml
task_id      = "example-rating"
spec_version = "0.1.0"
title        = "Rating pictures"
shape        = "rate"
stimulus_set = "shared1000"
tier         = "deid"
card         = "https://example.org/rating-card"
items        = "items.tsv"

[questions.pleasant]
type   = "int"
prompt = "How pleasant is this picture?"
min    = 1
max    = 7

[questions.setting]
type    = "choice"
prompt  = "Where was it taken?"
choices = ["indoors", "outdoors", "can't tell"]

[questions.comment]
type     = "text"
prompt   = "Anything odd about it?"
required = false
```

**`segment`**: the rater divides each item into spans of time, at one or more
levels. Every segment has a `start` and an `end` in seconds; they are built in.

```toml
task_id      = "example-segmentation"
spec_version = "0.1.0"
title        = "Marking events in films"
shape        = "segment"
stimulus_set = "movies"
tier         = "deid"
card         = "https://example.org/segmentation-card"
items        = "items.tsv"
held_out_for = ["the model these labels will test"]

[levels.B]
name  = "Events"
max_s = 45

[levels.B.questions.label]
type       = "text"
prompt     = "A few words naming the event"
max_length = 120

[levels.C]
name   = "Steps"
within = "B"
max_s  = 15

[levels.C.questions.description]
type   = "text"
prompt = "What happens?"
```

| Key | Meaning |
|---|---|
| `title`, a level's `name` | what raters see in place of the IDs |
| `stimulus_set` | one table of the stimulus registry. IDs are unique only within a set |
| `tier` | `deid` only: nothing here restricts who can read the answers |
| `card` | the page that tells raters why and how |
| `items` | a TSV in the same directory with a `stimulus_id` column, and a `media` column: the file's path in the collection site's document library (needed to publish) |
| `held_out_for` | models these labels will test, so nobody tunes on them first |
| `type` | `int`, `number` (both take `min`, `max`), `choice` (`choices`), `text` (`max_length`) |
| `required` | default true |
| `within` | each segment should sit inside one segment of that level |
| `max_s` | suggested longest segment |

An unknown key is an error. Once answers have been ingested under a version, its
files must not change: give any change a new `spec_version`. Answers under
different versions are never pooled.

## The export

One JSON file, a **full snapshot** of the tasks it names. It must not carry
names, email addresses or account IDs. Whatever writes it replaces each account
with a rater ID and leaves out rows whose author has none.

```json
{
  "format": "mmmdata-labels-export",
  "format_version": 1,
  "exported_at": "2000-01-02T00:00:00Z",
  "tasks": ["example-segmentation"],
  "held_back": 0,
  "rows": [
    {
      "row_id": 1,
      "task_id": "example-segmentation",
      "spec_version": "0.1.0",
      "rater_id": "r01",
      "stimulus_id": "film-a",
      "level": "B",
      "created_at": "2000-01-01T10:00:00Z",
      "modified_at": "2000-01-01T10:00:00Z",
      "answers": {"start": 0, "end": 41, "label": "Arrives"}
    }
  ]
}
```

`level` is `""` for a `rate` task. `held_back` counts the rows left out. Times
need a UTC offset.

## What ingest does with trouble

| Trouble | Result |
|---|---|
| The file: a field the format lacks, a `rater_id` that is not `r` and digits, an edited spec, an export older than the last one | nothing is written |
| Rows of the last export are missing | nothing is written, unless `--allow-removals` says they were deleted on purpose |
| A row breaks its spec, or a rater answered one item twice | the row is refused (both rows, for a repeat) and listed; the rest go in |
| Segments leave a gap, overlap, run long, cross a parent or stop early | kept, and listed in `notes.tsv` |

Fix a refused row where it was collected, then export again. Ingest never
repairs an answer, fills a blank or picks between two. Exit status: 0 clean, 1
some rows refused, 2 nothing written.
