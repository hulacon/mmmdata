---
title: Tools
nav_order: 40
has_children: true
---

# Tools

Two tools for working with a copy of the dataset:

- [mmmget](code/mmmget): a Python package that loads analysis inputs (runs,
  confounds, stimulus features, single-trial betas, regions of interest)
  ([guide](mmmget-guide)).
- [mmmview](code/tools_mmmview): a command that opens the dataset in your
  browser ([guide](mmmview-guide)). `mmmview` with no path, or with a folder, opens a page about the
  folder: what it holds, which files exist for each run, tables with their
  column meanings, pictures and sound, and a link to view each brain map. With
  a file, it opens the interactive view of that file.

In a copy of the dataset, run `mmmview` from anywhere with the path of the
copy, for example `mmmview mmmdata-share`. For `mmmget`, set
`MMMDATA_BIDS_ROOT` to that path. Its first call lists the copy's files, and
later calls reuse the list. Both read only that copy and never write to it.

Install both with `pip install mmmdata` (Python 3.11 or newer). They come
from the [mmmdata](https://github.com/hulacon/mmmdata) repository. The code that converted and processed the
dataset is in the same repository and is
[documented there](https://github.com/hulacon/mmmdata/tree/main/docs/repo).
