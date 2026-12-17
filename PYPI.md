# mmmdata

Two tools for a copy of the Multi-Modal Memory Dataset (MMMData), a densely
sampled fMRI study of memory run at the University of Oregon:

- **`mmmget`**, a Python library that finds and loads the data: runs ready to
  analyse, their confounds, single-trial betas, and stimulus features.
- **`mmmview`**, a command that opens any folder or file of the dataset in your
  browser: a page for every folder saying what it holds, and interactive
  viewers for brain maps and surfaces, and for its tables.

```
pip install mmmdata
```

Python 3.11 or newer. Neither tool writes into your copy of the dataset.

## Start

```python
import os
os.environ["MMMDATA_BIDS_ROOT"] = "<your copy of the dataset>"

import mmmget
mmmget.files(dataset="raw", suffix="bold", ext=".nii.gz")   # a table, one row per file
mmmget.runs(subject="##", task="<label>")                   # preprocessed runs, ready to load
```

The first call lists the copy's files (seconds on a fast disk) and keeps the
list in `~/.cache/mmmdata` (`MMMDATA_CACHE_DIR` moves it). It is redone by
itself when the copy's files change.

```
mmmview <your copy of the dataset>        # browse it, folder by folder
mmmview <a .nii.gz or .func.gii file>     # open one map in a viewer
```

`mmmview` serves its pages on your own machine and prints a link with a key in
it; only that link opens them.

## More

- Documentation: https://hulacon.github.io/mmmdata/
- Source and issues: https://github.com/hulacon/mmmdata
