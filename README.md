# MMMData

MMMData refers to the Multi-Modal Memory Dataset. The Multi-Modal Memory Dataset is a dense (many observations for a smaller number of participants) fMRI study being conducted at the University of Oregon. The goal is to better understand how the brain remembers sights and sounds and how doing so in traditional, experimental settings (unrelated, discrete series of trials) relates to doing so in more naturalistic settings (i.e., watching and recalling a video).

## Overview

This repository hosts project code and a wiki-like documentation site built with Jekyll (Just the Docs theme). Data is currently not publicly available.

- Documentation site: https://hulacon.github.io/mmmdata/
- Project code: root-level folders and files in this repo
- Guides to running the conversion, QC and feature-extraction code: [docs/repo/](docs/repo/README.md)

## Installing

Python 3.11 or newer. Two ways, depending on what you need:

- **The two tools** (`mmmget`, `mmmview`, and `resultsview`):
  `pip install mmmdata`, or pinned in a project's `requirements.txt` as
  `mmmdata @ git+https://github.com/hulacon/mmmdata@<tag or commit>`.
  That installs those three packages and their few dependencies, nothing else
  ([PYPI.md](PYPI.md) is its page).
- **A clone, everything works** (the MCP server, scripts, converters):
  `pip install -e "/path/to/mmmdata[pipeline]"`, adding `mcp` to the extras
  for the server. The clone's other packages (`core`, `neuroimaging`, ...) are
  found through `src/python`, which `bin/`, the scripts and the tests put on
  the path; they are not in the package.

Both put the `mmmview` command on the environment's PATH. On Talapas the
shared clone's `bin/mmmview` runs the same command with no install.

Either way, `MMMDATA_BIDS_ROOT` points the code at a copy of the dataset. The
first `mmmget` call lists the copy's files (seconds on a fast disk) and keeps
the list in `~/.cache/mmmdata` (`MMMDATA_CACHE_DIR` moves
it). It is redone by itself when the copy's files change, and nothing is
written into the copy.

## MCP server for agents

`bin/mmmdata-mcp` starts an [MCP](https://modelcontextprotocol.io) server
(`src/python/mmmdata_mcp`) that lets an AI agent query the dataset: BIDS
contents, the data catalog, QC metrics, stimulus features and plots. It reads
every path from `config/base.toml`, so it works against a copy of the dataset
anywhere once `config/local.toml` points at it (see `config/local.toml.example`).

- The default toolsets only read. The toolsets that write into the dataset,
  read the raw source tree or talk to SLURM are opt-in:
  `bin/mmmdata-mcp --list-toolsets` shows them, and `--toolsets` selects them.
- The interpreter needs this repo installed with the `mcp` extra
  (`pip install -e ".[mcp]"`). Set `MMMDATA_MCP_PYTHON` to choose it.
- Claude Code example (`.mcp.json`):
  `{"mcpServers": {"mmmdata": {"command": "/path/to/mmmdata/bin/mmmdata-mcp"}}}`

## Contributing

- For now, contributions are limited to team members

## License

Project **code** in this repository is free software, licensed under the **GNU
General Public License v3.0 or later** — see [LICENSE](LICENSE). It comes with no
warranty; you are free to use, modify, and redistribute it under the terms of
that licence.

The licence matches [duckbrain](https://github.com/hulacon/duckbrain)'s
deliberately: code is expected to move between the two repos, and GPL code cannot
land under a permissive licence without the copyright holder dual-licensing it
first. The corollary is that nothing here can be upstreamed into Apache-2.0
nipreps or MIT nipoppy as-is.

This covers **code only**. The MMMData **dataset** is not distributed in this
repository, is not public, and its licensing is a separate question tracked with
the dataset rather than settled here.
