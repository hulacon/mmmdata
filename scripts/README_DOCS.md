# How the documentation site is built

The site (https://hulacon.github.io/mmmdata/) has two parts:

| Part | Location | Source | Updated by |
|------|----------|--------|------------|
| Dataset | `docs/doc/shared/` | `mmmdata-docs` (git submodule) | `update-shared-docs.yml` |
| Tools | `docs/doc/tools.md`, `docs/doc/*-guide.md`, `docs/doc/code/` | Hand-written pages, plus docstrings | `pages.yml`, which runs `update_docs.sh` |

## What goes on the site

**Only what is listed.** The site covers the dataset and the tools people use on a
copy of it. All other code is documented in the repo: docstrings, the READMEs in
`scripts/`, and the guides in [`docs/repo/`](../docs/repo/README.md), which the
site build excludes. This is about what the site presents, not about access: the
whole repository is public.

To add a package or a command-line tool:

1. Add it to `PACKAGES` or `TOOLS` in `scripts/update_docs.sh`.
2. Add it to `SITE_CODE` in `tests/test_site_pages.py`.
3. Write its guide, `docs/doc/<name>-guide.md`, with `title: <name>` and
   `parent: Tools`. This is its one entry under Tools; the generated reference
   goes under it. Link the reference from the guide.
4. Link the guide from `docs/doc/tools.md`.

A new hand-written page goes in `SITE_PAGES` in the same test. The test fails if
the site would publish a page that is not listed, or if a listed one is missing.

## Generated pages

The pages in `docs/doc/code/` are built in CI on every deploy and are gitignored,
so they cannot drift from the code. To preview them:

```bash
./scripts/update_docs.sh                          # into docs/doc/code/
OUTPUT_DIR=/some/dir ./scripts/update_docs.sh     # or somewhere else
```

- **A package** gets an index (`<package>.md`) and a page per module
  (`<package>_<module>.md`). A subpackage is listed separately, by its dotted
  name.
- **A tool** gets one page (`tools_<script>.md`): its module docstring, which is
  its user guide. Its internal functions are not listed.
- A listed package or script that does not exist is an error.

`python scripts/generate_docs.py --help` lists the generator's options.

## What Gets Documented

- **Public functions** — top-level functions not starting with `_`, excluding
  `main()` entry points.
- **Public classes** — including dataclass fields and public methods.
- **Module docstrings** — shown at the top of each module page.

In all rendered prose, a `<` outside a code span is escaped: kramdown would
otherwise emit `<name>` as an HTML tag and the browser would hide it.

Private helpers (`_name`) and CLI entry points (`main`) are intentionally
excluded.

## Docstring Format

Functions and classes should use NumPy-style docstrings:

```python
def example_function(param1: str, param2: int = 0) -> dict:
    """
    Brief description of the function.

    Longer description if needed.

    Parameters
    ----------
    param1 : str
        Description of param1.
    param2 : int, default=0
        Description of param2.

    Returns
    -------
    dict
        Description of return value.

    Examples
    --------
    >>> result = example_function("test")
    >>> print(result)
    """
```

Supported sections: Parameters, Returns, Examples, Raises, Notes, See Also,
Attributes, Yields, Warnings.
