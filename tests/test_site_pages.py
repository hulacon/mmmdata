"""The documentation site publishes only the pages listed here.

The site covers the dataset (the mmmdata-docs submodule) and the tools people
use on a copy of it. Everything else in this repo is documented in the repo.
Putting a page on the site means adding it to a list below, so it is a
decision and not a side effect of adding a module or a markdown file.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"

# Code with generated pages: PACKAGES and TOOLS in scripts/update_docs.sh.
SITE_CODE = {"mmmget", "mmmview"}

# Hand-written pages, relative to docs/.
SITE_PAGES = {"index.md", "doc/dataset-description.md", "doc/tools.md",
              "doc/mmmview-guide.md", "doc/mmmget-guide.md"}

# Not built: excluded in _config.yml.
EXCLUDED = ("repo/", "github/", "README.md", "vendor/", ".bundle/")
# Built from elsewhere: the submodule, and the generated pages checked below.
ELSEWHERE = ("doc/shared/", "doc/code/")


def _generate(tmp_path):
    out = tmp_path / "code"
    subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "update_docs.sh")], check=True,
        capture_output=True, text=True,
        env={**os.environ, "OUTPUT_DIR": str(out), "PYTHON": sys.executable},
    )
    return out


def test_only_listed_code_gets_pages(tmp_path):
    out = _generate(tmp_path)
    sources = {
        re.search(r"\*\*Source:\*\* `src/python/([^/`]+?)(?:\.py)?[/`]", text).group(1)
        for p in out.glob("*.md")
        if "**Source:**" in (text := p.read_text())
    }
    assert sources == SITE_CODE
    # every page belongs to a listed package or tool, the package indexes included
    owners = {re.sub(r"^tools_", "", p.stem).split("_")[0] for p in out.glob("*.md")}
    assert owners == SITE_CODE


def test_only_listed_handwritten_pages():
    found = {
        rel for p in DOCS.rglob("*")
        if p.suffix in {".md", ".markdown", ".html"}
        and not (rel := p.relative_to(DOCS).as_posix()).startswith(
            (*EXCLUDED, *ELSEWHERE, "_"))
    }
    assert found == SITE_PAGES


def test_exclusions_match_the_site_config():
    config = (DOCS / "_config.yml").read_text()
    block = config.split("\nexclude:\n", 1)[1].split("\n\n", 1)[0]
    listed = {line.split("#")[0].strip(" -") for line in block.splitlines()}
    assert set(EXCLUDED) <= listed


def _front_matter(page):
    return dict(line.split(": ", 1) for line in page.read_text().split("---\n")[1].splitlines())


def test_each_tool_has_one_entry_under_tools(tmp_path):
    """Its guide, titled with its name; the generated reference is under the guide."""
    generated = list(_generate(tmp_path).glob("*.md"))
    pages = [_front_matter(p) for p in [*(DOCS / "doc").glob("*.md"), *generated]]
    assert sorted(p["title"] for p in pages if p.get("parent") == "Tools") == sorted(SITE_CODE)
    titles = {p["title"] for p in pages}
    assert all(p["parent"] in titles for p in pages if "parent" in p)


def test_tools_page_links_each_guide_and_guides_their_reference(tmp_path):
    out = _generate(tmp_path)
    links = re.findall(r"\]\(([\w/-]+)\)", (DOCS / "doc" / "tools.md").read_text())
    assert sorted(links) == sorted(f"{name}-guide" for name in SITE_CODE)
    for name, ref in {"mmmget": "mmmget", "mmmview": "tools_mmmview"}.items():
        assert f"](code/{ref})" in (DOCS / "doc" / f"{name}-guide.md").read_text()
        assert (out / f"{ref}.md").is_file()


def test_repo_guides_have_no_dead_links():
    guides = DOCS / "repo"
    for page in guides.glob("*.md"):
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", page.read_text()):
            if not target.startswith(("http://", "https://", "mailto:")):
                assert (guides / target).exists(), f"{page.name} -> {target}"
