"""Tests for scripts/generate_docs.py (the Pages code-docs generator)."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "scripts" / "generate_docs.py"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _front_matter(page):
    lines = page.read_text().split("\n")
    assert lines[0] == "---"
    end = lines.index("---", 1)
    return dict(line.split(": ", 1) for line in lines[1:end])


def _run(src, out, *extra):
    return subprocess.run(
        [sys.executable, str(GENERATOR), str(src), "--output-dir", str(out),
         "--clean", *map(str, extra)],
        capture_output=True, text=True, check=True,
    )


def _tree(tmp_path):
    src = tmp_path / "src"
    _write(src / "pkg" / "__init__.py", "")
    _write(src / "pkg" / "top.py", '"""Top module under <root>/x and ``<kept>/y``."""\n\ndef f(x):\n    """Do f."""\n')
    _write(src / "pkg" / "sub" / "__init__.py", "")
    _write(src / "pkg" / "sub" / "inner.py", '"""Inner."""\n\ndef g():\n    """Do g."""\n')
    # a directory without __init__.py is not a package, nor anything below it
    _write(src / "pkg" / "data" / "deep" / "__init__.py", "")
    _write(src / "pkg" / "data" / "deep" / "hidden.py", "def h():\n    pass\n")
    tool = tmp_path / "scripts" / "tool.py"
    _write(tool, '"""\ntool.py — one line summary.\n\nWrites to <sub-##>/viz/ and `<kept>`.\n\n    tool PATH <arg>\n"""\n\ndef main():\n    pass\n')
    return src, tool


def _fails(src, out, *extra):
    proc = subprocess.run(
        [sys.executable, str(GENERATOR), str(src), "--output-dir", str(out),
         "--clean", *map(str, extra)],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    return proc.stderr


def test_only_listed_packages_get_pages(tmp_path):
    src, _ = _tree(tmp_path)
    out = tmp_path / "out"
    _run(src, out, "--packages", "pkg")
    # listing pkg does not bring in pkg.sub
    assert {p.name for p in out.iterdir()} == {"pkg.md", "pkg_top.md"}

    top = (out / "pkg_top.md").read_text()
    assert "under &lt;root>/x" in top          # module prose escaped too
    assert "``<kept>/y``" in top               # RST double-backtick span untouched


def test_subpackage_is_listed_by_dotted_name(tmp_path):
    src, _ = _tree(tmp_path)
    out = tmp_path / "out"
    _run(src, out, "--packages", "pkg.sub", "--parent", "Section")

    index = _front_matter(out / "pkg_sub.md")
    # the reference sits under the hand-written guide titled "pkg.sub"
    assert (index["title"], index["parent"], index["grand_parent"]) == (
        "pkg.sub reference", "pkg.sub", "Section")
    inner = out / "pkg_sub_inner.md"
    fm = _front_matter(inner)
    assert (fm["parent"], fm["grand_parent"]) == ("pkg.sub reference", "pkg.sub")
    assert "`src/python/pkg/sub/inner.py`" in inner.read_text()


def test_tool_page_renders_docstring(tmp_path):
    src, tool = _tree(tmp_path)
    out = tmp_path / "out"
    _run(src, out, "--tools", tool, "--parent", "Section")

    page = out / "tools_tool.md"
    assert [p.name for p in out.iterdir()] == [page.name]
    fm = _front_matter(page)
    assert (fm["title"], fm["parent"], fm["grand_parent"]) == (
        "tool reference", "tool", "Section")
    text = page.read_text()
    assert "&lt;sub-##>/viz/" in text          # prose escaped
    assert "`<kept>`" in text                  # code span untouched
    assert "    tool PATH <arg>" in text       # indented code block untouched
    assert "def main" not in text              # a tool's functions are not listed


def test_bad_list_is_a_loud_error_and_cleans_nothing(tmp_path):
    src, tool = _tree(tmp_path)
    out = tmp_path / "out"
    _write(out / "old.md", "kept")
    assert "nope" in _fails(src, out, "--packages", "pkg", "nope")
    # a directory without __init__.py is not a package, nor anything below it
    assert "pkg.data.deep" in _fails(src, out, "--packages", "pkg.data.deep")
    assert "nope.py" in _fails(src, out, "--tools", tool, tmp_path / "nope.py")
    assert "nothing listed" in _fails(src, out)
    assert [p.name for p in out.iterdir()] == ["old.md"]
