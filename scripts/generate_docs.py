#!/usr/bin/env python3
"""Generate Jekyll-compatible markdown documentation from listed Python code.

Only what is named on the command line gets pages: ``--packages`` for Python
packages (one page per module, from its docstrings) and ``--tools`` for
command-line scripts (one page each, from the module docstring). The site's
list is in ``scripts/update_docs.sh``.

With ``--parent`` naming a hand-written page, each package and tool has one
entry under it: a hand-written guide titled with its name. The generated
reference goes under the guide:

    <parent>                     (hand-written)
    |-- <package>                (hand-written guide, titled <package>)
    |   `-- <package> reference  (<package>.md)
    |       `-- <module>         (<package>_<module>.md, items inline)
    `-- <tool>                   (hand-written guide, titled <tool>)
        `-- <tool> reference     (tools_<tool>.md)

A subpackage is listed by its dotted name (``pkg.sub``) and has a guide of
its own; listing ``pkg`` does not include it.

A tool's docstring is its user guide; its internal functions are not an API
anyone calls, so they are not listed.
"""

import ast
import re
from pathlib import Path
from typing import Any, List, Dict, Optional
import argparse


# ---------------------------------------------------------------------------
# AST extraction
# ---------------------------------------------------------------------------

class DocExtractor:
    """Extract documentation from a Python module."""

    def __init__(self, source_file: Path):
        self.source_file = source_file
        self.module_name = source_file.stem
        with open(source_file) as f:
            self.source = f.read()
        self.tree = ast.parse(self.source)

    def module_docstring(self) -> str:
        """Return the module-level docstring."""
        return ast.get_docstring(self.tree) or ""

    def functions(self) -> List[Dict[str, Any]]:
        """Top-level public functions (excludes private and ``main``)."""
        return [
            self._func_info(node)
            for node in ast.iter_child_nodes(self.tree)
            if isinstance(node, ast.FunctionDef)
            and not node.name.startswith("_")
            and node.name != "main"
        ]

    def classes(self) -> List[Dict[str, Any]]:
        """Top-level public classes."""
        results = []
        for node in ast.iter_child_nodes(self.tree):
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                results.append(self._class_info(node))
        return results

    # -- internal helpers --------------------------------------------------

    def _func_info(self, node: ast.FunctionDef) -> Dict[str, Any]:
        raw = ast.get_docstring(node) or ""
        parsed = _parse_docstring(raw)
        return {
            "name": node.name,
            "signature": self._signature(node),
            "docstring_raw": raw,
            "line": node.lineno,
            **parsed,
        }

    def _class_info(self, node: ast.ClassDef) -> Dict[str, Any]:
        raw = ast.get_docstring(node) or ""
        parsed = _parse_docstring(raw)

        # Detect @dataclass decorator
        is_dataclass = any(
            (isinstance(d, ast.Name) and d.id == "dataclass")
            or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
            or (
                isinstance(d, ast.Call)
                and (
                    (isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                    or (
                        isinstance(d.func, ast.Attribute)
                        and d.func.attr == "dataclass"
                    )
                )
            )
            for d in node.decorator_list
        )

        # Class-level annotated fields (dataclass fields or typed attrs)
        fields: List[Dict[str, str]] = []
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(
                item.target, ast.Name
            ):
                field: Dict[str, str] = {
                    "name": item.target.id,
                    "type": ast.unparse(item.annotation),
                }
                if item.value is not None:
                    field["default"] = ast.unparse(item.value)
                fields.append(field)

        # Public methods (skip dunder and private)
        methods = [
            self._func_info(m)
            for m in node.body
            if isinstance(m, ast.FunctionDef) and not m.name.startswith("_")
        ]

        return {
            "name": node.name,
            "is_dataclass": is_dataclass,
            "fields": fields,
            "methods": methods,
            "line": node.lineno,
            "docstring_raw": raw,
            **parsed,
        }

    def _signature(self, node: ast.FunctionDef) -> str:
        """Build a human-readable signature string.

        Handles positional, keyword-only, *args, **kwargs, and skips
        ``self``/``cls`` for methods.
        """
        parts: List[str] = []
        all_args = node.args.args
        defaults = node.args.defaults
        n_defaults = len(defaults)

        # Skip self/cls
        start = 0
        if all_args and all_args[0].arg in ("self", "cls"):
            start = 1

        for i in range(start, len(all_args)):
            arg = all_args[i]
            s = arg.arg
            if arg.annotation:
                s += f": {ast.unparse(arg.annotation)}"
            default_idx = i - (len(all_args) - n_defaults)
            if default_idx >= 0:
                s += f" = {ast.unparse(defaults[default_idx])}"
            parts.append(s)

        # *args
        if node.args.vararg:
            v = f"*{node.args.vararg.arg}"
            if node.args.vararg.annotation:
                v += f": {ast.unparse(node.args.vararg.annotation)}"
            parts.append(v)
        elif node.args.kwonlyargs:
            parts.append("*")

        # keyword-only args
        kw_defaults = node.args.kw_defaults
        for i, arg in enumerate(node.args.kwonlyargs):
            s = arg.arg
            if arg.annotation:
                s += f": {ast.unparse(arg.annotation)}"
            if kw_defaults[i] is not None:
                s += f" = {ast.unparse(kw_defaults[i])}"
            parts.append(s)

        # **kwargs
        if node.args.kwarg:
            k = f"**{node.args.kwarg.arg}"
            if node.args.kwarg.annotation:
                k += f": {ast.unparse(node.args.kwarg.annotation)}"
            parts.append(k)

        ret = ""
        if node.returns:
            ret = f" -> {ast.unparse(node.returns)}"

        return f"{node.name}({', '.join(parts)}){ret}"


# ---------------------------------------------------------------------------
# Docstring parsing (NumPy style)
# ---------------------------------------------------------------------------

_SECTION_HEADERS = frozenset(
    {
        "Parameters",
        "Returns",
        "Examples",
        "Raises",
        "Notes",
        "See Also",
        "Attributes",
        "Yields",
        "Warnings",
    }
)


def _parse_docstring(docstring: str) -> Dict[str, Any]:
    """Parse a NumPy-style docstring into structured fields."""
    if not docstring:
        return {
            "description": "",
            "parameters": [],
            "returns": "",
            "examples": "",
            "raises": "",
            "notes": "",
        }

    lines = docstring.split("\n")
    desc_lines: List[str] = []
    for line in lines:
        if line.strip() in _SECTION_HEADERS:
            break
        desc_lines.append(line)

    sections = _extract_sections(docstring)
    return {
        "description": "\n".join(desc_lines).strip(),
        "parameters": sections.get("Parameters", []),
        "returns": sections.get("Returns", ""),
        "examples": sections.get("Examples", ""),
        "raises": sections.get("Raises", ""),
        "notes": sections.get("Notes", ""),
    }


def _extract_sections(docstring: str) -> Dict[str, Any]:
    sections: Dict[str, Any] = {}
    lines = docstring.split("\n")
    current: Optional[str] = None
    content: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped in _SECTION_HEADERS:
            if current:
                sections[current] = _process_section(current, content)
            current = stripped
            content = []
        elif current is not None:
            content.append(line)

    if current:
        sections[current] = _process_section(current, content)
    return sections


def _process_section(name: str, content: List[str]) -> Any:
    if name == "Parameters":
        return _parse_parameters(content)
    # Strip separator lines (------) that follow the section header
    filtered = [l for l in content if not re.match(r"^\s*-+\s*$", l)]
    return "\n".join(filtered).strip()


def _parse_parameters(lines: List[str]) -> List[Dict[str, str]]:
    params: List[Dict[str, str]] = []
    current: Optional[Dict[str, str]] = None

    for line in lines:
        # Skip separator lines (-------)
        if re.match(r"^-+$", line.strip()):
            continue

        # Parameter definition: "name : type"
        m = re.match(r"^\s{0,4}(\w+)\s*:\s*(.+)$", line)
        if m:
            if current:
                params.append(current)
            current = {
                "name": m.group(1),
                "type": m.group(2).strip(),
                "description": "",
            }
        elif current and line.strip():
            if current["description"]:
                current["description"] += " "
            current["description"] += line.strip()

    if current:
        params.append(current)
    return params


# ---------------------------------------------------------------------------
# Jekyll markdown generation
# ---------------------------------------------------------------------------

# Human-friendly display names for known packages


class JekyllGenerator:
    """Produce Jekyll-compatible markdown files."""

    def __init__(self, output_dir: Path, base_nav_order: int = 50,
                 parent: str = ""):
        self.output_dir = output_dir
        self.base_nav = base_nav_order
        self.parent = parent
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _reference_header(self, name: str, nav_order: int,
                          has_children: bool = False) -> str:
        """Front matter and heading of the reference page under *name*'s guide."""
        lines = ["---", f"title: {name} reference"]
        if self.parent:
            lines += [f"parent: {name}", f"grand_parent: {self.parent}"]
        lines.append(f"nav_order: {nav_order}")
        if has_children:
            lines.append("has_children: true")
            lines.append("has_toc: false")  # the page lists its modules itself
        return "\n".join([*lines, "---", "", f"# {name} reference", "", ""])

    # -- package index -----------------------------------------------------

    def write_package_index(
        self,
        pkg: Dict[str, Any],
        modules: List[Dict[str, Any]],
        nav_order: int,
    ) -> Path:
        pkg_name, slug = pkg["name"], pkg["slug"]
        p = self.output_dir / f"{slug}.md"
        with open(p, "w") as f:
            f.write(self._reference_header(pkg_name, nav_order, has_children=True))
            f.write(f"Modules in the `{pkg_name}` package.\n\n")
            f.write("| Module | Description |\n")
            f.write("|--------|-------------|\n")
            for mod in modules:
                short = mod.get("module_docstring", "").split("\n")[0][:80]
                f.write(
                    f"| [{mod['name']}]({slug}_{mod['name']}) "
                    f"| {short} |\n"
                )
        return p

    # -- module page (functions + classes inline) --------------------------

    def write_module_page(
        self,
        pkg: Dict[str, Any],
        mod: Dict[str, Any],
        nav_order: float,
    ) -> Path:
        display = pkg["name"]
        fname = f"{pkg['slug']}_{mod['name']}.md"
        p = self.output_dir / fname
        with open(p, "w") as f:
            f.write("---\n")
            f.write(f"title: {mod['name']}\n")
            f.write(f"parent: {display} reference\n")
            if self.parent:
                f.write(f"grand_parent: {display}\n")
            f.write(f"nav_order: {nav_order}\n")
            f.write("---\n\n")
            f.write(f"# {mod['name']}\n\n")

            if mod.get("module_docstring"):
                f.write(f"{_escape_prose(mod['module_docstring'])}\n\n")

            f.write(
                f"**Source:** `src/python/{pkg['relpath']}/{mod['name']}.py`\n"
            )
            f.write("{: .fs-3 .text-grey-dk-000 }\n\n")

            has_classes = bool(mod.get("classes"))
            has_functions = bool(mod.get("functions"))

            if has_classes or has_functions:
                f.write("---\n\n")

            if has_classes:
                f.write("## Classes\n\n")
                for cls in mod["classes"]:
                    self._write_class(f, cls)

            if has_functions:
                f.write("## Functions\n\n")
                for func in mod["functions"]:
                    self._write_function(f, func)

        return p

    # -- tools (command-line scripts) --------------------------------------

    def write_tools(self, tools: List[Path], nav_order: int) -> List[Path]:
        """Write one page per script, from *nav_order* on."""
        written = []
        for idx, tool in enumerate(tools):
            doc = DocExtractor(tool).module_docstring()
            # A tool that is a package is documented from its __init__.py.
            name = tool.parent.name if tool.stem == "__init__" else tool.stem
            p = self.output_dir / f"tools_{name}.md"
            with open(p, "w") as f:
                f.write(self._reference_header(name, nav_order + idx))
                f.write(f"**Source:** `{_repo_relative(tool)}` · every flag: "
                        f"`{name} --help`\n")
                f.write("{: .fs-3 .text-grey-dk-000 }\n\n")
                f.write(_escape_prose(doc) + "\n")
            written.append(p)
        return written

    # -- renderers ---------------------------------------------------------

    def _write_function(self, f, func: Dict[str, Any]):
        f.write(f"### `{func['name']}`\n\n")
        if func["description"]:
            f.write(f"{_escape_prose(func['description'])}\n\n")
        f.write("```python\n")
        f.write(func["signature"])
        f.write("\n```\n\n")
        self._write_params_returns_examples(f, func)
        f.write("---\n\n")

    def _write_class(self, f, cls: Dict[str, Any]):
        label = "dataclass" if cls.get("is_dataclass") else "class"
        f.write(f"### `{cls['name']}` ({label})\n\n")
        if cls["description"]:
            f.write(f"{_escape_prose(cls['description'])}\n\n")

        if cls.get("fields"):
            f.write("**Fields**\n\n")
            for fld in cls["fields"]:
                default = (
                    f" = `{fld['default']}`" if "default" in fld else ""
                )
                f.write(
                    f"- **`{fld['name']}`** (`{fld['type']}`){default}\n"
                )
            f.write("\n")

        if cls.get("methods"):
            f.write("**Methods**\n\n")
            for m in cls["methods"]:
                f.write(f"#### `{m['name']}`\n\n")
                if m["description"]:
                    f.write(f"{_escape_prose(m['description'])}\n\n")
                f.write("```python\n")
                f.write(m["signature"])
                f.write("\n```\n\n")
                self._write_params_returns_examples(f, m)
        f.write("---\n\n")

    @staticmethod
    def _write_params_returns_examples(f, item: Dict[str, Any]):
        if item.get("parameters"):
            f.write("**Parameters**\n\n")
            for p in item["parameters"]:
                desc = _escape_prose(p["description"] or "")
                f.write(f"- **`{p['name']}`** (`{p['type']}`) — {desc}\n")
            f.write("\n")

        if item.get("returns"):
            f.write(f"**Returns**\n\n{_escape_prose(item['returns'])}\n\n")

        if item.get("examples"):
            f.write("**Examples**\n\n```python\n")
            f.write(item["examples"])
            f.write("\n```\n\n")

        if item.get("notes"):
            f.write(f"**Notes**\n\n{_escape_prose(item['notes'])}\n\n")


def _repo_relative(path: Path) -> str:
    """A tool's path from the repo root, for its page's Source line."""
    repo = Path(__file__).resolve().parent.parent
    try:
        return Path(path).resolve().relative_to(repo).as_posix()
    except ValueError:
        return Path(path).name


# A code span: a backtick run, then anything, then a run of the same length
# (so RST-style ``double`` spans are matched whole).
_CODE_SPAN = re.compile(r"(`+).*?(?<!`)\1(?!`)")


def _escape_prose(text: str) -> str:
    """Escape ``<`` in prose so kramdown does not read ``<sub-##>`` as HTML.

    A raw ``<name>`` is emitted as a tag and the browser hides it. Indented
    lines (markdown code blocks) and code spans are left alone: they render
    literally already, and escaping inside them would show ``&lt;``.
    """
    out = []
    for line in text.split("\n"):
        if line.startswith(("    ", "\t")):
            out.append(line)
            continue
        pieces, pos = [], 0
        for m in _CODE_SPAN.finditer(line):
            pieces.append(line[pos:m.start()].replace("<", "&lt;"))
            pieces.append(m.group(0))
            pos = m.end()
        pieces.append(line[pos:].replace("<", "&lt;"))
        out.append("".join(pieces))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_packages(src_root: Path) -> List[Dict[str, Any]]:
    """Find packages (directories with ``__init__.py``) under *src_root*.

    Subpackages are entries of their own, with a dotted name: ``pkg/sub``
    is package ``pkg.sub`` with page slug ``pkg_sub``.
    """
    packages = []
    for init in sorted(src_root.rglob("__init__.py")):
        pkg_dir = init.parent
        rel = pkg_dir.relative_to(src_root)
        # every ancestor must be a package too, or it is not importable
        if not all(
            (src_root / Path(*rel.parts[:i]) / "__init__.py").exists()
            for i in range(1, len(rel.parts))
        ):
            continue
        modules = sorted(
            p
            for p in pkg_dir.glob("*.py")
            if p.name != "__init__.py" and not p.name.startswith("_")
        )
        if modules:
            packages.append(
                {
                    "name": ".".join(rel.parts),
                    "slug": "_".join(rel.parts),
                    "relpath": rel.as_posix(),
                    "dir": pkg_dir,
                    "files": modules,
                }
            )
    return packages


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate Jekyll documentation from Python packages",
    )
    parser.add_argument(
        "source_root",
        type=Path,
        help="Root directory containing Python packages (e.g. src/python)",
    )
    parser.add_argument(
        "--packages",
        nargs="+",
        default=[],
        help="Packages to document, by dotted name (default: none)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/doc/code"),
        help="Output directory (default: docs/doc/code)",
    )
    parser.add_argument(
        "--nav-order",
        type=int,
        default=50,
        help="Base navigation order (default: 50)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing .md files from output dir before generating",
    )
    parser.add_argument(
        "--tools",
        type=Path,
        nargs="+",
        default=[],
        help="Command-line scripts to document, one page each (default: none)",
    )
    parser.add_argument(
        "--parent",
        default="",
        help="Title of the page the guides are under; see Hierarchy above "
             "(default: top level)",
    )

    args = parser.parse_args()

    # Check the whole list before writing or cleaning anything.
    if not args.packages and not args.tools:
        parser.error("nothing listed: pass --packages and/or --tools")
    found = {p["name"]: p for p in discover_packages(args.source_root)}
    unknown = [n for n in args.packages if n not in found]
    if unknown:
        parser.error(f"--packages: not a package under {args.source_root}: "
                     f"{', '.join(unknown)}")
    missing = [str(t) for t in args.tools if not t.is_file()]
    if missing:
        parser.error(f"--tools: no such file: {', '.join(missing)}")
    packages = [found[n] for n in args.packages]

    gen = JekyllGenerator(args.output_dir, args.nav_order, args.parent)

    # Optionally clean stale output
    if args.clean:
        for old in args.output_dir.glob("*.md"):
            old.unlink()
            print(f"  removed {old.name}")

    written: set = set()

    for pkg_idx, pkg in enumerate(packages):
        pkg_nav = args.nav_order + pkg_idx + 1
        print(f"\nPackage: {pkg['name']}")

        mod_infos: List[Dict[str, Any]] = []

        for mod_idx, mod_file in enumerate(pkg["files"]):
            ext = DocExtractor(mod_file)
            funcs = ext.functions()
            classes = ext.classes()

            if not funcs and not classes:
                continue

            mod_info = {
                "name": mod_file.stem,
                "module_docstring": ext.module_docstring(),
                "functions": funcs,
                "classes": classes,
            }
            mod_nav = pkg_nav + (mod_idx + 1) * 0.01
            page = gen.write_module_page(pkg, mod_info, mod_nav)
            if page.name in written:
                raise SystemExit(f"page name collision: {page.name}")
            written.add(page.name)
            mod_infos.append(mod_info)

            n_items = len(funcs) + len(classes)
            print(f"  {mod_file.stem}: {n_items} items")

        if mod_infos:
            page = gen.write_package_index(pkg, mod_infos, pkg_nav)
            if page.name in written:
                raise SystemExit(f"page name collision: {page.name}")
            written.add(page.name)
        else:
            raise SystemExit(f"--packages: nothing to document in {pkg['name']}")

    gen.write_tools(args.tools, args.nav_order + len(packages) + 1)
    print(f"\nDone: {len(packages)} package(s), {len(args.tools)} tool(s)")


if __name__ == "__main__":
    main()
