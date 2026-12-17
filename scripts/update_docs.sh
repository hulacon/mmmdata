#!/bin/bash
# Generate the site's pages for the code it documents: the PACKAGES and
# TOOLS listed below, and nothing else. Everything else in this repo is
# documented in the repo (docstrings, scripts/*README*.md, docs/repo/).
#
# To put something on the site, add it here and to SITE_CODE in
# tests/test_site_pages.py, which fails if the two differ.
#
# Pages go to docs/doc/code/ (or $OUTPUT_DIR). Old generated files are
# removed first so stale pages don't linger.
#
# The Pages workflow runs this on every deploy, so docs/doc/code/ is
# gitignored: run it locally only to preview the site.
#
# The shared dataset documentation in docs/doc/shared/ (submodule from
# mmmdata-docs) is NOT touched — these two documentation streams are
# strictly isolated.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SRC_ROOT="$PROJECT_ROOT/src/python"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/docs/doc/code}"

# Python packages, by dotted name: one page per module, from its docstrings.
PACKAGES=(
    mmmget
)

# Command-line tools: one page each, from the module docstring. List a script
# only when its docstring is a user guide.
TOOLS=(
    "$PROJECT_ROOT/src/python/mmmview/__init__.py"
)

echo "Generating code documentation..."
echo "Source root: $SRC_ROOT"
echo "Output:      $OUTPUT_DIR"
echo ""

"${PYTHON:-python3}" "$SCRIPT_DIR/generate_docs.py" "$SRC_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --nav-order 50 \
    --parent "Tools" \
    --clean \
    --packages "${PACKAGES[@]}" \
    --tools "${TOOLS[@]}"

echo ""
echo "Documentation generation complete!"
echo "Generated files: $OUTPUT_DIR"
