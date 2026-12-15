#!/bin/bash
set -euo pipefail

# Run from anywhere; builds a .tex from docs/tex and puts the PDF in docs/.
#   scripts/create_latex.sh                                           the final report
#   scripts/create_latex.sh 2026-ljg-project-milestone-report.tex     another .tex in docs/tex/
cd "$(dirname "$0")/../docs"

TEX="${1:-2026-ljg-final-report.tex}"
PDF="${TEX%.tex}.pdf"
echo "Step 1: build docs/tex/$TEX"

if [ ! -f "tex/$TEX" ]; then
    echo "  docs/tex/$TEX not found" >&2
    exit 1
fi

# pdflatex, not lualatex: IEEEtran asks for Times (ptm), which lualatex silently swaps for Latin Modern
ENGINE=pdflatex

# Run containers as me (not root) so generated files stay mine; HOME=/tmp gives TeX a writable cache.
# Mount docs/ and work in tex/, so ../media resolves inside the container.
DOCKER=(docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$(pwd)":/workdir -w /workdir/tex)

# build IMAGE: run the engine twice so \ref, \cite and table numbers resolve.
# -halt-on-error makes a LaTeX error a non-zero exit instead of an interactive prompt.
build() {
    echo "  pass 1 of 2 with $1"
    "${DOCKER[@]}" "$1" "$ENGINE" -interaction=nonstopmode -halt-on-error "$TEX" &&
    echo "  pass 2 of 2 with $1" &&
    "${DOCKER[@]}" "$1" "$ENGINE" -interaction=nonstopmode -halt-on-error "$TEX"
}

# Lightweight image first, full TeX Live as the fallback.
if build blang/latex; then
    IMAGE=blang/latex
else
    echo "  blang/latex build failed, retrying with texlive/texlive" >&2
    build texlive/texlive
    IMAGE=texlive/texlive
fi

# The PDF goes up to docs/ with the other project files; .aux and .log stay in tex/.
echo "Step 2: move the PDF to docs/"
mv -v "tex/$PDF" "$PDF"

echo "Summary: built docs/tex/$TEX with $IMAGE -> docs/$PDF ($(du -h "$PDF" | cut -f1))"
