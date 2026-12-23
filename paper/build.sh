#!/bin/sh
# Rebuild figures, numbers.json and the PDF.   sh paper/build.sh     (PY=... to choose a Python)
# LaTeX runs on a copy in build/paper/ at the top of the repository, so nothing it writes lands in paper/
# and files that an editor leaves in paper/ (main.aux, main.bbl) do not leak into the build.
cd "$(dirname "$0")/.." || exit 1
"${PY:-python}" scripts/make_figures.py > /dev/null || exit 1
rm -rf build/paper && mkdir -p build/paper && cp -R paper/main.tex paper/refs.bib paper/figures build/paper/
cd build/paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 && echo "build/paper/main.pdf"
