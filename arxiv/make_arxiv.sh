#!/bin/sh
# Assemble the arXiv source package from paper/.  Run paper/build.sh first (it writes build/paper/).  Nothing is uploaded.
set -e
cd "$(dirname "$0")"
rm -rf source && mkdir -p source/figures
grep -q '\\todo{' ../paper/main.tex && { echo "red \\todo items left in main.tex"; exit 1; }
grep -v '^[[:space:]]*%' ../paper/main.tex | grep -q '\\NEW{' && { echo "red \\NEW placeholders left in main.tex (numbers still from the earlier cells)"; exit 1; }
# drop full-line comments: arXiv publishes the .tex, and these name internal files
sed -e '/^[[:space:]]*%/d' ../paper/main.tex > source/main.tex
cp ../build/paper/main.bbl source/main.bbl          # arXiv does not run BibTeX for you reliably; ship the .bbl
for f in $(grep -oE 'figures/[A-Za-z0-9_]+\.(pdf|tex)' source/main.tex | sort -u); do cp "../paper/$f" "source/$f"; done   # only the figures the paper uses
grep -n '%' source/main.tex | grep -v '\\%' || true   # inline comments left to read by hand
(cd source && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && rm -f main.aux main.log main.out main.pdf mainNotes.bib)   # REVTeX writes mainNotes.bib; it does not belong in the upload
tar -czf capsurf-arxiv.tar.gz -C source .
echo "arxiv/capsurf-arxiv.tar.gz"
