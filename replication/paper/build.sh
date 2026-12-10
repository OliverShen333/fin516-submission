#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build main.tex > build/compile-pass1.log
(cd build && BIBINPUTS=..: bibtex main > bibtex.log)
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build main.tex > build/compile-pass2.log
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build main.tex > build/compile-pass3.log
printf 'PDF: %s/build/main.pdf\n' "$PWD"
