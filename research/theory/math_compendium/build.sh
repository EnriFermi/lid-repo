#!/usr/bin/env bash
# Builds the English compendium. Only the self-contained steps are kept here:
# the analytic checks (which also regenerate the two figures) and three
# pdflatex passes. Needs python with the packages in requirements.txt.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p build verification figures
python verify_math.py
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
    -output-directory=build main.tex > "build/pass-$pass.stdout"
done
cp build/main.pdf lid_math_complete_en.pdf
echo "Built lid_math_complete_en.pdf"
