#!/usr/bin/env bash
# Compile the three figures to PDF (needs pdflatex with tikz, pgfplots, libertine and newtxmath).
# Usage: bash figures/build_figures.sh [coverage_coords.tex]
# With no argument it uses the coordinates shipped in this folder (from results/).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -ge 1 ]; then cp "$1" "$HERE/coverage_coords.tex"; fi
cd "$HERE"
for f in fig_chain fig_cost fig_cov; do
  pdflatex -interaction=nonstopmode "$f.tex" > /dev/null
done
rm -f ./*.aux ./*.log
echo "Wrote fig_chain.pdf, fig_cost.pdf and fig_cov.pdf in $HERE"
