#!/usr/bin/env bash
# Reproduce every number, table, and figure coordinate in the paper.
# Usage: bash run_all.sh <climate-fever.jsonl> <healthver_data_dir> [out_dir]
set -euo pipefail
if [ "$#" -lt 2 ]; then
  echo "Usage: bash run_all.sh <climate-fever.jsonl> <healthver_data_dir> [out_dir]" >&2
  exit 1
fi
CF="$1"; HV="$2"; OUT="${3:-out}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT/latex"; : > "$OUT/times.txt"
t() { local name="$1"; shift; local s; s=$(date +%s); "$@"; echo "$name $(( $(date +%s) - s )) s" >> "$OUT/times.txt"; }
echo "[1/5] Main study (all retrievers, cutoffs, intervals, oracle, learned quota)"
t study  python3 -I "$HERE/src/e2d_study.py"  "$CF" "$HV" "$OUT" > "$OUT/study.log"
echo "[2/5] Learned-role insertion variant"
t insert python3 -I "$HERE/src/e2d_insert.py" "$CF" "$HV" "$OUT" > "$OUT/insert.log"
echo "[3/5] Refuting-minus-supporting recall for every retriever"
t refsup python3 -I "$HERE/src/e2d_refsup.py" "$CF" "$HV" "$OUT" > "$OUT/refsup.log"
echo "cores $(getconf _NPROCESSORS_ONLN) cpu" >> "$OUT/times.txt"
echo "[4/5] The two examples quoted in finding F1"
python3 -I "$HERE/src/e2d_examples.py" "$CF" "$HV" | tee "$OUT/examples.txt"
echo "[5/5] LaTeX numbers, tables and figure coordinates"
python3 -I "$HERE/src/make_numbers.py" "$OUT" "$OUT/latex" > /dev/null
echo "Done. Results in $OUT/, LaTeX in $OUT/latex/. To redraw the figures: bash figures/build_figures.sh $OUT/latex/coverage_coords.tex"
