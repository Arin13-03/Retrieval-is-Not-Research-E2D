# Retrieval Is Not Research: code

Code for the paper **"Retrieval Is Not Research: AI Discovery Assistants Must Be Evaluated from
Evidence to Decision"**, accepted at the WSDM 2027 Workshop on Scientific Agents in the Digital World.

It reproduces every number, table, and figure in the paper from two public datasets.
It runs on a CPU, needs no GPU or network access while running, and is deterministic (seed 0):
a rerun gives the same numbers. The full run takes about 5 to 7 minutes on two CPU cores. Only the
run-time figures quoted in the paper change from machine to machine.

## What the code does

For disputed claims (claims with both supporting and refuting evidence), it measures how often a
retriever's top-K list shows **both sides** of the evidence, next to standard nDCG. It covers:

- eight retrievers: BM25, BM25 with titles, TF-IDF, LSA, spaCy word vectors, WordLlama,
  reciprocal rank fusion (BM25 + WordLlama), and MMR diversification;
- cutoffs K = 5, 10, 20, 50 and 100, with 95% bootstrap confidence intervals;
- the role-quota re-ranker, with gold stance labels (oracle) and with a learned stance classifier;
- the refuting-versus-supporting recall comparison and the two examples quoted in the paper.

## Setup

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m spacy download en_core_web_md

    git clone https://github.com/tdiggelm/climate-fever-dataset
    git clone https://github.com/sarrouti/HealthVer

Tested with Python 3.13 and the versions pinned in `requirements.txt` (spaCy model
`en_core_web_md` 3.8.0). The WordLlama weights ship inside its pip package; the code copies them
into `src/wl_cache/` so that loading never downloads anything.

## Run everything

    bash run_all.sh climate-fever-dataset/dataset/climate-fever.jsonl HealthVer/data out

This writes the results to `out/` and the LaTeX numbers and tables used by the paper to
`out/latex/`. To redraw the figures from the new coordinates (needs `pdflatex`):

    bash figures/build_figures.sh out/latex/coverage_coords.tex

## Files

| File | What it does |
|---|---|
| `run_all.sh` | Runs the five steps below in order and records their run times. |
| `src/e2d_study.py` | Main study: all retrievers and cutoffs, nDCG, two-sided coverage, omission rate, bootstrap intervals, MMR settings, depth to both sides, gold-role quota, and learned-role quota with its diagnostics. Writes `study.json`. |
| `src/e2d_insert.py` | Learned-role insertion variant and how often its picks are correct. Writes `insert.json`. |
| `src/e2d_refsup.py` | Refuting-minus-supporting recall at 10 for every retriever. Writes `refsup.json`. |
| `src/e2d_examples.py` | Prints the climate and health examples quoted in finding F1. |
| `src/make_numbers.py` | Turns the JSON results into `numbers.tex`, `table_main.tex`, `table_eng.tex`, `table_app.tex` and `coverage_coords.tex`. No number in the paper is typed by hand. |
| `figures/` | LaTeX sources of the three figures and a script that compiles them. |
| `results/` | The exact outputs behind the published paper (`study.json`, `insert.json`, `refsup.json`, run times). |

Each script can also be run on its own; its first lines give its usage.

## Where each result appears in the paper

| Paper | Source |
|---|---|
| Table 1 (datasets) | `numbers.tex` |
| Table 2 (retrieval quality vs. two-sided evidence) | `table_main.tex` |
| Table 3 (coverage at every cutoff) and Figure 3 | `table_app.tex`, `coverage_coords.tex` |
| Table 4 (re-ranking results) | `table_eng.tex` |
| Findings F1 to F4 and the engineering section | `numbers.tex` |
| Figure 2 (break-even error rate) | `figures/fig_cost.tex` (closed form, no data needed) |

## Data

- CLIMATE-FEVER (Diggelmann et al., 2020): climate claims with Wikipedia evidence sentences.
- HealthVer (Sarrouti et al., Findings of EMNLP 2021): COVID-19 health claims with evidence from
  scientific articles.

Both are used as released by their authors; please cite them if you use this code.
