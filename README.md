# Neuro-Genetic Software Maintainability: final code and results

This branch contains only what the final experiments used: the pipeline code, the mined datasets, the Kaggle
notebooks that ran the experiments, their raw outputs, and the scripts that turn those outputs into tables and
figures. Older experiment rounds and earlier versions of the code are on the other branches.

The pipeline mines file-level metrics from a repository snapshot, selects a subset of them with a genetic
algorithm (GA) and predicts each file's number of commits in the following 12 months with an ensemble of neural
networks (ANN). It is compared with an ANN on all features, an ANN on a random subset of the same size, XGBoost on
the GA's features, and an NNCP-style baseline.

## Layout

| Path | Contents |
|---|---|
| `src/` | Pipeline code: mining, preprocessing, screening, GA, ANN, baselines, statistics. Entry point for the experiments: `src/lab.py`. |
| `tests/` | Unit tests (`pytest tests/`). |
| `data/r6/` | Mined datasets, one CSV per repository (features at the snapshot, label = commits in the next 12 months). |
| `kaggle/` | Kaggle notebooks for each run (`nb23_v20-*` round 10, `nb24_v21-*` round 11, `nb25_v22-*` round 12, `nb26_v23-*` round 13) and `gen_nb17.py` with the repository URLs and pinned commits. |
| `results/lab_v21/` | Round 11, main comparison of the five models (one JSON per repository, per-fold scores and selected features). |
| `results/lab_v22/` | Round 12, feature-category ablation and GA sensitivity (parsimony weight, population size). |
| `results/lab_v23/` | Round 13, GA convergence history (also a reproducibility check of round 11). |
| `results/lab_v20/` | Round 10, the same comparison with feature selection nested inside each training fold. |
| `results/lab_v9/`, `results/lab_v18/` | Earlier outputs still read by the summary script (early-stopping check, pinned commits). |
| `results/paper18/` | `build_paper18.py` and `make_figures.py`, and the tables they produce (`summary.md`, CSVs). |
| `results/LABEL_VALIDATION.md` | Check of keyword-based bug-fix labels against pull-request labels. |
| `figures/paper18/` | Figures produced by `make_figures.py` (PDF and PNG). |
| `webapp/` | ChangeRadar, a prototype web app that runs the pipeline on a public GitHub repository (see `webapp/README.md`). |

## Reproducing

1. Install the dependencies: `pip install -r requirements.txt`.
2. The experiments ran on Kaggle CPU sessions. Upload `src/` and `data/` as a Kaggle dataset and attach it to the
   notebooks in `kaggle/`; each notebook copies them from `/kaggle/input`, runs `src/lab.py` on its share of the
   repositories and zips the result JSON files.
3. Tables and figures are built from the stored outputs only (no training; runs in seconds). From the repository
   root:

   ```
   python results/paper18/build_paper18.py
   python results/paper18/make_figures.py
   ```

   `build_paper18.py` reads the pinned commits from `C:/Users/Dell/kgl/gen_nb17.py`; change that path to
   `kaggle/gen_nb17.py`.

Each of `results/lab_v20` to `results/lab_v23` also contains the generator of its notebooks (`gen_nb*.py`) and its
analysis script (`analyze_v*.py`).
