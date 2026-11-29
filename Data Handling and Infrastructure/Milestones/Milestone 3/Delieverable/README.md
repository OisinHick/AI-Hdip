# Milestone 3 deliverable

Module: Data Handling and Infrastructure for AI. Student: Oisin Hickey.

## Files

- `Milestone_3_Report.pdf` is the written report.
- `Milestone3_Colab.ipynb` contains the complete experiment code, including the Milestone 2 cleaning pipeline. No separate Python source files are required.
- `mlruns/` contains the submitted experiment-tracking store. `mlflow_runs_summary.csv` and `m3_results.json` are exported summaries of those recorded results.

## Reproduce the experiments

1. Open `Milestone3_Colab.ipynb` in Google Colab and run all cells from a fresh runtime.
2. The notebook installs its pinned dependencies and downloads the Kaggle dataset if `data/raw/Attack_Dataset.csv` is absent.
3. It verifies the dataset SHA-256, runs the embedded validation/cleaning pipeline, then performs the full model comparison, 29 linear-model search trials, 3 x 3 MLP grid, final evaluation, error analysis, and CPU/storage benchmarks.
4. The run writes `mlruns/`, `mlflow_runs_summary.csv`, and `m3_results.json` in the notebook runtime.

The dataset is `tannubarot/cybersecurity-attack-and-defence-dataset`; expected `Attack_Dataset.csv` SHA-256 is `130e90c57e33d1791a3f2aad07855dcc80e7d6b0727ecd421376abc2550283d4`. Seed 42 is used for the split and experiments. Runtime-dependent benchmarks may differ by machine.
