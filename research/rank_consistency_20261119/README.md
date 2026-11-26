# rank_consistency_20261119

Question: do the tasks of LID-Benchmarks rank the diffusion and flow-matching LID estimators in the same order?
The study recomputes per-task ranks from the numbers behind the cross-family results table of the paper and
measures agreement between tasks (Kendall's W with a permutation p-value, pairwise Spearman correlation).
No model is trained or evaluated.

## Layout

- `rank_consistency.py`: entry point. Loads the table numbers, computes relative MAE per (task, model), ranks
  within each task, Kendall's W, permutation p-value, pairwise Spearman; writes `rank_consistency.json`,
  `ranks_main6.csv`, `relative_mae_main6.csv`, `ranks_full_response.csv`, `relative_mae_full_response.csv`
  and two summary figures.
- `plot_task_by_model.py`: task x model rank heatmap (viridis, rank 1 lightest) from the CSVs above.
- `plot_task_by_model_variants.py`: the same heatmap in several colour schemes.
- `plot_task_by_readout.py`: task x readout heatmap, Full and Response readouts of each model (12 columns).

## How it was run

    cd paper/notes/rank_consistency_20261119
    /opt/conda/bin/python3 rank_consistency.py
    /opt/conda/bin/python3 plot_task_by_model.py
    /opt/conda/bin/python3 plot_task_by_model_variants.py
    /opt/conda/bin/python3 plot_task_by_readout.py

## Dependencies

numpy, pandas, scipy, matplotlib. `rank_consistency.py` adds `<lid-repo>/paper/paper` to `sys.path` and imports
`_benchmark_track`, `SUPERVISED`, `POINTWISE` from `check_cross_family_table.py`; it reads
`unified_results.csv` and `logistic_fm_results.csv` from the same folder. These belong to the local paper
stack and are not part of this release.

## Caveats

- Paths are resolved relative to the script location (`HERE.parents[1] / "paper"`); the scripts expect to sit
  at `paper/notes/rank_consistency_20261119` inside the local checkout.
- Output CSV/JSON/PNG files and the run log are not included.
