# Arrows: rectified-flow recipe and beta x nu noise grid (2026-11-22)

Question: which two-head rectified-flow recipe (velocity head + kernel-score head, fixed loss and readout of the
protocol) trains best on Arrows (32x32 RGB, D = 3072, nominal LID 6k) within a fixed per-model GPU budget, so that
the 75-model generalized-t grid (beta in {2,3,4,8} x nu in {2.5,3,5,10,30,inf} + ball, 3 seeds) fits on one H100.
Second part: replace the fixed Gaussian analytic part of the network by the posterior under the per-pixel prior for
each cell's own noise law, and check it with gates G0-G5.

Layout
- `common.py`: data, split, normalisation, two-head model, analytic Gaussian part, held-out loss, protocol scales.
- `train.py`: train one model (CUDA-graph step, bf16, compile); `evaluate.py`: selection-image readout and losses.
- `bench.py`, `bench_*.sh`, `budget.py`: throughput measurements and the per-model step budget.
- `queue1-4.sh`: recipe search runs; `test_eval.py`, `test_queue.sh`: one-time test evaluation of base and winner.
- `grid.py` + `launch_grid.sh` + `recipe_winner.json`: grid with the Gaussian analytic part (stopped).
- `gent_posterior.py`, `model_gp.py`: per-noise-law posterior and the two-head model using it (`precond pixel_gent`).
- `test_posterior.py`, `g1_losses.py`, `g4_check.py`, `g5_*`, `rerun_gates.sh`, `diag_*.py`, `smoke_*.py`: gates G0-G5, diagnostics.
- `grid_v2.py` + `launch_grid_v2.sh` + `recipe_grid_v2.json`: grid v2 with the corrected analytic part.
- `grid_v2_summary/`, `grid_v2_extra_nu/`, `no_analytic/`, `sigma_cond/`: summaries and follow-up runs (extra nu,
  no analytic part, latent-scale conditioning); `sigma_cond/note/numbers_and_fig.py`: numbers and figure for a note.
- `summarize.py`, `plot_*.py`: tables and figures; `make_patch.sh`: builds a patch adding the recipe to the repo.

How it was run (from this folder, `/home/coder/project/lid-repo/.venv/bin/python -u -B`, GPU 0,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`): recipe search via `queue1.sh` ... `queue4.sh` (`train.py --arch '<json>' ...`);
`launch_grid.sh` (`grid.py --recipe recipe_winner.json --out grid_runs --n-test 2000 --probes 16`);
`rerun_gates.sh`, `g5_queue.sh` / `g5_worker.sh` (`model_gp.py train --cell B:N --precond ...`, then `g5_eval.py`);
`launch_grid_v2.sh` (`grid_v2.py --recipe recipe_grid_v2.json --out grid_runs_v2 ...`); follow-ups as given in
each script's docstring (e.g. `grid_v2_extra_nu/run_extra.py --nu 100 --seed 0`).

Dependencies
- Frozen worktree `/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120` (added to `sys.path`):
  `models.image_gaussian_fields`, `models.pixel_mixture`, `models.native_gent`.
- `../prior_pointiness_20261119/gent_grid_winner/safe_noise.py` (noise sampler of the generalized-t cells).
- Data: `lid-repo/data/lid_benchmarks_exact/benchmarks/e2_arrows`; split: `worktrees/lid-research-readable/results/arrows_repair_20260910/data`.

Caveats
- Absolute local paths are hard-coded; `bench.py` writes to a local scratch temp directory.
- Not included: run outputs (`runs*/`, `grid_runs*/`), checkpoints, logs, result JSON, figures, reports, and
  `recipe_arrows_grid.patch` (output of `make_patch.sh`).
- Excluded: `sigma_cond/note/build_pdf.py` (builds an explanatory PDF, not research code).
- Edited for release: host names removed from comments (`launch_grid*.sh`, `budget.py`); labels translated (`numbers_and_fig.py`).
