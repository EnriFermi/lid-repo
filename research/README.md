# Research code: noise-kernel and training-recipe studies for diffusion/flow LID estimation

Code of seven studies run in November 2026 on top of this repository: training-recipe searches for Gaussian
rectified-flow models (spiral, Gaussian grid tasks, Arrows images), the generalized-t (beta x nu) noise-kernel
grid and its diagnostics, numerical checks of the density-slope criterion behind the Full/Response readouts,
a rank-consistency analysis of benchmark tasks, and an offline test of a label-free scale rule. Each folder keeps
the relative layout of the original working directory (`paper/notes/<study>/`) and has its own README with the
question, entry points, commands and dependencies. Code (`.py`, `.sh`, `recipe*.json`) and the theoretical
notes are included; experiment reports, run outputs, checkpoints and logs are not. Many scripts use absolute paths of the local checkout
(`/home/coder/project/lid-repo/...`) and import from a frozen worktree of this repository
(`/home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120`); see each README.

| Study | Question | Main entry points |
|---|---|---|
| `spiral_autoresearch_20261120` | Training recipe that minimises the held-out flow-matching loss of rectified flow on the spiral task at a fixed training time | `train.py`, `queue.sh`, `lid_curves.py`, `final_table.py` |
| `gauss_rf_autoresearch_20261121` | Training recipe of Gaussian rectified flow for the benchmark grid, judged by accuracy of LID curves against exact references | `make_spec.py`, `train_rf.py`, `eval_test.py`, `protocol_mae.py` |
| `arrows_rf_autoresearch_20261122` | Rectified-flow recipe for the beta x nu grid on the Arrows image task (D = 3072) within a one-GPU budget | `train.py`, `grid.py`, `grid_v2.py`, `launch_grid*.sh`, `recipe_*.json` |
| `prior_pointiness_20261119` | How the shape of the noise kernel (generalized-t, beta x nu) affects LID estimation error, and which mechanisms explain it | `gent_grid/`, `gent_grid_winner/`, `seed_pilot/`, `winner_recipe/` |
| `theory_general_principle_20261119` | Numerical checks of the conditions a density-slope criterion needs (kernels, manifolds, counterexamples) | `ex*.py`, `common.py` |
| `rank_consistency_20261119` | Whether benchmark tasks rank diffusion and flow-matching estimators consistently | `rank_consistency.py`, `plot_*.py` |
| `label_free_correction_valley_20261119` | Offline test of a label-free scale rule: valley of the clean-query correction | `mincorr.py`, `shift.py` |
| `theory/` | Theoretical notes of September to November 2026 (derivations, theorems, proofs), with an index and the status of each claim | `theory/README.md` |
