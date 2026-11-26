# spiral_autoresearch_20261120

Question: on one benchmark cell (spiral, `e1/e1_spiral_pca/coefficients`, D = 30, d = 1), how low can the held-out
flow-matching (FM) loss of a rectified-flow model be pushed within the wall-clock training budget of the canonical
run? Fixed: the linear path `x_t = t x + (1 - t) z`, velocity target `x - z`, the protocol fit split and normalisation.
Free: architecture, optimiser, schedule, EMA, batch, time sampling, precision. Full LID curves of the resulting models
are read out with the protocol's readout as a secondary check.

## Layout
- `common.py`: cell loading, protocol normalisation, fixed evaluation draws (K = 64 per point) and the loss metric.
- `train.py`: entry point. Rectified-flow training with the whole step in one CUDA graph; `--measure N` for throughput, `--budget S` sets steps = floor(S * measured rate).
- `queue.sh`: runs `train.py` configurations one at a time on GPU 0 from a job list.
- `baseline_eval.py`: pilot checkpoints (protocol-selected and final weights) and an empirical-Bayes reference under the fixed metric.
- `measure_canonical.py`: measures the budget B (steady-state speed of the unmodified canonical training loop).
- `summarize.py`, `final_table.py`, `breakdown.py`, `plane_null.py`: loss tables, paired differences, per-t and per-coordinate splits.
- `lid_curves.py`, `eb_lid.py`, `fine_lambda.py`, `lid_select.py`: Full LID curves, empirical-Bayes curve, fine lambda grid, protocol scale selection and test MAE.
- `plots.py`: figures.

## How it was run
From the `lid-repo` root with `PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0`, `N=paper/notes/spiral_autoresearch_20261120`:
```bash
.venv/bin/python -B $N/baseline_eval.py; .venv/bin/python -B $N/measure_canonical.py
.venv/bin/python -B $N/train.py --name replica_canon_s0 --arch canonical --compile --steps 128000
.venv/bin/python -B $N/train.py --name f_b4096_s0 --seed 0 --budget <B> --compile --tf32 --batch 4096 --lr 1e-3 \
    --schedule cosine --warmup 0.02 --ema-decay 0.9998 --ema-start 0.75
$N/queue.sh $PWD/$N/q1.txt <budget seconds>      # job list: one "name|train.py args" per line
.venv/bin/python -B $N/summarize.py; .venv/bin/python -B $N/final_table.py; .venv/bin/python -B $N/breakdown.py replica_canon_s0 f_b4096_s0 eb
.venv/bin/python -B $N/lid_curves.py --pilot-final <run ...>; .venv/bin/python -B $N/eb_lid.py
.venv/bin/python -B $N/lid_select.py; .venv/bin/python -B $N/fine_lambda.py <run ...>; .venv/bin/python -B $N/plots.py
```

## Dependencies
Main `lid-repo` checkout at `/home/coder/project/lid-repo` (added to `sys.path`, read only): `experiments.fair_campaign`,
`experiments.global_campaign`, `experiments.global_campaign_v2`, `experiments.fair_measurements`, `experiments.fair_outputs`,
`experiments.fair_protocol`, `datasets.registry`, `models.training`, `models.point_residual_field`, `models.native_tasks`.
Pilot checkpoints from `prior_pointiness_20261119/seed_pilot/runs/rectified_flow` (not included). No frozen worktree.

## Caveats
- Absolute local paths (`/home/coder/project/lid-repo/...`) are hard-coded.
- Not included: data, `runs/`, `results/`, `logs/`, the report, and the queue job lists `q*.txt` (only .py/.sh files are released).
- `final_table.py` table labels were translated to English; it hard-codes some run names and measured constants.
