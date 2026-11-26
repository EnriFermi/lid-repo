"""Shared helpers of the Gaussian rectified-flow recipe study (2026-11-21).

Code root = the frozen worktree used by the beta x nu grid (imported read-only). Data, fit/holdout partition
(partition_source_train, seed 0) and protocol normalisation exactly as experiments.fair_campaign.run does them.

Selection set (decided before any run): the first 256 rows of the protocol's 1000 held-out source-train points of
each task (holdout order = partition selection_indices, = holdout_curve.npz query_ids of the grid runs). The test
split is used only for the final confirmation.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path('/home/coder/project/lid-repo')
# copies on another machine override these via environment variables: LIDRF_CODE, LIDRF_DATA, LIDRF_GRID
CODE = Path(os.environ.get('LIDRF_CODE', MAIN/'worktrees/lid-gent-flow-20261120'))
DATA = Path(os.environ.get('LIDRF_DATA', MAIN/'data/lid_benchmarks_exact/benchmarks'))
GRID = Path(os.environ.get('LIDRF_GRID', MAIN/'paper/notes/prior_pointiness_20261119/gent_grid_winner'))
PILOT = MAIN/'paper/notes/prior_pointiness_20261119/seed_pilot'
TASKS = [('e1/e1_spiral_pca/coefficients', 'spiral', 'spiral'),
         ('e2/e2_uniform_pca/coefficients', 'uniform', 'uniform'),
         ('e6/e6_exp_pca/coefficients', 'exp', 'exp'),
         ('e7/e7_crescent_moon_radius3.0/coefficients', 'crescent', 'crescent'),
         ('e8/e8_gaussian4_pca/coefficients', 'gaussian4', 'gaussian4'),
         ('e8/e8_spaghetti_pca/coefficients', 'spaghetti', 'spaghetti'),
         ('e8/e8_sphere4_pca/coefficients', 'sphere4', 'sphere4')]
SHORT = {k: s for k, _, s in TASKS}
REFNAME = {k: n for k, n, _ in TASKS}
KEY = {s: k for k, _, s in TASKS}
N_SEL = 256


def code_path():
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))


def tag(cell):
    return cell.replace('/', '__')


def baseline_run(cell, seed, beta='2', nu='inf'):
    return GRID/'runs'/f'b{beta}_n{nu}'/f'seed{seed}'/tag(cell)


def load_task(cell, steps=70000, beta='2', nu='inf'):
    """fit, holdout (raw), holdout indices, protocol config of the generalized-t cell (as run_pack resolves it)."""
    code_path()
    from experiments import fair_campaign as fc
    from experiments.fair_protocol import geometry
    from datasets.registry import load_split
    cfg, cells = fc.inventory()
    c = next(x for x in cells if x.key == cell)
    spec = fc.dataset_spec(c)
    loaded = load_split(DATA, spec, 'train', representation=c.representation, mmap_mode='r')
    raw = np.asarray(loaded.features).reshape(len(loaded.features), -1)
    geo = geometry(c.dataset, c.representation, loaded.feature_shape)
    part = fc.v1.partition_source_train(raw, loaded.lid, selection=cfg['campaign']['selection'], seed=0)
    config, _ = fc.resolve('rectified_flow', geo, rank=geo['ambient_dim'], device='cuda')
    config = dataclasses.replace(config, native_variant='gent_flowmatching', gent_beta=beta, gent_nu=nu)
    return dict(fit=np.asarray(part.fit_features), holdout=np.asarray(part.selection_features),
                holdout_ids=np.asarray(part.selection_indices), config=config, geo=geo, cell_obj=c, spec=spec)


def load_test(cell):
    code_path()
    from experiments import fair_campaign as fc
    from datasets.registry import load_split
    _, cells = fc.inventory()
    c = next(x for x in cells if x.key == cell)
    te = load_split(DATA, fc.dataset_spec(c), 'test', representation=c.representation, mmap_mode='r')
    return np.asarray(te.features).reshape(len(te.features), -1)


def selection_points(cell):
    """raw (256, 30) selection rows and their source-train ids (= first 256 grid holdout query ids)."""
    ids = np.load(baseline_run(cell, 0)/'holdout_curve.npz')['query_ids'][:N_SEL]
    code_path()
    from experiments import fair_campaign as fc
    from datasets.registry import load_split
    _, cells = fc.inventory()
    c = next(x for x in cells if x.key == cell)
    tr = load_split(DATA, fc.dataset_spec(c), 'train', representation=c.representation, mmap_mode='r')
    raw = np.asarray(tr.features).reshape(len(tr.features), -1)
    return np.asarray(raw[ids], dtype=np.float64), ids


def score(T, F, Tref, Fref, lam):
    """Primary score: mean |T - Tref| and |F - Fref| over points and lambdas; also lam <= 1 and lam > 1 parts."""
    lo = lam <= 1
    eT, eF = np.abs(T-Tref), np.abs(F-Fref)
    return dict(T=float(eT.mean()), F=float(eF.mean()), T_lo=float(eT[:, lo].mean()), T_hi=float(eT[:, ~lo].mean()),
                F_lo=float(eF[:, lo].mean()), F_hi=float(eF[:, ~lo].mean()))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
