"""One benchmark cell of `experiments.fair_campaign run` with a different training seed. NOT RUN YET.

Everything is the canonical fair-campaign cell (data, fit/holdout partition seed 0, architecture, 128k steps,
29-point lambda grid, supervised and Kneedle selection, test metrics). The only change: the training seed
(initialisation, noise draws, batch order) is replaced by --seed after the protocol resolves the config.
The receipt records the seed in config/actual_config/resolved.common_training and resolved.seed_override.

Run from the lid-repo root (GPU run requires the author's approval of the pilot):
  .venv/bin/python paper/notes/prior_pointiness_20261119/seed_pilot/run_cell.py \
      --variant rectified_flow --cell e1/e1_spiral_pca/coefficients --seed 1 \
      --canonical-root data/lid_benchmarks_exact/benchmarks --output <fresh dir>
"""
import argparse
import dataclasses
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments import fair_campaign  # noqa: E402

_resolve = fair_campaign.resolve


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True); p.add_argument('--cell', required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--canonical-root', type=Path); p.add_argument('--generated-root', type=Path)
    p.add_argument('--device', default='cuda'); p.add_argument('--steps', type=int)
    p.add_argument('--preflight', action='store_true')
    a = p.parse_args()

    def seeded_resolve(*args, **kwargs):
        config, resolved = _resolve(*args, **kwargs)
        config = dataclasses.replace(config, seed=a.seed)
        resolved = dict(resolved)
        if isinstance(resolved.get('common_training'), dict):
            resolved['common_training'] = dict(resolved['common_training'], seed=a.seed)
        resolved['seed_override'] = a.seed
        return config, resolved

    fair_campaign.resolve = seeded_resolve
    fair_campaign.run(argparse.Namespace(variant=a.variant, cell=a.cell, output=a.output,
        canonical_root=a.canonical_root, generated_root=a.generated_root, device=a.device,
        steps=a.steps, preflight=a.preflight, reference=None))


if __name__ == '__main__':
    main()
