"""One benchmark cell with the generalized-t rectified-flow source (velocity + kernel-score heads).

The cell is the canonical fair-campaign rectified_flow cell (data, fit/holdout partition seed 0, point core,
128k steps, AdamW, clip 1.0, EMA, lowest-holdout-loss checkpoint, 29-point lambda grid, supervised and
Kneedle selection, test metrics). After the protocol resolves the rectified_flow config, three things change:
  * native_variant = gent_flowmatching with gent_beta / gent_nu (source noise, second core, Full readout);
  * the training seed (initialisation, noise draws, batch order) = --seed;
  * the expected parameter count doubles (two copies of the core; the ball's score core stays untrained).
The uniform ball (beta = nu = inf) has no kernel score, so its only readout is Response (also the primary).
The receipt records the change in config/actual_config and resolved.{gent, seed_override}.

The model code is in the worktree passed as --code-root (branch feat/gent-flow-20261120), so the main
checkout's models/ stays byte-identical while its own runs are in flight.

  /home/coder/project/lid-repo/.venv/bin/python run_cell.py \
      --code-root /home/coder/project/lid-repo/worktrees/lid-gent-flow-20261120 \
      --cell e1/e1_spiral_pca/coefficients --beta 4 --nu 5 --seed 0 \
      --canonical-root /home/coder/project/lid-repo/data/lid_benchmarks_exact/benchmarks --output <fresh dir>
"""
import argparse
import dataclasses
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-root', type=Path, required=True); p.add_argument('--cell', required=True)
    p.add_argument('--beta', required=True); p.add_argument('--nu', required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--canonical-root', type=Path, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--steps', type=int)
    p.add_argument('--preflight', action='store_true')
    a = p.parse_args()
    root = a.code_root.resolve()
    sys.path.insert(0, str(root))
    from experiments import fair_campaign, fair_outputs
    from experiments.fair_protocol import ROOT
    from models.native_gent import kernel_parameters, is_ball
    if ROOT.resolve() != root:
        raise RuntimeError(f'imported the campaign from {ROOT}, expected {root}')
    beta, nu = kernel_parameters(SimpleNamespace(gent_beta=a.beta, gent_nu=a.nu))
    resolve = fair_campaign.resolve

    def gent_resolve(variant, *args, **kwargs):
        if variant != 'rectified_flow':
            raise ValueError('the generalized-t source replaces the rectified_flow cell only')
        config, resolved = resolve(variant, *args, **kwargs)
        config = dataclasses.replace(config, seed=a.seed, native_variant='gent_flowmatching',
                                     gent_beta=a.beta, gent_nu=a.nu)
        resolved = dict(resolved, seed_override=a.seed,
                        gent=dict(beta=a.beta, nu=a.nu, base_variant='rectified_flow', cores=2,
                                  readouts=['response'] if is_ball(beta, nu) else ['full', 'response']),
                        actual_parameters=2*resolved['reference_parameters'])
        if isinstance(resolved.get('common_training'), dict):
            resolved['common_training'] = dict(resolved['common_training'], seed=a.seed)
        return config, resolved

    fair_campaign.resolve = gent_resolve
    if is_ball(beta, nu):
        readouts = fair_outputs.readouts
        fair_outputs.readouts = lambda variant: ('response',) if variant == 'rectified_flow' else readouts(variant)
    fair_campaign.run(argparse.Namespace(variant='rectified_flow', cell=a.cell, output=a.output,
        canonical_root=a.canonical_root, generated_root=None, device=a.device,
        steps=a.steps, preflight=a.preflight, reference=None))


if __name__ == '__main__':
    main()
