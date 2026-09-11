# Common comparison protocol

This run combines the fixes for ordinary data and Arrows. The architecture rule
depends on the data representation and applies to all methods on it.
Full matrix: 39 representations × 11 native interfaces = 429 training runs.
Commands are run from the source checkout with the upstream/train
dependencies installed. The new protocol does not change the reproducible old defaults.

| Data | Ten vector interfaces | NF |
|---|---|---|
| Coefficients and linearly rendered PCA sets | One spectral residual core, width512, identical fit-only covariance normalization | Invertible RealNVP in the same covariance wrapper; width set by the actual capacity of the shared core |
| Spatial images: Arrows and Fashion-MNIST/transforms | One U-Net width32 and a shared Gaussian-tail parametrization | Invertible image RealNVP with eight U-Net conditioners; width chosen by the total parameter count |

In the NF, the U-Net is the conditioner of the invertible coupling layers. The NF itself remains an exactly
normalized density with an inverse map and a full Jacobian determinant.
This is not the same generative architecture as diffusion. On RGB Arrows the shared
vector U-Net has 893507 parameters, the NF 908928 (difference 1.73%). On single-channel
images these are 892353 and 905008 (1.42%). The width choice does not use LID or MAE.
In the covariance sets the capacity is counted after the rank is determined on the fit data;
the true LID is not used for this. The NF parameter difference is limited to 10%.

All methods share seed0, 128000 updates, batch256, AdamW2e-4,
weight decay1e-6, gradient clipping1 and float32 without TF32. The pairs Z,−Z give 256
computed examples, that is 128 distinct clean observations per step. The last
8000 updates use cosine decay to 1% LR and EMA0.999. **VP also uses
this shared recipe**, without the former exceptions for clipping, cosine and EMA.
The native targets, loss weights and time/noise distributions are kept:
these are definitions of the compared methods, not backbone settings. The number of updates
and examples is equal; FLOPs equality is not claimed, and the actual time is recorded.

Fit/holdout are chosen by a single source-train splitmix64 seed0 rule. All methods
see the same objects and use only fit for normalization. The weights are chosen by
the minimum native holdout loss, with the same checking frequency and access to
the raw/EMA states. The Known-LID λ is chosen by the former supervised bounded-v2
rule on a single physical grid, without extra refinement for individual
methods. For vector data the trace is exact in the trained wrapper for all methods;
for images all use 64 identically specified Hutchinson probes. NF OLS5 remains
a separate native readout, and the exact derivative in float64 is additionally saved.
Test is opened only after the checkpoint/scale receipt is written and uses all
the original test queries. Success of this protocol does not imply uniform λ→0 convergence.

In tasks without known LID the target-free reference-mean Kneedle is kept.
Dependent E1/E5 cells must obtain the scale from the completed reference cell
of the same method and protocol. They may not re-tune the scale on their own
results. The absence of a knee is recorded as `selection_failed`.

## Commands

Check all architecture routes without launching training:

```bash
python -m experiments.fair_campaign matrix --output artifacts/fair/matrix.json
```

Launch one cell of the new comparison:

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.fair_campaign run \
  --variant vp_diffusion --cell e2/e2_arrows/dataset \
  --canonical-root data/lid_benchmarks_exact/benchmarks \
  --output artifacts/fair/runs/vp_diffusion/e2_arrows_dataset
```

The syntax is the same for all 11 variants listed in `matrix.json`.
For E3/E4 pass `--generated-root data/generated_benchmarks`. Launch
independent cells on different GPUs; reference cells must finish before
the dependent ones. For example, for E1 step2 one adds
`--reference artifacts/fair/runs/vp_diffusion/e1_step1/complete.json`.
Every output must be new; the source checkpoints and progress are preserved.

Short technical check: add `--preflight --steps 20` to the same command
and a separate output. It uses restricted fit/holdout/test subsets
and a shortened budget; **such results are forbidden in benchmark aggregation**.

Aggregation after the full selected matrix is complete:

```bash
python -m experiments.fair_campaign aggregate \
  --root artifacts/fair/runs --scope all --output artifacts/fair/results.json
```

`--scope known_lid` checks the full Known-LID subset. The aggregator requires all
combinations, unified sources/protocol, correct budgets, actual configs,
consistent data/indices/normalization/test-count, saved weights and unchanged
selection/prediction receipts. It rejects old results, an incomplete
matrix, duplicates and preflight. Results of earlier diagnostics do not become
new results from a single configuration change: a real rerun is needed.

Checks of the new code:

```bash
python -m pytest -q tests/unit/test_fair_comparison.py
```

They check all routes, parameter matching, identical native
posterior/Jacobian after transformations, preservation of the Arrows VE/RF formulas and
gradients, NF invertibility and agreement of the full determinant with autodifferentiation.
