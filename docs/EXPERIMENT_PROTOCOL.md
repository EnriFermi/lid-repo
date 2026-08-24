# Fully validated protocol

## Levels of evidence

1. **Formula/unit:** the coefficients, signs, mean-path
   evaluation and the factor two for the current velocity are checked numerically.
2. **Analytic/oracle:** one and the same empirical Gaussian endpoint channel
   computes the posterior moments; the equivalent diffusion/FM/SB/NF readouts
   must coincide. On the half-space the response tends to `d - 2/pi`, the correction
   to `2/pi`, the full to `d`.
3. **Dataset contract:** the exact archive is checked by SHA-256, structure,
   split sizes, arrays and ground-truth policy.
4. **Learned bundle smoke:** an external model adapter exports all required
   fields; the runner checks the bundle and provenance before creating the output, then requires
   the declared fraction of finite predictions.
5. **Per-model matrix:** one Hydra job covers all requested
   dataset × representation × readout cells for one model/seed pair; raw
   predictions are present, the aggregate report is recomputed from them.

Oracle and learned results are always output in different tables.

## Implemented benchmark matrix

| Aspect of the paper | Dataset group | Automatically computed analysis |
|---|---|---|
| 3.1–3.5 geometry | Gaussian, Spheres, Spaghetti, Uniform, Moon, Funnel, Spiral | pointwise predictions + global known-LID metrics |
| 3.6 representation | coefficients vs IDR image | paired estimate difference after row-identity checks |
| 3.7 sample size | FMNIST step 1…13 | independent estimate/dispersion curves vs available and used train size |
| 3.8 transformations | downscaled/base, ADI, ME, ASE | paired delta MAE (`+k` for ADI, `0` otherwise) after label/order checks |
| 3.9 real-like known LID | Arrows | global metrics against the published `6 × arrows` construction label |

Known-LID aggregate metrics are mean/std, MAE, RMSE, signed bias, median absolute
error and finite fraction. Unknown-LID datasets report paired delta error,
sample-size stability and representation discrepancy. Every result retains
per-point estimates, selected-row hashes and targets so a declared downstream
analysis can be reproduced without rerunning models.

Some plots from the benchmark paper require row-level covariates that are absent
from the published archive contract: component/radius identity, distance to the
boundary, position on Moon/Spiral/Funnel and the overlap/quantization state for
Arrows. Therefore stratified error-vs-radius/edge/position plots are **not** considered
a ready output of this runner. They can be added as a separate Hydra analysis group
only together with a versioned covariate artifact, its SHA, a row
alignment rule and regression tests; until then the metrics
listed above remain the verifiable ones.

## Scale selection without leakage

- A declared geometric scale grid is evaluated on validation.
- Primary scale uses a target-free stability rule on adjacent log-scales.
- Ties resolve toward the scientifically declared endpoint: smaller model-space
  `sigma` for diffusion and larger `t` (toward `t -> 1`) for rectified flow.
- The full validation and test scale curves are stored.
- Test ground truth and test MAE are never consulted.
- `best_test_mae` may be reported only as an explicitly labelled, non-primary
  retrospective diagnostic to compare with the benchmark paper's procedure.

## Randomness

Hydra fixes the dataset seed, model seed and trace-probe seed. The train sampling,
initialization and minibatch-order seeds belong to the external versioned training
config and are linked to the result via its SHA-256. For a confirmatory study
at least three model seeds are recommended, but the current template uses seed 0 and
does not pass this wish off as an automatic coverage gate. Deterministic exporters
must yield the same input inventory and bit-for-bit identical `.npz` bundles
when rerun in the same environment.

## Acceptance gates

- 100% requested matrix coverage, no silently skipped cells;
- 100% finite target inputs; finite prediction fraction reported and at least
  the declared threshold;
- validation scale chosen without target array access;
- output checksum verification succeeds;
- model checkpoint/config SHA present for learned cells;
- canonical exact archive and regenerated fallback never aggregated together;
- representation transformations and any normalization are part of dataset
  identity.

These gates apply to a single model/seed Hydra matrix. Coverage of the full
family of models and seeds must be checked by a separate study-level manifest before
publishing a common table; the current runner does not declare several independent
Hydra jobs to be one completed study. Likewise, the agreement of the exact trace and
Hutchinson on a small-D fixture is a mandatory test of the external exporter
if it claims a stochastic trace, but it is not yet checked by this repository.

## Compute budget

The benchmark paper reports roughly 4–22 GPU-hours for FLIPD/LIDL on many
single datasets, up to several days for diffusion NB, and 10 days on 8 GPUs for
Arrows NB. A complete new four-family, multi-seed matrix is therefore a cluster
job, not a laptop smoke test. Infrastructure completeness and completed GPU
results are separate milestones.
