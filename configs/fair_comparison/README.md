# Common comparison protocol

The current protocol is `native_tasks_points_scalar_nf_pfgm_disabled_v13`.
By the author's decision of12 September the spatial Fourier features are removed:
all11 field methods use a single `PointResidualCore` on vector data,
with a first layer D→512 and four residual blocks. The input is only the coordinates of
the points; time/σ are encoded separately. At30D this is2,698,014 parameters per field;
DSB has two fields. For images the shared U-Net width8 remains.
The NF remains a single sigma-conditioned invertible model; its capacity is matched
to the actual shared backbone by the former10% rule.
In v12 the NF receives only the scalar log(σ) via an MLP: there are no sin/cos or frequency banks
in either the vector-NF or the image-NF. The capacity recomputation selects width512 for
the vector-NF and two width5 conditioners for the image-NF. New native NF training
with the old frequency conditioning is forbidden; historical weights keep
the recorded architecture on loading.

Composition:39 representations ×11 methods =429 cells. PFGM++ is temporarily excluded
by the author's decision: its code, kernel and tests are kept, but the matrix, the launch and the tables
of the experiment do not use it. The exclusion is explicitly recorded in `disabled_variants`.
The native targets, loss and corruption laws
are kept. The previously accepted v10 policy of29 model logarithmic λ
and Kneedle over log(λ) is unchanged. The formulas, the PFGM++ Full restrictions and the DSB rules
are given in [native_methods.md](../../docs/native_methods.md).
New trainings with the historical spatial-Fourier configuration are rejected;
loading old checkpoints reproduces their old architecture.

Automatic checkpoint deletion is disabled in all drivers. The final
`model.pt`/`checkpoint.pt` are kept for recomputing metrics;
the recorded state `progress.pt`/`training_progress.pt` is also kept.
In the global campaign and the NF ablation, the presence of a final checkpoint allows
resuming an interrupted metric computation without retraining, even if
a progress file is next to it. Accepting ready-made files checks their integrity. Old
artifacts whose weights have already been deleted remain historical records.

## Historical description of v8 — not the settings of new runs

Protocol `full_primary_shared_selection_matched_nf_v8` performed
the author's decisions of 11 September: a shared image U-Net of width8, a reduced image NF
and the full data space. No presented coordinate is removed
a fitted projection. The architecture rule depends on the data representation
and applies to all methods on it. The earlier projected results are excluded
from the paper, including from ablations; the old checkpoints are kept as history.
Full matrix: 39 representations × 13 native interfaces = 507 training runs.
Commands are run from the source checkout with the upstream/train
dependencies installed. The new protocol does not change the reproducible old defaults.

| Data | Twelve vector interfaces | NF |
|---|---|---|
| Full presented coefficients | One spectral residual core width512; all input and output coordinates are trainable, only the scalar fit normalization and schedule scaling | Invertible RealNVP over the whole ambient dimension, without an analytic normal complement |
| All images, including PCA renders, Arrows and Fashion-MNIST | One U-Net width8 and a shared Gaussian-tail parametrization, without pixel projection | Image RealNVP with two U-Net conditioners of width4; capacity chosen only by the parameter count |

In the NF, the U-Net is the conditioner of the invertible coupling layers. The NF itself remains an exactly
normalized density with an inverse map and a full Jacobian determinant.
This is not the same generative architecture as diffusion. On RGB Arrows the shared
field U-Net has 98195 parameters, the NF 106452. On single-channel
images these are 97905 and 106012. For the image NF only the declared
widths and even numbers of coupling layers are enumerated, minimizing the parameter-count mismatch.
Quality on fit/holdout/test does not enter this choice. The two layers use
complementary checkerboard masks; every pixel can be transformed.
For coefficients the capacity is determined by the full input dimension;
the covariance and rank of the data are not estimated. For any NF the difference
difference from the shared spectral core is limited to 10%.

t-Flow and PFGM++ go through the same resolver as VE, VP, Gaussian RF, bridge
and the other affine-FM interfaces. They have no separate choice of width, kernel
class or number of blocks. The native kernels/losses remain the definition of the method.
Version8 applies to new runs; the previously measured128k results of the new
models belong to producing b90a2b7/v6 with image width32. Their weights and numbers
do not become width8 results after a configuration change.

All methods share seed0, 128000 updates, batch256, AdamW2e-4,
weight decay1e-6, gradient clipping1 and float32 without TF32. The pairs Z,−Z give 256
computed examples, that is 128 distinct clean observations per step. The last
8000 updates use cosine decay to 1% LR and EMA0.999. **VP also uses
this shared recipe**, without the former exceptions for clipping, cosine and EMA.
The existing targets, loss weights and time/noise distributions are kept.
In this case VE, the Gaussian bridge and the six affine-FM interfaces in the current
canonical posterior parametrization reduce to a single training problem.
Different scheduler names do not make them independent training baselines.
The exact explanation and the check of the loss/gradients: `docs/BENCHMARK_FULL_CONTRACT.md`.
The updates are equal
and examples is equal; FLOPs equality is not claimed, and the actual time is recorded.

Fit/holdout are chosen by a single source-train splitmix64 seed0 rule. All methods
see the same objects and use only fit for normalization. The weights are chosen by
the minimum native holdout loss, with the same checking frequency and access to
the raw/EMA states. The Known-LID λ is chosen by the minimum Full holdout MAE over all29
candidates λ=2^(k/2), k=−16,…,12: from1/256 to64. The main pointwise Kneedle
receives exactly the same candidate array for every method. For vector data the
the trace is exact over all ambient coordinates for all methods;
for images all use 64 identically specified Hutchinson probes. NF OLS5 remains
a separate native readout, and the exact derivative in float64 is additionally saved.
Test is opened only after the checkpoint/scale receipt is written and uses all
the original test queries. Success of this protocol does not imply uniform λ→0 convergence.

In tasks without known LID the target-free reference-mean Kneedle is kept.
Dependent E1/E5 cells must obtain the scale from the completed reference cell
of the same method and protocol. They may not re-tune the scale on their own
results. The absence of a knee is recorded as `selection_failed`.

## Measurement fixes of 2026-09-11

Selection version `common_grid_v3` keeps the architectures
and the training. By the author's decision both main Known-LID selectors use
the same29 candidates: supervised checks all of them by holdout MAE, Kneedle
uses the curve without LID labels. The one-sided bounded-v2 extension is replaced by
a full search on this fixed grid. Before test is opened, the
automatic-selection rules and the selected supervised λ are frozen.

| Field `diagnostic_metrics` | Selection rule | Candidates |
|---|---|---|
| `kneedle_legacy` | Only historical reproduction of the former FLIPD | 22 VP-times, physical λ≈0.210656–3.229097 |
| `kneedle_common_grid` | Main automatic Kneedle; reference-VP-time coordinate | 29 half-steps of log2 λ from1/256 to64 |
| `supervised_common_grid` | Main MAE minimum on the source-train holdout; frozen before test | The same 29 candidates |

The main row `metrics.full` for all twelve fields, including t-Flow/PFGM++,
or NF `metrics.ols5` (density derivative) uses the full29-grid
supervised selection. The main automatic result is explicitly exported to
`automatic_metrics`; these are the same numbers as in `diagnostic_metrics.kneedle_common_grid`,
not an additional independent method. The frozen measurement plan sets
`primary_automatic_metric=kneedle_common_grid`. The narrow grid is not substituted
into the main result when the wide one performs poorly. Kneedle errors on the common
grid are results of the method and do not block a fair comparison.

Kneedle0.8.6 is fixed; S1, convex/decreasing, online=false, interp1d.
If no knee is found, the pointwise method returns the ambient dimension, like the former
baseline. MAE includes all queries, including the fallback. `fallback_n` counts
failures, `boundary_n` the knees found at the ends of the grid, `selected_lambda_counts`
stores the distribution of selected scales. A boundary is not retroactively renamed to
a failure. The full curves, indices and flags are saved in
`test_scale_curves.npz`, the answers/targets/IDs in `test_predictions.npz`.

For E1/E5 the former mean-Kneedle on50 candidates of the full range is kept;
the narrow22-point grid does not apply to it. Before training a dependent cell,
the reference artifacts, the validity of the scale and the identical budget are
checked. A copy of the reference receipt is stored with its hash. A failure carries both reasons:
`reference_selection_failed` and the original `reference_failure_reason`.
A completed training with a selection failure remains a missing LID measurement:
`measurement_status=selection_failed`, empty metrics. No default λ
is substituted. Aggregation reports `coverage` for selected, scale_unresolved
and selection_failed and returns `complete_with_selection_issues` if not all
selections are successful and resolved with respect to the boundary.

Before publishing `complete.json` the runner repeats the selection on the saved holdout,
checks the identity of the frozen receipt and recomputes all metrics/pointwise
decisions from the arrays. The aggregator repeats these checks and cross-checks the reference chains.
This is a check of artifact consistency, not a proof of training quality.

### Full export of measurements

All twelve fields store `full` and an additional `response` on a single
checkpoint. The single shared selector receives Full: the minimum Full-MAE on
holdout or Kneedle on the Full curve. Response repeats the scale chosen for Full;
for pointwise Kneedle, its index for each query and the same
ambient fallback when there is no knee. There is no separate selection by Response.
The NF stores Full via OLS5 and the exact density derivative additionally.
For t-Flow/PFGM++ Full uses the native Student formula with the derivative of the
posterior with respect to log(lambda); the Gaussian squared-displacement formula
does not apply to them. The formula and independent checks are given in
`docs/BENCHMARK_FULL_CONTRACT.md`.

In E1 `reference_metrics` stores the difference of the mean LID of the current and reference models
on identical test data. `n_source_train` means the original number of training
objects before the fit/holdout split; the sizes of the parts actually used are also
saved. In E5, for each original row we compute
`d_i = prediction_transformed_i - prediction_reference_i`, then
`MAE_delta = mean(abs(d_i - expected_lid_delta))`. Averaging predictions before
taking the absolute value is not allowed here. Class labels are saved, the number and
order of query IDs and labels are checked; the copy of reference predictions is linked by hash to the receipt.
Pair identity relies on the row order of the canonical archive: before
using the split the runner cross-checks all loaded files against
`input_manifest.json`. The manifest was obtained from the saved input inventory of rerun
64ae8a405a42c248d14c, including its canonical/generated source-preflight receipts.
Repeated class labels do not by themselves prove an image match.
Even a permutation within a class changes the file hash and is now rejected.
Generated E3/E4 is cross-checked against a separate frozen snapshot and is not called
the canonical archive. Test files are checked only after λ is frozen.

All reference metrics are recomputed before a cell is completed and during aggregation.
The export contains the effective true-LID mean/min/max for known targets and does not
assign an absolute true LID to E1/E5. Precisely the absolute dimension is unknown;
the expected changes of E5 are set by the transformation protocol.

Aggregation creates a JSON, an adjacent `*.results.csv` with all measured cells
and `*.scores.csv` with the six scores of the former table in long format:

- Known-LID: the mean of `log(1 + MAE / abs(mean(true_LID)))` first over cells
  within a suite, then equally over the five suites; the result is `exp(mean) - 1`.
  Coefficients and dataset are separate, seven canonical cells each.
- Arrows: a separate MAE against the nominal known targets.
- E1: the trapezoidal integral of `log(1 + abs(mean_delta_error/reference_mean))`
  over `log2(max(n_source_train)/n_source_train)`, divided by the interval length;
  then `exp(value) - 1`. All13 conditions are used. If the reference mean is zero
  the relative score is undefined: the numeric value is empty, the reason is explicit.
- E5: `exp(mean(log(1 + MAE_delta))) - 1` separately for the four invariant and
  the two dimension-increasing transformations, without the reference row.

All six scores are better when smaller. The main supervised and the main
common-grid Kneedle are separated by explicit protocol IDs; E1/E5 in both tables use
the same reference measurements. The old narrow Kneedle exists only in the detailed
historical track. Generated E3/E4 are not mixed with the35 canonical cells.
The tables contain all13 main interfaces and the additional dependent readouts;
the selection of eight rows for the human edit of the manuscript is not performed automatically.

A selection failure does not drop the cell from the mean: the whole corresponding score
gets `selection_failed` with no number. Incomplete coverage likewise gets no mean
over the remaining cells. A boundary supervised selection remains a numeric result
and is accounted for separately in `boundary_selected_cells`; the pointwise fallback is included
in MAE, and its count is saved. The old `paper/unified_results.csv` is not replaced.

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

The syntax is the same for all 13 variants listed in `matrix.json`.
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

Separately check the reproducibility of the measurements of a completed run, including an
explicitly marked preflight:

```bash
python -m experiments.fair_campaign verify --receipt artifacts/fair/runs/example/complete.json
```

Checks of the new code:

```bash
python -m pytest -q tests/unit/test_fair_comparison.py tests/unit/test_fair_measurements.py tests/unit/test_fair_outputs.py tests/unit/test_non_gaussian_fields.py
```

They check all routes, parameter matching, identical native
posterior/Jacobian after transformations, preservation of the Arrows VE/RF formulas and
gradients, NF invertibility and agreement of the full determinant with autodifferentiation.

## t-Flow and PFGM++

Protocol v6 keeps the variants `t_flowmatching` and `pfgmpp` from
`non_gaussian.yaml` added in v5. The old11 methods keep their targets,
shared optimizer and scales; all13 use the new full-ambient architecture rule.
For the new variants the syntax is
`fair_campaign run` is the same, for example `--variant t_flowmatching`.

Both kernels are **radial multivariate Student-t**, with a single shared chi-square
denominator per object. For t-Flow nu5 is fixed, for PFGM++ the augmented dimension is128
(equivalent to Student-t nu128). These are two native methods of the same kernel family.
The tail parameters are not tuned on the dataset or LID.

[t-Flow, Appendix B, Eq.164–166](https://arxiv.org/html/2410.14171v2) uses
uniform native time and noise MSE.
[PFGM++, Eq.4–6](https://proceedings.mlr.press/v202/xu23m/xu23m.pdf) uses
the radial Poisson field and
[EDM objective](https://github.com/Newbeeer/pfgmpp/blob/main/training/loss.py).
Lognormal sigma is converted from sigma_data=.5 to the shared fit-RMS units sigma_data=1:
mean=-1.2+log(2), std=1.2. The distribution is conditionally restricted to the shared support via
inverse CDF; noise radii and tails are not clipped. The native sampling/loss are
explicit differences between the methods; the comparison does not isolate only the kernel shape.

The shared physical lambda means the RMS of the noise **per ambient coordinate**.
Student scale sigma=lambda*sqrt((nu-2)/nu), PFGM radius r=lambda*sqrt(nu-2).
The native t-Flow time equals k/(k+lambda), where k=sqrt(nu/(nu-2)). For the former
Gaussian models lambda and both29-point grids do not change.

The native Student-t kernel is applied over the whole ambient dimension. All coordinates
go into the shared core or U-Net; the posterior on normal directions is not set
analytically. The conditional Student kernel of the old covariance wrapper is kept only
for loading and checking historical code, not for new benchmark runs.
The core and the number of parameters coincide with the shared Gaussian fields on the same representation.

The main readout of the new models is only `response=trace(Db)`, where b is the posterior
mean. It equals `N*t+t*(1-t)*div(v)` for t-Flow and `N-r*div(u)` for PFGM++.
Gaussian `full`, `fm_to_score` and the likelihood substitution are explicitly rejected.
Holdout MAE and Kneedle choose the scale from this native response; the result is
stored in `metrics.response`. A small MAE at the chosen scale does not by itself
prove accuracy in the limit of lambda to zero.

For a direct API call use
`training.predict_lid(result, raw_query, lambda_rms, readout='response',
divergence_backend='exact', trace_probes=0)` on the full vector;
for images use `divergence_backend='hutchinson', trace_probes=64`.
it applies the saved normalization itself. For the new classes `model.forward(y, lambda)`
returns the posterior mean in canonical normalized coordinates. The native
velocity is available via `model.native_velocity(state, t)`, the radial field
via `model.poisson_radial_field(y, r)`; these low-level methods also work
in normalized coordinates. Their field cannot be obtained by simply renaming the
posterior output of `forward` to velocity or score.
