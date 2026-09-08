# New VP baseline and an honest comparison of families

Working specification for the next run. 5 September 2026.

## Why we are changing this

We need a substantive FLIPD baseline, not an exact reconstruction of the unavailable
fork. We keep the benchmark data, the diffusion architecture type, the VP process and
the score-matching objective from the available code. We choose the network width and budget ourselves,
check the training, and describe this choice explicitly. We do not claim to reproduce
the published numbers one to one.

In the old table the diffusion row is a **VE x0-denoiser**, not VP. The old results and
checkpoints remain VE. Renaming them to FLIPD/VP is not acceptable: a new
run with a separate scientific identity is needed.

Addition by the author's decision: in the new campaign we keep **both diffusion
rows, VP and VE**. On known-LID data we publish two protocols from one checkpoint:
supervised held-out-train MAE selection and label-free Kneedle from the available
FLIPD code. These variants are wired into a separate versioned v2 runner; below
its scientific contract and the limits of interpretation are recorded.

What is already in this change:

- `models/vp_baseline.py`: VP schedule, reduced bottleneck MLP, objective,
  denoiser and score/divergence export. The LID formula is reused from
  `models/readouts.py`, the trace from `models/neural_fields.py`.
- `experiments/vp_baseline_pilot.py` and `configs/vp_baseline_pilot.yaml`: a small
  Hydra pilot with a train-selection holdout, saving of checkpoints, predictions
  and hashes. This is not a new runner for the whole campaign.
- Unit/integration tests: signs, coordinates, analytic Gaussian, trace,
  architecture, checkpoint roundtrip, absence of optimizer/selector overlap,
  refusal to use test on a boundary selection, hash checks and an overwrite ban.
- `datasets/vp_pilot.py` contains only two portable pilot fixtures;
  the old local `ve_*` scripts are not needed to launch the new pilot.

The full v2 benchmark is not yet complete in this commit. The implementation is placed in
`experiments/global_campaign_v2.py`, `experiments/global_parallel_v2.py` and
`experiments/v2_canary.py`; the historical v1 runner and its sealed results
are not renamed and not overwritten.

The numerical rows verified in the pilot report below should be considered only
a historical diagnostic. In the delivered commit, three producing-source SHAs from
`docs/results/vp_pilot_20260905.json` do not match the files of the same Git tree:
`models/vp_baseline.py`, `models/training.py` and
`experiments/vp_baseline_pilot.py`; one more listed source file is missing.
Therefore the JSON and PNG are not a provenance-valid result of the new v2
run and are not used as its input or acceptance evidence.

## 1. Data and splits

Use the **published archive**, rather than rerunning the generator:

```bash
uv sync --frozen --extra train --group dev
uv run lid-benchmarks-data verify --archive data/benchmarks.zip
uv run lid-benchmarks-data extract \
  --archive data/benchmarks.zip \
  --destination data/lid_benchmarks_exact
```

Expected SHA-256 of the archive:
`ce0d153a1a78a3a752b29ec2e60167134b6b20c3249db2fe92f9fc1b8b8a9181`.
Registry: `configs/datasets/registry/paper_benchmarks.yaml`. Do not modify the
archived `.npy` files themselves. Keep the existing checks and in-memory LID corrections:
Spaghetti — 1, Funnel — 2, Crescent Moon — 3, archived Spheres — 5.
The name `sphere4` is misleading here: the artifact contains S5, not S4.

For known dimensions the benchmark usually provides 100000/1000/1000 objects;
Arrows — 100000/10000/10000. These are the sizes of the original splits, not the number of examples
that actually reached the optimizer.

Keep the existing deterministic boundary `optimizer-fit` /
`train-selection`: `splitmix64_rank_v1`, fraction 0.2, maximum 1000,
minimum selection 2, minimum fit 8. Identical indices for all models of one
dataset/representation cell. One cannot give some models the whole train set while others
get a holdout subtracted. For small E1 sizes, record explicitly both the original N and the actual
N_fit: for example, 12 original objects do not mean 12 optimizer objects.

On `train-selection`, the native loss is allowed for checkpoint selection and LID for
scale selection. This part does not take part in the optimizer. Benchmark validation/test
are not used to tune the scale; in the main protocol we turn to them
after it is frozen. This is **our supervised held-out protocol**, not the upstream
selection by test MAE. It is shared across families and does not give FLIPD less information
than the competitors.

In the name of the new supervised track, "validation" means this existing
optimizer-disjoint `train-selection`, and not a silent reassignment of the archived
`val`. The native loss selects the checkpoint before both LID protocols. Kneedle does not
receive the ground-truth LID and does not change the checkpoint; details in Section 6.

Generated E3/E4, if we keep them in the matrix, have a separate origin and
use the already existing `datasets.generated_e3_e4`. Do not mix them with the
canonical data in the reproduction description.

### Sample-size, transformations, Arrows

- **Sample-size / E1:** 13 FMNIST train sizes from 50000 to 12; check by hashes that the validation/test
  rows are identical across variants. Reference — step1.
  Save a separate curve of the LID estimate versus N, and not only the mean score.
- **Transformations / E5:** ME — powers 0.25 and 4; ASE — upscaling; ADI —
  adding 0/4/8 factors. The expected LID difference is 0 for ME/ASE and k
  for ADI. Use the correct reference from the registry, including the downscaled
  control; do not compare everything with an arbitrary FMNIST. Check the row order and
  the transform/reference correspondence; matching class labels by itself does not
  prove a correct pairwise assignment.
- **Arrows:** use the original images and the construction label 6k.
  Do not fix the renderer while keeping the old dataset ID. Before
  launch, check RGB/layout, dtype, value range, several images
  and the scale after preprocessing. Quantization/overlaps are a separate caveat
  of this benchmark, and not a reason to attribute the error to diffusion alone. Until the
  data gate is passed, do not return Arrows to the headline known-LID aggregate. Even after the
  gate, show it separately from the analytic manifolds.

## 2. Preprocessing: one explicit coordinate system

For the new controlled comparison keep the train-fit mean + **one shared
scalar RMS**, as in the current trainer:

\[
\mu=\frac1N\sum_i x_i,\qquad
c^2=\frac1{ND}\sum_i\|x_i-\mu\|^2,\qquad
\widetilde x=(x-\mu)/c.
\]

Identical `mu`, `c` and hashes for all families of one cell. Do not re-estimate them
on holdout/test. Do not apply per-coordinate whitening, clipping or
dequantization for just one model. Do not stack a hidden normalization
inside the model on top of a separate transform in the loader.

This is a deliberate shared preprocessing, not a pretended copy of FLIPD.
The available FLIPD image config uses a fixed Normalize(0.5, 0.5), that
is, for RGB after ToTensor — [-1,1]. We keep the shared RMS so as not to guess the
handling of the nonstandard benchmark arrays and to have comparable scales within
our comparison. State the change explicitly in the appendix.

All lambda values below are given after this transformation. In the original units
the effective noise equals `c * lambda`. The values of the nominal VP time and the VE sigma
cannot be compared directly.

## 3. VP baseline: process, network, loss, readout

The model input is

\[
Y_t=a(t)\widetilde X+s(t)Z,\quad Z\sim N(0,I),\quad
B(t)=0.1t+\tfrac12(20-0.1)t^2,
\]
\[
a(t)=e^{-B(t)/2},\qquad s(t)=\sqrt{1-e^{-B(t)}},\qquad
\lambda(t)=s(t)/a(t).
\]

In training `t ~ Uniform[0,1)`, independent of the example and Z. Here 20 is the
**final value** of beta, not its slope. At t=1, a≈0.00657 and lambda≈152:
this is a completely different range from the old VE with sigma_max=1.

The network returns the **negative noise** `h_theta(Y_t,t)`, target = `-Z`:

\[
L=\mathbb E\sum_{j=1}^{D}(h_{\theta,j}(Y_t,t)+Z_j)^2.
\]

This is what the available `LightningDiffusion.loss` does. In the table of the
FLIPD paper itself, likelihood weighting is stated; do not mix the two variants.
Our choice is the executable negative-noise MSE from the code. In the manifests record the
feature-sum reduction: switching to feature-mean changes the gradient units and must
not happen silently. For loss plots one can additionally divide by D.
Do not substitute an x0 target and do not add EDM preconditioning to this baseline.

The architecture is a fully connected U-shaped MLP with SiLU and concatenative skips,
a sin/cos embedding of native time of dimension 128. Encoder widths:

```yaml
hidden_sizes: [1024, 512, 256, 256, 128, 128]
time_dim: 128
```

The decoder is mirrored; the output is not zeroed. This is a quarter of the original hidden widths
of FLIPD [4096,2048,1024,1024,512,512], but the same network type. The sizes were verified
by counting parameters, not by an approximate comparison of hidden_dim:

| Ambient D | Parameters in the new MLP |
|---:|---:|
| 30 | 3 200 034 |
| 256 | 3 756 672 |
| 784 | 5 455 248 |
| 1024 | 6 411 648 |
| 3072 | 19 258 752 |

For FLIPD at a **clean** point x one needs to evaluate the network at y=a(t)x, not at x and not
at a randomly noised x. Score and denoiser:

\[
q_\theta(y,t)=h_\theta(y,t)/s(t),\qquad
\widehat x_0(y,t)=\frac{y+s(t)h_\theta(y,t)}{a(t)}.
\]

Then use the existing formula `diffusion_flipd`:

\[
\widehat d=D+s^2\{\operatorname{div}_y q_\theta+\|q_\theta\|^2\}
=D+s\operatorname{div}_y h_\theta+\|h_\theta\|^2.
\]

The divergence is taken with respect to the native input y. Differentiating the composition
`model(a*x,t)` with respect to x yields an extra a — this is a different quantity.
In `diffusion_flipd(..., sigma=...)` pass s(t), **not lambda**.

### Additional VE row

VE remains a separate model of the new comparison, and not just a historical
artifact. Keep the current x0 target, log-uniform sigma sampling,
`diffusion_loss_weighting=sigma_squared_score` and
`diffusion_preconditioning=none`. Do not enable EDM automatically and do not
rename log-noise FM to VE, even when their population formulas coincide.

For VE, the shared reduced backbone, budget, preprocessing and the new training
support `sigma=lambda` from 1/256 to 64 apply. Therefore this is a new training run with a separate
ID. The old checkpoint with sigma_max=1 cannot be used for this row on the
extended grid. Keep the historical configs and results unchanged.

## 4. Other models: what we align, what we leave alone

All vector-field models get the same bottleneck backbone and the same widths,
so within one cell they have the same number of parameters. The conditioning coordinate
remains part of the specific method. The three controlled posterior FMs must
keep the shared `log(lambda)` conditioning and the same embedding among themselves.

Do not reduce all families to a single training loss. That would destroy the point of
comparing different training methods. In particular:

| Family | Keep |
|---|---|
| VP/FLIPD | uniform native t, negative-noise MSE above |
| VE diffusion | the existing x0-denoising objective, log-uniform sigma, no EDM |
| Native rectified flow | independent Gaussian source, native t and velocity target X−Z |
| Controlled affine FM, direct/posterior | contracts of `affine_flow.py`: log-uniform lambda, shared conditioning, the corresponding target and posterior-bias-equivalent units |
| Brownian bridge control | the existing terminal-data/Lebesgue Gaussian-smoothing contract and its native loss |
| Scale-conditioned NF | conditional Gaussian-smoothed likelihood, native NLL |

The already aligned FM objectives need not be reweighted again. The population
equivalence of posterior log-noise FM and VE remains a useful regression test.
Do not rename VP trigonometric FM to VP diffusion: these are different learning
recipes, even when the Gaussian channel coincides at an aligned lambda.

The main comparison of the full readout is with full FLIPD. Response and fm_to_score from the
same checkpoint are linked additional readouts. First choose lambda by the
primary full, then show the others at the same point: this way we do not
confuse the difference between formulas with an additional scale tuning. If a separately tuned response is needed,
this is explicitly a different selection row, and not yet another independently trained model.

### What to do with NF

In the benchmark, **LIDL** uses MAF and separate density fits for the delta-triplets.
Our conditional RealNVP is not that LIDL implementation. It can be kept in the comparison
as **our scale-conditioned NF interface**, but such a
row must not be called a reproduced LIDL baseline. For the current question we do not add the expensive
family of many independent LIDL fits.

Keep 8 coupling layers, conditioner depth 2, context dimension 128,
log_scale_limit=2 and exact likelihood. Tune only the conditioner width by
parameter count: the nearest multiple of 32 to the MLP size of the given cell, before
training and without looking at metrics. Already computed values:

| D | NF hidden_dim | NF parameters | Difference from MLP |
|---:|---:|---:|---:|
| 30 | 544 | 3 154 288 | −1.4% |
| 256 | 480 | 3 843 968 | +2.3% |
| 784 | 384 | 5 222 912 | −4.3% |
| 1024 | 384 | 6 330 752 | −1.3% |
| 3072 | 448 | 18 636 160 | −3.2% |

For other D, recompute; the permissible gap is ±10%. This is a capacity alignment,
not a claim of equal FLOPs or expressivity. Also record the wall time.

If we nevertheless add a true LIDL reference: MAF, 5 transforms
(4 for original-manifold+padding in the benchmark), `hidden=5` in the official code
means **5D hidden features**, not five neurons. The delta-triplets are
(2^{−(n−1)},2^{−n},2^{−(n+1)}), n=1..7. This is a separate, explicitly counted
training budget; do not embed it silently in a single NF checkpoint.

## 5. Training budget and protection against underfitting

The main unit of the budget is the number of presentations of training examples, not epochs.
With sampling with replacement, all models see the same stream of data indices
and **independent corruption draws** according to their own objective. Repeated
presentations count toward the budget; unique objects are counted separately.

For the full run, the starting recommendation:

```yaml
batch_size: 256
steps: 32000
examples_seen: 8192000
early_stopping: false
validation_interval_steps: 500
model_seed: 0
```

This recommendation requires a short image-space canary before the whole matrix;
do not transfer the speed/quality of D=30 to Arrows or IDR without checking.
32k is an engineering choice of budget, not a recovered benchmark parameter.

VP: AdamW, lr=1e-4, weight_decay=0.01, 500 warmup steps, then cosine decay;
the scheduler is called **every optimizer step**, not once per epoch. No EMA,
dropout, hidden weight averaging, gradient clipping or AMP in the starting
diagnostic config. FP32, TF32 disabled until the derivative sanity check.
For the other families leave their native optimizer/loss recipe from the current YAMLs;
do not compare numerical values of different native losses with each other.

Save both checkpoints: final and best by the target-free train-selection loss.
For a protocol close to the benchmark, primary is best within the same
provided budget. **This is an equal training budget, but not necessarily an
equal number of examples up to the selected weights.** It is mandatory to publish
`examples_seen_total` and `examples_seen_at_selected_checkpoint`. If the requirement
of equality refers literally to the returned weights, use final for
all, with a separate versioned protocol ID; do not mix the two variants in a table.
In the local pilot below, precisely the validation-best variant was checked.

For E1, fixed steps are especially important: 200 epochs on 12 and on 50000 objects are
radically different compute budgets. This is not fixed by a shared batch size.
Fixed examples-seen separates a shortage of unique data from a shortage of updates.

### What to count as sufficient quality before the full launch

**Change by the direct decision of the author, 2026-09-07:** the following list is kept
as a historical recommendation for analyzing training, not as an admission of a model into the
benchmark. Canary v5 records quality at any dimension without blocking the
full matrix: native loss, reconstruction, MAE, NF/Gaussian and trace agreement
are diagnostics. The arbitrary thresholds 10%, 50%, MAE 5, etc. were added
during implementation, and not taken from the upstream benchmark. Low utilization and a high
ETA also do not stop the job. Only correctness and integrity errors
block; a weak result cannot be excluded from the comparison.

Check VP and at least one FM on one analytic coefficient set and
one IDR image set, and NF on the same image set. Do not run a seed sweep.

Look not only at the overall loss:

1. Native held-out loss is finite, has dropped and is not still improving quickly over the
   last part of the budget. If the checkpoint is always the last one — look at the
   slope; this by itself is not yet proof of underfitting.
2. On held-out noisy inputs at several lambda, reconstruct x0. Compare the
   MSE with `Y/a` and the train mean, show clean/noisy/denoised projections or images.
   At moderate noise there should be a noticeable improvement; large lambda may
   honestly approach the mean prediction, since the information is already gone.
3. In a known dimension, look at the **pointwise MAE**, and not only the mean
   LID. A good denoising loss does not automatically control the Jacobian error.
4. For NF, check the held-out NLL by scale bins and relative to a simple
   Gaussian density reference; do not compare native NLL directly with DSM MSE.
5. If there is clear underfitting, one paired retry with a larger budget on the same
   canary. Freeze the new shared budget value before the full test, and do not treat
   only the losing models after looking at the table.

These are learning gates, not a guarantee against reviewer questions and not a theorem
about LID quality. If the chosen family does not pass a gate, record the failed
status and the reason; do not average only the successful cells as a full matrix.

## 6. Scales: remove the artificial sigma=1 boundary

The external coordinate **for all** is lambda in model space. Native conversion:

| Model | Internal coordinate |
|---|---|
| VP | t solves B(t)=log(1+lambda²) |
| VE / log-noise | sigma=lambda |
| Rectified X_t=tX+(1−t)Z | t=1/(1+lambda) |
| Affine FM | the existing inverse schedule(lambda) |
| Brownian gamma=1 | tau=lambda² |
| Conditional NF | epsilon=lambda |

Recommended train support for VE and scale-conditioned FM/NF/bridge:
lambda ∈ [1/256,64]. For VP the full t∈[0,1) already covers this; for native RF
check t_min/t_max and the endpoints. For the bridge with gamma=1 this means
T=4096, tau∈[1/65536,4096], and not the old T=1. It is still the same
Gaussian-smoothing bridge **control**, not a new entropic transport experiment.

This is not training on all positive scales. With our VP schedule
native sigma(t) is less than 1, while lambda=sigma/alpha reaches about 152.167 at
t=1: a large but finite value. The shared interval [1/256,64] corresponds to
VP time of approximately [0.000150338,0.909309]; for rectified flow, native time
[1/65,256/257]. For VE/NF/bridge the boundaries are set explicitly.

Mandatory rule of the full runner: **all actual estimator queries must
lie inside the checkpoint train support**, after the coordinate conversion.
Check not only the YAML before launch, but also the loaded training contract;
every candidate, grid extension and the whole NF OLS stencil pass this check.
Outside the range — an explicit error/unsupported status, without clipping or extrapolation.
If the support is extended, a new training run is needed, not a substitution of metadata.

Falling inside the support does not guarantee good training. With continuous sampling
one needs exposure in a neighborhood of the scale, not a literal repetition of the same
float. Save counts and native validation losses by shared log-lambda bins;
different native sampling laws remain part of the methods. Especially check
small VP time and the edges of the range. Poor quality inside the range is a learning
failure, and not a reason to declare that support of the range proves accuracy.

### Known LID: two pre-fixed protocols

**A. Validation MAE.** A single global scale for a dataset/representation cell
is selected on the optimizer-disjoint `train-selection`. Then test is evaluated.
The checkpoint is shared with protocol B and chosen in advance by the native held-out loss.

For known LID start with lambda=2^{k/2}, k=−12..8: 21 candidates from 1/64 to 16.
Scale selection — the minimum train-selection MAE, tie tolerance 1e-12 and the smaller
lambda on ties. Do not use a raw native-time tie break here.

If the first/last candidate is chosen:

1. Extend specifically the train-selection curve in the corresponding direction with the same
   step, at most up to [1/256,64]. The checkpoint does not change; test is not read.
2. Save every candidate examined and all pointwise predictions.
3. If the optimum is still extreme, record `scale_unresolved`; this is not
   "optimal sigma found". Do not extrapolate beyond the training support and do not
   force the selector to take the neighboring interior point just for the sake of a checkmark.

Extending the evaluation without extending the train support does not repair the old model.
For NF OLS5, the whole pre-specified stencil must also lie inside the train
support. Five likelihood evaluations of a fixed readout are not five
attempts to choose sigma on test. Autograd/OLS5 are linked readouts of one NF.

**B. FLIPD-code Kneedle.** Port specifically the executable function
`lid/utils.py::compute_knee` from FLIPD revision
`05ab170c2c9bcada3f9286c3ef86db31b80925fa`, and not the previous loose
"benchmark-inspired" heuristic. Fix the kneed version at implementation time and
check equivalence on identical input curves. In this source snapshot:

- the function keeps strictly 0.05 < t < 0.5, calls decreasing/convex Kneedle
  with S=1 and returns D if there is no knee;
- despite the docstring, convex_hull is not called inside this function;
- the callback sets the original grid `linspace(0,1,50)`. For the selector it suffices to
  compute its 22 points after the stated filter; the other points do not
  affect the function output. Do not replace this grid with 50 points of the new interval.

For transfer to the families we use the same t_j as a coordinate of the **reference VP**
with beta endpoints 0.1/20, convert them to lambda_j and only then to the native
coordinate of the model. These chosen lambda_j lie inside the shared support.
This is an explicit cross-family transformation, not the application of numerically identical
native time to VE, VP, RF and NF.

We fix a pointwise wrapper: one individual primary LID curve of each
query is fed to the function; the ground-truth LID is added only when computing
the final MAE. For the fields primary is full, for NF the declared main
fixed-likelihood readout. Do not silently replace these curves by the dataset mean:
that is a different, global reference selector. Save lambda_hat(x), the final
estimate and the status. The no-knee fallback D is included in the MAE, and its share is shown
separately; excluding such queries from the table is not allowed. Non-finite input
curves require a separate failed status, not a hidden removal of points.

Limit on the precision of the claim: this is a reproduction of the available function and an explicitly
fixed wrapper, not a recovered historical evaluation script.
The original FLIPD paper describes a 50-scale Kneedle; benchmark Appendix F separately
speaks of test-MAE for known LID and a modification by the maximum of the mean curve
for unknown LID. Do not call these three things one "exact benchmark setup".
The previous modified reference selector remains only in E1/E5 below.

### What can be done post-hoc

There is no need to train a separate model for A and B. First we fix the checkpoint,
readout, grid, preprocessing, trace draws and both selector recipes. Then
we save pointwise curves with query IDs and physical scales. A uses
selection labels; B uses individual query curves without labels. Test targets
do not take part in choosing the parameters of B or in comparing its variants.

If the required arrays are already saved, both results are computed post-hoc
without the model. If only the mean curve or only one selected
test scale was saved, additional model/derivative evaluations are needed, but not retraining.
One can save the union of grids with identifiers of which part is needed by A/B;
Kneedle is passed only its original sub-grid. Do not choose the best selector
after test: we publish both pre-declared columns, including failures.

The pilot of Section 8 saved selection curves and test at only one selected
scale. Its new Kneedle results cannot be obtained from the current JSON alone;
a re-evaluation of the saved checkpoints will be needed. It was not run here.

### Unknown LID: E1/E5 — a separate problem

One must not choose lambda by minimizing the E1/E5 test score or the expected ADI difference.
The benchmark here uses a modified Kneedle, the current runner uses global
reference stability. They are not equivalent. After the grid extension the latter
is especially dangerous: a near-zero estimate at the prior also looks very stable.
Do not carry the old `select_stable_scale` over to [1/256,64] without changes.

For the next run the recommended reference selector is a benchmark-inspired
Kneedle with pre-fixed settings: `curve=convex`,
`direction=decreasing`, `S=1`, `online=False`, interpolation `interp1d`.
On the reference train-selection, average the full LID, discard the part before the global
maximum of the mean curve, and look for the first remaining knee. For all families
use the **shared VP-time coordinate** t_VP(lambda) with beta endpoints 0.1/20,
and not their incomparable native times. For this reference pass use
50 uniform t between t_VP(1/256) and t_VP(64), converted back to lambda;
the same candidates and probe draws for the families. This way we do not declare selection by
log(lambda) to be an exact repetition of the upstream Kneedle over t.

No knee, the knee is at the edge, or the remaining segment is too short — an explicit
`selection_failed`, without replacement by the prior plateau or supervised ADI tuning.
This is a practical heuristic; its suitability for FM/NF still has to be verified on the
reference canary; do not present it as a new proven automatic method.

For E1 choose lambda **once on the step1 reference**, then reuse
the same physical lambda for all sample sizes. For E5 — once on the correct
reference of each transformation family, then the same lambda for the variants.
Do not choose different times so that the paired delta comes out nice.
Describe this reference selector separately from the supervised known-LID selection.

## 7. Trace, checks and artifacts

In the small-D canary — exact trace. For image-space start with 16 Rademacher probes,
shared across the compared readouts and scales. Before the full test, on a small
train-selection subset compare 16/64 and, where feasible, exact. If the discrepancy is
comparable to the differences between methods, increase the number of probes for the whole paired
comparison of this cell. FP64 accumulation of the formula does not fix an inaccurate FP32
Jacobian: on a small subset also check the precision of the differentiation itself.

Keep the existing boundaries from `docs/ARCHITECTURE.md`: data → preprocessing
→ model primitives → `models.readouts` → metrics → sealed artifacts. All
settings only through Hydra/YAML. Do not add private credentials to configs.

The new campaign version must have a separate ID, VP family and output root.
Do not weaken the checks of the old allowlists, do not relabel the old
checkpoint as a new VP and do not reuse the old cache under a similar name.
For a long cluster run keep the existing atomic progress/resume:
optimizer, scheduler/global step, RNG, sampler state, counters, best state.
A resumed-vs-uninterrupted test is mandatory after the move from epochs to steps.

Each cell needs: the resolved config and overrides, source hashes, raw data and
preprocessing identities, split indices, parameter count, examples/steps up to
best/final, native loss history, quality diagnostics, the full selection curve,
the frozen choice, test pointwise predictions and targets, trace metadata, gate statuses
and output hashes. Do not use test curves for supervised tuning.
For the pre-fixed pointwise Kneedle, save the query curves without
giving the selector access to test targets; target-free inference is not test-MAE
tuning. Save separate protocol IDs and cost for both variants.
Recompute the shared tables from the pointwise arrays, keeping coefficient,
IDR, Arrows, sample-size and transformations separate. E1/E5 are not an MAE to a known LID.

## 8. Local check and commands

The pilot uses 32768 source-train objects, of which 1024 are optimizer-disjoint
train-selection, and 1024 each of validation/test. D=30. The Gaussian control has
exact dimension 3; Crescent Moon is a regenerated coefficient geometry from the
verified pinned generator, effective LID 3. None of the sets here
replaces the canonical benchmark archive.

```bash
uv run python -m experiments.vp_baseline_pilot --cfg job
uv run python -m experiments.vp_baseline_pilot \
  dataset=rank3_gaussian_control device=cuda:0
uv run python -m experiments.vp_baseline_pilot \
  dataset=e7_crescent_moon_radius3.0 device=cuda:0

# One budget diagnostic, not a seed sweep. A new output root is mandatory.
uv run python -m experiments.vp_baseline_pilot \
  dataset=rank3_gaussian_control device=cuda:0 \
  training.steps=32000 output_root=artifacts/vp_baseline_budget_check

uv run pytest tests/unit/test_vp_baseline.py \
  tests/integration/test_vp_baseline_pilot.py
```

Rerunning into an existing output directory is rejected. This short
pilot does not support resume and is not a replacement for the cluster runner.
Local logging is file-based, without Comet. Production logging/resume is taken from the
existing pipeline, and the simplified pilot trainer is not copied wholesale.

Measured results for 8000 steps × 256 = 2048000 presentations:

| Set, d=3 | Native held-out loss: initial → best | Selected lambda | Test LID MAE | Mean test LID |
|---|---:|---:|---:|---:|
| Gaussian control | 30.757 → 1.744 | 0.5 | 0.3952 | 2.6048 |
| Crescent Moon | 30.794 → 1.494 | 0.7071 | 0.3158 | 2.9063 |

Both selections are interior, finite fraction=1. At lambda=0.5 the reconstruction MSE
relative to the noisy-input reference is 0.0977 and 0.0808 respectively.
Training each model took about 50 seconds on one A100 80GB, about 56
seconds including evaluation; this is a measurement for D=30, not an ETA for the whole campaign.

With 32000 steps × 256 = 8192000 presentations, same architecture and seed:

| Set, d=3 | Best native loss | Selected lambda | Test LID MAE | Mean test LID |
|---|---:|---:|---:|---:|
| Gaussian control | 1.5486 | 0.1768 | 0.1645 | 2.8434 |
| Crescent Moon | 1.2064 | 0.7071 | 0.2765 | 2.8512 |

Both selections are again interior; all predictions are finite. Training took about
215–218 seconds per model. The best checkpoints were selected at 31000 and 30000 steps,
that is, after 7936000 and 7680000 presentations, not after the full budget.

The conclusion is modest but useful: the VP code works, and increasing the training budget
helped the Gaussian LID more than is visible from the overall denoising MSE. A residual
bias remains; a successful reconstruction does not prove the accuracy of the derivatives.
The selection curves show dips and rises, not a broad flat plateau at d=3.
Therefore the interior MAE optimum cannot automatically be called a reliably found
plateau: it is confirmed here by the supervised holdout, but not by a label-free selector.
This is an **exploratory budget check** on the same pilot datasets, not four
independent confirmations. The horizon of the cosine schedule also changed, so
the whole effect cannot be attributed solely to the number of steps at a fixed LR
trajectory. Images, NF, FM and E1/E5 were not trained in this pilot.

![Curves on train-selection: same backbone, two budgets](results/vp_pilot_curves.png)

The plot shows train-selection, not test curves; the top row is zoomed in
around d=3. The full mean/MAE curves and pointwise arrays are in the run artifacts.
[Machine-readable result](results/vp_pilot_20260905.json) contains the producing
source hashes, full settings and measured summaries. The hashes of all
outputs, the splits, preprocessing, lambda selection and MAE from the source predictions were checked.
After removing the dependence on the old local sampler, the bitwise match of the
newly obtained input arrays was additionally checked.

Repeat check of the artifacts (when the four local run directories are available):

```bash
uv sync --frozen --extra train --extra upstream --group dev
uv run python -m experiments.vp_pilot_audit
```

The extra `upstream` is needed here for matplotlib when building the PNG. The VP pilot itself
does not import the upstream training code and works with the extra `train`.

The first code check in the original working tree — **455 passed**; lint and formatting
of the seven new Python files also passed. The tests include a CPU training smoke,
analytic VP/readout checks and Hydra YAML discovery through the CLI.
The first wheel build failed because of the local uv cache (`Invalid cross-device link`);
a rerun of the full suite with a separate `UV_CACHE_DIR` passed. This is a check of the implementation,
and not evidence of convergence of the image-space models that have not yet been run.

Before publication, a clean working copy of the base commit was separately checked
with only the twelve files of this handoff: **438 passed**. The difference in the number
of tests is due to excluding unrelated local changes, and not to
skipping tests; imports were confirmed from the clean copy, lint/format passed.

We pass to Git the code, YAML, this document, a small JSON report and the PNG.
Large training artifacts/checkpoints stay in the ignored `artifacts/`;
a colleague can repeat the pilot with the commands given.

## 9. Status of the v2 production implementation

As of 7 September 2026 the code fixes the following separate pipeline:

1. The matrix contains 11 physical variants and 39 cells per variant:
   35 canonical and 4 generated E3/E4, 429 independent trainings in total.
2. All vector-field families use the bottleneck
   `[1024, 512, 256, 256, 128, 128]`; the width of the conditional RealNVP is chosen
   deterministically by ambient dimension with a 10% tolerance in parameter count.
3. At the author's request after task 9138, the budget was increased from 32000 to 128000
   optimizer steps at batch 256 without early stopping (32768000 presentations).
   The checkpoint with the minimum native loss on the held-out train-selection is evaluated.
   Canary v5 saves `convergence_status`, tail improvement and the threshold;
   the absence of a plateau by itself no longer blocks the result. The budget is finite:
   `still_improving_at_budget` cannot be called proven convergence. This is a new
   protocol and a new campaign identity; the old 32000-step pilot/canary timings
   are not used as evidence for the new training.
   VP uses AdamW, `lr=1e-4`, `weight_decay=0.01`, a 500-step warmup and
   cosine decay; the other families keep their declared native loss and
   use `lr=2e-4`, `weight_decay=1e-6`.
4. The support of the physical lambda is shared: `[1/256, 64]`. For NF the training epsilon
   is extended by exactly `exp(±0.1)`, so that the five-point OLS5 stencil stays
   inside the support even at the extreme evaluation points; this does not extend the range
   of scale selection.
5. Known-LID keeps the supervised held-out-train selector and the exact port of
   the pointwise FLIPD Kneedle with an ambient-dimension fallback. E1/E5 use
   the target-free reference-mean Kneedle; the absence of an interior knee seals
   `selection_failed` without a surrogate scale and without invented metrics.
6. One 8-H100 cell-DAG launches 24 independent logical workers: three
   independent trainings with a scientific batch of 256 on each physical H100.
   This is multiplexing of different cells, not an increase of the batch of an individual model and not
   a change of the batch of an individual model. Before the remaining cells,
   data gate and 24 full-size production canary cells are mandatory: eight quality cells
   (VP, VE, one posterior FM and NF at D=30 and Arrows D=3072) plus 16 real
   companion cells at D=30/256/784/1024. All 24 are included in the 429 and are directly
   reused by the full DAG; after the canary PASS, 405 trainings remain.
7. For FM cells with ambient dimension at most 64, the exact trace and the
   empirical oracle are kept. For D=256/784/1024/3072 a separately named
   Hutchinson-16/64 prefix-stability diagnostic without claiming exact/oracle.
   In canary v5, the LID accuracy and the H16/H64 stability at any dimension are not
   a condition for admitting a model into the comparative benchmark: they are necessarily
   saved as `diagnostic_only`, including D=30 coefficients with exact
   divergence. Non-finite values and violations
   violations still stop the run; high-D boundary/no-knee
   are saved as negative selector outcomes, and do not filter the model.
8. Evaluation is performed and the checkpoint is deleted inside each cell before the seal.
   In the full DAG, the stable incomplete directory and the progress checkpoint provide
   deterministic resume. The canary is deliberately stricter: while the PASS report is absent,
   the presence of any of the 24 final/incomplete cells requires a new task-specific root.
   Otherwise reuse could falsely understate the wall time and distort the GPU telemetry. After the
   PASS report the full DAG validates the identities and artifacts of all 24 cells and
   reuses them. Comet is disabled for v2 by default.

The first two operational attempts produced no scientific rows. Task 9093 stopped at
Hydra composition before training. Task 9098 launched eight quality trainings, but the
canary incorrectly interpreted the output of the VE `x0`-denoiser as a score and applied the
score-to-denoiser transformation again. When the predicted
`x0` is used directly, the same checkpoint passes the reconstruction gate; the fix is pinned by a
unit test. No cell of task 9098 was sealed, so its partial outputs
are not reused. At the same time, the measured mean utilization for the three
completed D=30 trainings was only about 31--34%, which motivated the
pre-fixed 3-lane cell multiplexing without changing the batch of an individual
model. These measurements are an engineering diagnostic, not a benchmark result.

The third attempt, task 9113, brought up all 24 canary workers, but also did not pass the
canary and did not launch the full DAG. After 12 final and 12 incomplete cell directories,
the reference grid gave an upper point computed through the VP roundtrip equal to
`64.00000000000001`; the strict affine-FM checkpoint rejected it as lying outside the
declared support `[1/256, 64]`. The same floating-point error arose in
the adaptive extension of the supervised grid on both boundaries. The fix
canonicalizes only the values created by the runner that deviated by at most
four adjacent representable numbers, to the exact endpoints before prediction and
saving provenance. A farther excursion, a non-canonical saved grid,
duplicates and an order violation are still rejected. The range, the number of points,
the selector and the training budget are unchanged. The root of task 9113 is not reused:
the fixed commit requires a new identity and a new task-specific root.

The fourth attempt, task 9131, confirmed the boundary fix and launched all 24
production canary workers with a measured H100 load of about 99%. It stopped
after the full VP/Arrows training: the native loss decreased from 3838.417 to 513.001,
and the reconstruction ratio was 0.37419, but the primary LID readout gave a
train-selection MAE of 21.9776 and a canary-subset MAE of 23.4259 at the interior
`lambda=5.656854`. This is a real negative result of the declared VP readout,
and not a reason to remove the model from the comparison matrix. The universal hard gate
`MAE <= 5`, applied to D=3072, created a survivor bias: the canary started
to select only well-performing methods instead of checking the executability and
integrity of the benchmark.

A separate audit of task 9131 also found an implementation defect in the trace evidence.
Two independent calls with the same seed and shapes `(B,16,D)` and `(B,64,D)`
did not form a shared per-sample prefix for batch larger than one, although the report
claimed the opposite. Canary v3 generates the Rademacher bank in probe-major order,
so that H16 matches bitwise the first 16 probes of H64 for each object.
The trace assessment is now performed at the scale chosen by the production
supervised protocol, and not at a separate oracle optimum of the diagnostic grid.
The canary explicitly requires a single inference minibatch for the H16/H64 prefix and the report
checks the numerical thresholds, the finiteness of the high-D discrepancy and the equality of
`summary.selected_scale = production_selected_lambda = trace.lambda`.
The thresholds were not raised post hoc; task 9131 and its root are not reused.

This is a description of the implementation, not a claim of a successful full result.
Scientific numbers become admissible only after the canary PASS, completion of all
429 trainings and strict validation of the campaign manifest, input inventory, aggregates
and the single CSV table. The old v1 result remains a separate immutable
campaign.

### Operational order of a single production run

The launch is done from a clean checkout of the pinned commit. First, in the same
task-specific root, the input inventory and reproducible identities are prepared:

```bash
export LID_V2_JOB_ROOT=/absolute/task-specific/root
export LID_V2_CANARY_OUTPUT_ROOT="${LID_V2_JOB_ROOT}/campaign"
export PYTHONDONTWRITEBYTECODE=1
python - <<'PY'
import os
from pathlib import Path
from experiments.global_parallel_v2 import prepare_global_v2_campaign

prepared = prepare_global_v2_campaign(
    root=Path.cwd(), output_root=Path(os.environ["LID_V2_CANARY_OUTPUT_ROOT"])
)
for name in (
    "campaign_identity", "config_sha", "input_inventory_sha", "source_sha"
):
    print(name, getattr(prepared, name))
print("campaign_root", prepared.campaign_root)
PY
```

Then the Arrows bundle is created by a separate CPU preflight:

```bash
python -m experiments.v2_canary --data-gate-only \
  --output-dir "${LID_V2_JOB_ROOT}/arrows_data_gate"
```

One must open the generated `arrows_contact_sheet.png`, check that it is
indeed the canonical Arrows split and the expected preprocessing, and only
after the human check sign the gate:

```bash
python -m experiments.v2_canary \
  --approve-arrows-gate "${LID_V2_JOB_ROOT}/arrows_data_gate/arrows_gate.json" \
  --reviewer <reviewer-id> --reviewed-at <UTC-ISO-8601>
```

The command returns the exact path of `arrows_gate_reviewed.json`; it is this file,
and not the unsigned `arrows_gate.json`, that is passed to the launcher.

Before the job, the exact values of `LID_V2_EXPECTED_COMMIT`,
`LID_V2_EXPECTED_GIT_TREE_SHA256`, `LID_V2_EXPECTED_ARCHIVE_SHA256`,
`LID_V2_EXPECTED_CAMPAIGN_IDENTITY`,
`LID_V2_EXPECTED_CAMPAIGN_CONFIG_SHA256`,
`LID_V2_EXPECTED_INPUT_INVENTORY_SHA256`,
`LID_V2_EXPECTED_DECLARED_SOURCE_SHA256` and the path
`LID_V2_ARROWS_REVIEWED_GATE` are fixed. After that a single CloudBot job executes only:

```bash
bash scripts/run_v2_full_job.sh
```

The launcher first runs `experiments.v2_canary`, and starts the full DAG only after a
valid `canary_report.json`. The submit must not be repeated on an ambiguous
CloudBot response: first the task list and the exact task id are checked.

## Sources and limits of reproduction

Exception for diagnostic-only maintenance after task 9201: the variable
`LID_V2_RESUME_FROM` points to its full campaign root. The same launcher
checks the unchanged source-input/config bindings, copies exactly the 147 fully
verified sealed cells together with the original canary evidence, repeats the
diagnostic on the saved failed-cell checkpoint and checks the 24 GPU workers.
Then the remaining part of the single 429-cell DAG is executed. The old root is not
changed. In `state/resume_lineage.json` and the final `campaign.json`
the difference between the original and the new source SHA is saved; this is not a general bypass for
reuse after changes to models, data or the scientific protocol. The final
CSV/aggregate remain single for the whole matrix, without separate FM/NF follow-ups.

Task 9326 passed the GPU replay of the original failed checkpoint, but terminated before
training because of a race in the preflight: a worker that had already reported with exit 0 was erroneously
considered failed during a pause in the report queue. The maintenance includes a fix of
this coordination: up to 300 seconds for all 24 exact reports, immediate failure on
nonzero exit, and the previous failure on a missing or incorrectly linked report.
The check of the worker pool is not weakened: unlike one-shot probe workers,
the training workers must stay alive until the coordinator's shutdown command.

- [Benchmark, Appendix F and Sections 3.7–3.9](https://proceedings.iclr.cc/paper_files/paper/2026/file/286888e6329c0af52777830ce2af00a5-Paper-Conference.pdf).
- [Data repository LID-Benchmarks](https://github.com/DominikFilipiak/LID-Benchmarks),
  pinned revision `2dcb8e41015f53413ff1ddd049bb006c81a5df52`.
- The available [FLIPD repository](https://github.com/layer6ai-labs/flipd), inspected
  revision `05ab170c2c9bcada3f9286c3ef86db31b80925fa`: `models/diffusions/networks.py`,
  `models/diffusions/sdes/sdes.py`, `models/diffusions/training/lightning_diffusion.py`,
  `conf/dgm/architecture/vpsde_mlp_unet.yaml`, training/image transforms configs.
  This is not the unidentified August 12, 2024 benchmark fork.
- [Official LIDL](https://github.com/opium-sh/lidl),
  `likelihood_estimators.py`, `run_experiments.py`.
- [Original FLIPD paper, Section 4.1](https://arxiv.org/html/2406.03537v2#S4.SS1)
  and [the verified compute_knee function](https://github.com/layer6ai-labs/flipd/blob/05ab170c2c9bcada3f9286c3ef86db31b80925fa/lid/utils.py).
- [Kneedle implementation](https://github.com/arvkevi/kneed).

Unknown historical overrides are not a blocker for a new honest
comparison. But the reduced network, our shared preprocessing, the shared training budget
and our held-out selection must be called by their own names in the appendix.
