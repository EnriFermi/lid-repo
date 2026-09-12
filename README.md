# LID estimation experiments

A reproducible experimental pipeline for the paper **Endpoint Channels Reveal
Local Dimension: Diffusions, Flow Matching, Bridges, and Calibrated Normalizing
Flows** and the benchmark suite **Why We Need New Benchmarks for Local Intrinsic Dimension
Estimation** (ICLR 2026).

## General protocol of the new comparison

To re-compare all methods, use
[the common run](configs/fair_comparison/README.md):
`python -m experiments.fair_campaign`. The architecture is chosen by the data
data. Protocol v13 includes 11 active methods and 39 representations (429 cells).
PFGM++ is temporarily excluded from the run and tables; its code and kernel are kept.
The ten field methods use U-Net width8 on images and a point residual
width512 on coefficients, without spatial Fourier features. Native
inputs, targets and losses are described in [the method formulations](docs/native_methods.md).
The NF remains a single invertible model with scalar log(σ)-conditioning and no frequencies;
its capacity is matched to the fields, and the image NF uses two conditioners of width5.
The general training and selection rules, 29 model λ values and Kneedle over log(λ)
are pinned in `configs/fair_comparison/protocol.yaml`. Old repair runs
and historical tables are not mixed with the results of this protocol.

## Running via Hydra

The configurations of the historical campaigns below are YAML and are composed by Hydra. TOML remains
only where it is the format of Python tooling (`pyproject.toml` and `uv.lock`), and not an
experiment configuration.

```bash
uv sync --frozen --group dev
uv run pytest

# Quick population/oracle smoke test over all readout families
uv run lid-estimation

# Verify and safely unpack the exact archive
uv run lid-benchmarks-data verify --archive data/benchmarks.zip
uv run lid-benchmarks-data extract \
  --archive data/benchmarks.zip \
  --destination data/lid_benchmarks_exact

# Three independent learned models on E8 Gaussian/Spaghetti/Sphere in one
# Comet experiment per family; the SDK reads the credential from the private config.
uv run python -m experiments.pilot pilot_model=diffusion
uv run python -m experiments.pilot pilot_model=rectified_flow

# Population/oracle matrix on all paper data
uv run lid-estimation experiment=paper_oracle_matrix

# Learned jobs over all model interfaces and three seeds. Each real model
# config must pin a YAML artifact registry: a separate checkpoint and
# resolved training config for each dataset × representation cell. The templates
# are fail-closed, and this command is not a ready-made paper table without registries/bundles.
uv run lid-estimation -m experiment=paper_learned_matrix \
  models=diffusion,affine_fm,rectified_flow,schrodinger_bridge,scale_conditioned_nf,calibrated_nf,calibrated_cnf \
  models.seed=0,1,2

# Ordinary Hydra overrides and multirun
uv run lid-estimation datasets.seed=7 runtime.limits.reference=1024
uv run lid-estimation -m datasets.seed=1,2,3

# Explicit scalar-affine preprocessing; identity is used by default
uv run lid-estimation preprocessing=scalar_affine \
  preprocessing.scale=0.5 preprocessing.offset=-1.0
```

## GPU pilot: four trainable model families

The first trainable pilot is pinned to three full-data representations:
`e8_gaussian4_pca`, `e8_spaghetti_pca`, `e8_sphere4_pca`. A single run of a family
sequentially trains three independent checkpoints. The original train set is
deterministically split into an optimizer-fit part and a disjoint train-selection
holdout. After training, the scale/time is selected by the minimum train-selection
MAE; the index is frozen before the first access to benchmark validation/test.
The full train-selection curve is saved, while validation and test are computed exactly
once at the frozen point. The split indices, pointwise
predictions, targets, metrics, training history and a sealed manifest are also saved.

```bash
# Local check of the Hydra config without a GPU
python -m experiments.pilot --cfg job pilot_model=diffusion
python -m experiments.pilot --cfg job pilot_model=rectified_flow
python -m experiments.pilot --cfg job pilot_model=scale_conditioned_nf
python -m experiments.pilot --cfg job pilot_model=schrodinger_bridge

# Secret-free dry run of four scheduler payloads
python -m experiments.cluster_submit \
  --config configs/cluster/shared_a100.yaml

# Real submission from the server in the block-diff environment
python -m experiments.cluster_submit \
  --config configs/cluster/shared_a100.yaml --submit

# Submit only the rectified-flow job (for example, for a safe resubmit)
python -m experiments.cluster_submit \
  --config configs/cluster/shared_a100.yaml \
  --family rectified_flow --submit
```

By default the launcher fail-closed pins exactly four jobs with one GPU each (or one
explicitly selected via `--family`), `queue_name=shared`,
`priority_class=shared-medium` and the literal job description
`echimbulatov | ent-block-diffusion-eval #ID0137 #rnd`. This is an immutable
scheduler-only identifier, and not the name of a Comet experiment. Comet uses the project
`lid-generalization` in the workspace `dont4rootme` and creates fully descriptive
names:
`lid-generalization-e8-suite-diffusion-train-mae-scale-selection-seed-0` and
`lid-generalization-e8-suite-rectified-flow-matching-train-mae-time-selection-seed-0`,
`lid-generalization-e8-suite-scale-conditioned-normalizing-flow-train-mae-scale-selection-seed-0`
and
`lid-generalization-e8-suite-brownian-schrodinger-bridge-train-mae-time-selection-seed-0`.
The source of these names
is the corresponding Hydra YAML in `configs/pilot_model/`; the resolved config, summary
and manifest pin the same name. Training and validation series are separated by
dataset. The API key is read by the Comet SDK itself from
the mode-0600 `/home/jovyan/.comet.config`, selected by the public variable
`COMET_CONFIG`; the credential does not end up in Hydra YAML, the scheduler payload, the dry run
or the manifests.

Each run gets a directory of the form
`artifacts/hydra/<experiment>/<date>/<time-with-microseconds>/`. Hydra saves
in it the fully
resolved `config.yaml`, `overrides.yaml`, `hydra.yaml` and the log; the verifiable
prediction/manifest artifacts lie next to them in `results/`.

The standalone pilot saves a separate checkpoint for each of the three datasets,
the full pointwise train-selection curve, single-scale validation/test predictions
and targets, training history/config, and per-dataset and macro metrics. The root
`resolved_config.yaml`, `summary.json`, `artifact_registry.yaml` and
`manifest.json` hash the full output; the first three of these final files are also
are attached to Comet. The scale/time is selected only by LID targets
of the deterministic train-selection holdout. When MAE is equal, the tie-break goes to
the smaller `sigma` for diffusion and to the endpoint `t -> 1` for rectified flow.
Validation and test targets do not participate in the selection.

## A single scheduler job for the global campaign

The full Hydra campaign runs **10 trainable configs × 39 cells = 390
trainings** in one process on one A100. Of the 39 cells, 35 belong to the exact
canonical archive (E1, E2, E5–E8), and four to the explicitly separated generated
extension E3/E4. The ten models comprise diffusion, legacy rectified FM,
scale-conditioned NF, the Brownian Schrödinger bridge and six direct/posterior
affine-FM variants. Calibrated NF/CNF are excluded: there is no trainer contract for them;
the population oracle is also excluded, because it is not a trainable model.

Before submit, the generated extension must be materialized once and strictly
verified (the commands are idempotent and never fine-tune PCA further):

```bash
uv run python -m datasets.generated_e3_e4 \
  --pca data/lid_benchmarks_exact/benchmarks/pca.joblib \
  --output data/generated_benchmarks

uv run python -m datasets.generated_e3_e4 \
  --pca data/lid_benchmarks_exact/benchmarks/pca.joblib \
  --output data/generated_benchmarks --validate-only
```

Before Comet/GPU, the runner re-verifies the exact ZIP and the unpacked tree,
the generated manifest/seal/PCA/upstream revision, and then hashes the inputs of all 39
cells. Inside the job, models and suites run strictly sequentially. Each cell has a
stable identity directory, an atomic final publish and an epoch-progress checkpoint;
re-running the command reuses valid cells and continues an interrupted cell, but
fails on corrupted or changed evidence. This is one scheduler job, but
exactly 10 separate, model-specific Comet experiments with a durable local
spool/replay for transient network failures.

The estimate of pure compute is roughly 50–90 GPU-hours; for queue planning,
validation and diagnostics a reasonable conservative budget is 100–140 hours. The scheduler
does not set a walltime/retry, so resumability is part of the mandatory
contract, and not an optimization.

```bash
# By default only a secret-free plan of exactly one Job
python -m experiments.global_cluster_submit \
  --config configs/cluster/shared_a100_global.yaml

# The only command that permits real submission
python -m experiments.global_cluster_submit \
  --config configs/cluster/shared_a100_global.yaml --submit
```

The global launcher keeps the same fair-use parameters as the pilot:
`queue_name=shared`, `priority_class=shared-medium`, `region=A100-MT`,
`instance_type=a100.1gpu` and the literal scheduler description
`echimbulatov | ent-block-diffusion-eval #ID0137 #rnd`. Model and dataset
identities are absent from the scheduler metadata. The only safe source command
selects the Hydra group `campaign=all_suites_all_models`; the separate descriptive
Comet experiment names belong to the campaign config, and not to the scheduler payload.
The credential is still read only by the Comet SDK from the mode-0600
`/home/jovyan/.comet.config`; the dry run and the payload do not contain the API key.
After the full pass, `aggregate.json` and `unified_results.csv` are recomputed
from the sealed pointwise arrays. The CSV contains model/suite/dataset/representation,
split/readout, the train-selected coordinate and known-LID, E1 stability, and E5 paired
delta metrics; its SHA is pinned in the final manifest and the upload intent is delivered
to all ten Comet experiments.

## Structure

```text
configs/
  config.yaml                 Hydra defaults and run/sweep directories
  experiment/                 experiment matrices
  datasets/                   dataset choice + immutable registries
  preprocessing/              source-space -> model-space transform
  models/                     model/backend choice
  runtime/                    local/cluster limits
  pilot_model/                production pilot family/training groups
models/                       readouts, field contracts, model adapters
experiments/                  Hydra runner, metrics, aggregation, manifests
datasets/                     dataset loader, synthetic fixtures, archives
utils/                        shared provenance and integrity helpers
lid_benchmarks/               extensible benchmark code at the root
paper/{eng,ru}/               private LaTeX versions of the paper (excluded from Git)
docs/                         protocol, model matrix, upstream audit
tests/                        unit, oracle, data-contract, Hydra integration
```

`lid_benchmarks/` is imported from the official GitHub commit
`2dcb8e41015f53413ff1ddd049bb006c81a5df52` as an ordinary directory: new
benchmarks can be added to the main repository without a separate submodule
workflow. The hashes of the original upstream files are pinned in
`lid_benchmarks/UPSTREAM.yaml`; additional files are allowed, and a silent
modification of the originals is detected by tests.

The upstream generator is not imported into the main Python process: its absolute
`generators.*` imports are run by the adapter in a separate frozen subprocess with
`cwd=lid_benchmarks`. Locally generated (not paper-parity) fallback:

```bash
uv run lid-benchmarks-generate
```

This is a data-preparation utility with fixed provenance semantics, and not a second
way to configure an experiment: all experiment runs still go only
through Hydra/YAML.

Upstream has no `LICENSE` at the pinned commit. For internal work the code was
imported at an explicit request, but before public distribution one must
obtain the authors' permission or a license.

## What is validated

The pipeline separates two levels of evidence:

1. `empirical_gaussian_channel_oracle` checks population identities for the
   Gaussian diffusion, affine/rectified flow matching, Brownian Schrödinger
   bridge and the two admissible normalizing-flow endpoint interfaces;
2. a learned model exports a standard safe bundle of primitives
   (`score`, `velocity`, `divergence`, checkpoint/config/dataset/query hashes,
   model seed and trace metadata), after which an independent readout computes LID and
   metrics.

The learned model config pins the SHA of a separate YAML artifact registry. The registry
covers exactly the requested matrix and, for each dataset × representation cell,
specifies relative paths and the SHA of the checkpoint/resolved training YAML, as well as the
full training-dataset and preprocessing identities. The runner re-hashes all
these files before writing the result.

Preprocessing is a separate Hydra group, and not hidden code in the model adapter.
`identity` numerically preserves the selected rows; `scalar_affine` requires a finite
nonzero scale and a finite offset. The manifest ties together the canonical transform SHA,
the raw/model-space hashes and the full training-dataset hash. All `physical_scales` and
scale selection are defined in model space.

The oracle result is always labeled as
`population_empirical_channel_not_trained_model`. It is not a replacement for neural runs:
the current version of the paper does not specify a single mandatory architecture and
optimizer. The pilot therefore explicitly versions the chosen reference architecture and
optimizer in Hydra YAML and does not present them as the paper's "official implementation".
The general learned run still fails before creating any output if the SHA or bundle
of at least one matrix cell is missing.

## Data

For paper-parity, the password-protected archive published by the authors is used,
`benchmarks.zip`, and not regeneration: upstream explicitly warns that the
generator may produce different data. The archive weighs `4,685,463,657` bytes and requires
about `6.9 GB` after unpacking. The canonical archive and the locally generated fallback
have different provenance identities and are never aggregated together.

The exact archive is pinned by SHA-256
`ce0d153a1a78a3a752b29ec2e60167134b6b20c3249db2fe92f9fc1b8b8a9181`.
The runner re-verifies the archive, the full unpacked tree and the pinned upstream
source before reading the first dataset cell.

The registry is located in
`configs/datasets/registry/paper_benchmarks.yaml`. It checks all 28 directories,
split sizes, shapes, finite numeric arrays, known LID and transformation deltas.
Known upstream defects are handled explicitly, not by hidden data edits.
Canonical Spaghetti is checked against the raw split contract `20/20/1`, Funnel against
`1/1/2`, Crescent Moon against `2/2/3`; then the theoretical effective LID `1`, `2`
and `3`, respectively, are set only in memory for all splits. Each
per-split correction is saved in the input provenance/manifest, and the exact archive
is never modified.

For E8 Sphere, the exact artifact and the official generator in fact use
six active coordinates, that is, $S^5$ and LID `5`, with radii
`3, 1, 1/3, 1/9`. The paper text describes $S^4$, LID `4` and radii
`1, 1/3, 1/9, 1/27`. The global campaign honestly follows the unmodified artifact with
target `5` and records the full construction discrepancy in provenance;
the paper-spec variant would require a separate generated dataset identity.

Details: `docs/ARCHITECTURE.md`, `docs/EXPERIMENT_PROTOCOL.md`,
`docs/MODEL_MATRIX.md`, `docs/LEARNED_BUNDLES.md`,
`docs/UPSTREAM_AUDIT.md`.
