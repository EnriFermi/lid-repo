# Learned model bundle contract

## Why this is a separate backend

The paper specifies the endpoint readout interfaces, but does not fix a neural architecture,
optimizer, preprocessing policy or checkpoint. The repository therefore does not attribute
a nonexistent reference implementation to the authors. Any training stack can
participate in the benchmark only if it exports the same strict contract;
oracle and learned results have different `evidence_level`.

## Hydra model groups

In `configs/models/` there are seven families:

| Hydra config | Family | Readouts |
|---|---|---|
| `diffusion` | Gaussian diffusion | `diffusion_flipd_full` |
| `affine_fm` | independent affine FM | response, full |
| `rectified_flow` | rectified-flow specialization | response, full |
| `schrodinger_bridge` | Brownian SB / current-score | forward response/full, current full |
| `scale_conditioned_nf` | fixed-point scale-conditioned NF | fixed density |
| `calibrated_nf` | calibrated singular NF | native scale velocity |
| `calibrated_cnf` | calibrated singular CNF | native time velocity |

`artifact_registry` and `artifact_registry_sha256` are intentionally `null` in
the templates. The first points to a Hydra/YAML registry, the second pins its exact
lowercase SHA-256. The registry must cover exactly all requested
dataset × representation cells — with no gaps and no extra entries.

```yaml
schema_version: 1
artifacts:
  e8_gaussian4_pca/dataset:
    checkpoint_path: e8_gaussian4_pca/model.ckpt
    checkpoint_sha256: <64 hex>
    training_config_path: e8_gaussian4_pca/training.yaml
    training_config_sha256: <64 hex>
    training_dataset_sha256: <64 hex>
    preprocessing_sha256: <64 hex>
```

Artifact paths are always relative to the registry directory. The runner actually hashes the
registry, checkpoint and training config; absolute display paths do not enter the
scientific input SHA. A single global checkpoint for the paper matrix is forbidden:
each cell gets its own record.

## Layout

For model `M`, seed `S`, dataset `D`, representation `R` and scale index `K`:

```text
<bundle_root>/
  M/
    seed-S/
      D/
        R/
          scale-KKK/
            validation.npz
            validation.json
            test.npz
            test.json
```

The NPZ stores only numeric arrays and is loaded with `allow_pickle=False`. The JSON is
not an experiment config but immutable output metadata: formula scalars and provenance.
It must contain the schema version, model/family/seed, the checkpoint and training
config SHA, full training-dataset SHA, selected raw dataset/query SHA,
preprocessing SHA, the actual model-space query SHA, representation, split,
number of rows, physical scale, the full list of readouts and trace
backend/probes/seed. Extra and missing keys/primitives are rejected.

Each `training.yaml` must be a fully resolved Hydra YAML without
interpolations and contain an exact `provenance` block: schema version,
model name/family/seed, dataset, representation, full training-dataset SHA and
preprocessing SHA. These values are independently cross-checked against the registry and the prepared
dataset, so the registry cannot serve as the only self-claim.

Preprocessing is chosen only by the Hydra group `configs/preprocessing/`.
The bundle metadata is bound simultaneously to the raw query and to the transformed query;
a matching number of rows without both hashes matching is not enough. The physical scale
is interpreted only in model space.

## Two-phase validation

1. Before creating the matrix output the runner checks the registry SHA, its exact coverage,
   the actual checkpoint/training-config files and all bundle files in all
   dataset × representation × scale × split cells.
2. During materialization each bundle is read and checked again. The hash of the
   full input inventory enters the run identity together with the raw/model selected
   dataset SHA and the preprocessing SHA.

Then the validation curve selects the scale without target labels, the test prediction
is saved pointwise, and the aggregate report is recomputed from the raw `.npy`.
The checkpoint, training config, dataset rows or trace seed cannot be changed while
reusing an old cell: the run ID will change or the provenance check
will fail.

## What else is needed for a real paper table

Versioned training configs and checkpoints of concrete implementations are needed. This is a
scientific choice absent from the current text of the paper, not an infrastructure
detail. After they are fixed each model YAML gets the path and SHA of the per-cell artifact
registry, and the same Hydra multirun becomes a confirmatory learned matrix. Until
then the oracle matrix can be used only to check formulas, scale/data
plumbing and benchmark aggregation.
