# Architecture of the experiment pipeline

## Main boundary

One experiment cell passes through five independent layers:

```text
dataset + split
      ↓
declared preprocessing (raw -> model space)
      ↓
learned field / population oracle
      ↓
mathematical LID readout
      ↓
trace backend (exact or stochastic)
      ↓
metrics + immutable run manifest
```

This separation is mandatory. For example, a Rectified Flow model must provide
`v_t(t x)` and `div v_t(t x)`, but has no right to return a "ready-made LID" itself:
the coefficient `t(1-t)` and the boundary correction belong to the readout layer and
are checked independently.

## Layers

### Dataset

`datasets.registry` reads only the public upstream layout (`train/`, `val/`,
`test/`, files `dataset.npy`, `lid.npy`, `coefficients.npy`, `labels.npy`).
The loader checks shapes, numeric dtypes, finite values, sidecar lengths and the known-LID
policy. For canonical Spaghetti the split-aware YAML policy first fail-closed
checks the raw `lid.npy` as `train=20`, `val=20`, `test=1`, then publishes
effective LID 1 for all splits. Each applied in-memory correction
is recorded per split in the pilot input record and the sealed manifest; the original `.npy`
files do not change. The registry describes the representation and scientific analysis; the model does not
know the names of upstream folders.

### Preprocessing

`configs/preprocessing/` sets the single source-to-model-space boundary.
By default `identity` preserves arrays bit for bit; the optional
`scalar_affine` applies one finite nonzero scale and a finite offset to all
reference/validation/test features. The runner saves the canonical spec and SHA,
separate raw/model split identities, selected-dataset identities and the identity
of the full raw training set. Nearest-neighbour calibration, field queries and all
physical scales after this boundary are always in model space.

### Field/model

There are two backend classes:

- `EmpiricalGaussianChannel` — deterministic finite-sample population oracle;
- learned adapter — an external training stack exports a safe NPZ (without
  pickle) and JSON metadata with checkpoint/config hashes.

They are not compared as equal empirical algorithms. The oracle validates
the identity and the finite-sample target; the learned backend measures approximation,
derivative and scale-selection error.

### Readout

`models.readouts` — a NumPy-only implementation of exactly the formulas
stated in the paper. The capability contract in `models.fields` rejects an
incomplete bundle before metrics are computed.

### Trace

For small-D validation an exact Jacobian trace is preferable. For high-D learned
runs the bundle may declare Hutchinson; a strict metadata schema stores the
backend, the number of probes and the seed. The current runner does not recompute the Jacobian and does not
check the empirical standard error: agreement with the exact trace on a small-D fixture
remains a mandatory versioned test of the external exporter. The choice of trace backend
must not implicitly change the model checkpoint.

### Metrics/provenance

Raw pointwise predictions are saved together with aggregate metrics. The manifest
contains the resolved config, source-tree hash, Git state, upstream SHA, dataset
hash, environment and hashes of every output. A cell is considered complete only
after these hashes are rechecked.

## Benchmark source boundary

The official `LID-Benchmarks` is imported into the top-level `lid_benchmarks/` so that
new generators and benchmarks are committed together with the main project. The original
upstream files are pinned by SHA-256 in `lid_benchmarks/UPSTREAM.yaml`; new
files are allowed, a change to the original ones is detected by a provenance test.
`datasets.upstream_generator` is a separate data-preparation boundary: after
checking the source hashes it launches upstream via `uv run --frozen` in a
subprocess with `cwd=lid_benchmarks`, without changing `sys.path` of the main process.
Models do not import the generator internals directly, so the exact archive
remains canonical, and regenerated data is a separate provenance class.

## Hydra composition

The experimental configuration graph exists only in YAML:

```text
configs/config.yaml
  ├── experiment/<matrix>.yaml
  ├── datasets/<source>.yaml
  ├── preprocessing/<transform>.yaml
  ├── models/<backend>.yaml
  └── runtime/<environment>.yaml
```

Hydra saves the resolved config and overrides for each run/multirun. The Python
runner receives an already composed `DictConfig` and has no second TOML/JSON
configuration path.
