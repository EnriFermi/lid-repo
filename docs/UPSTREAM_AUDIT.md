# Audit of `DominikFilipiak/LID-Benchmarks`

## Pin and licensing

- URL: `https://github.com/DominikFilipiak/LID-Benchmarks`
- pinned commit: `2dcb8e41015f53413ff1ddd049bb006c81a5df52`
- upstream history at integration time: one commit
- contents: dataset generators and lock file only; no estimator runner, tests,
  CI, trained checkpoints or result reproduction scripts
- no `LICENSE` file at the pinned commit

As required by the project structure the source is imported as an ordinary top-level
directory `lid_benchmarks/`, so that the following benchmark generators can be
added in the main Git history. The original files are pinned in
`lid_benchmarks/UPSTREAM.yaml` by SHA-256. Since a software licence was not
provided, permission must be obtained from the authors before public distribution of
this copy.

## Canonical archive

The upstream README publishes a password-protected `benchmarks.zip` and states
that regeneration is not guaranteed to reproduce the paper datasets. Thus:

- `exact_archive` is canonical for paper-parity;
- `generated@2dcb8e4` is an audited fallback and a distinct dataset identity;
- results from the two provenance classes are never pooled.

Archive metadata recorded during audit:

- Google Drive file id: `1mGzGUVa37AjUREHx_vFoPzl1OCLjPJ1Q`;
- compressed size: `4,685,463,657` bytes;
- uncompressed payload: `6,918,816,685` bytes;
- ZIP64, 306 entries, 193 files, traditional ZipCrypto encryption;
- SHA-256: `ce0d153a1a78a3a752b29ec2e60167134b6b20c3249db2fe92f9fc1b8b8a9181`;
- password is published in upstream README.

The independently verified SHA-256 and archive layout are pinned in
`lid_benchmarks/DATA.yaml`.

`lid-benchmarks-data` validates the outer digest, every central-directory path,
encryption/type metadata and the complete extracted tree (size + CRC32). It
never overwrites an existing destination and removes only a destination it
created itself if extraction fails.

## Confirmed generator/parity defects

1. `spaghetti_pca` constructs a one-dimensional curve but writes `lid=dim`
   (default 20). In the exact archive, canonical `e8_spaghetti_pca/lid.npy`
   contains 20 in `train` and `val`, but 1 in `test`; an
   `lid-OLD_WRONG.npy` marker is also retained. The YAML registry validates the
   raw value independently in every split (`20/20/1`) before exposing the
   theoretical effective LID 1 in memory for all three splits. The generated
   fallback has its own split policy (`20/20/20 -> 1`). Neither path modifies
   an archive or generated source artifact.
2. `PaddedDatasetGenerator(additional_dimension=0)` reaches
   `add_random_numbers_to_borders` where `areas_to_modify` is undefined.
3. Several e1/e5 generators set `copy_val_to_test=True`; generated validation
   and test arrays are identical, while the exact archive contains distinct
   splits. A strict split-overlap gate rejects this in confirmatory runs.
4. Arrows generation samples integer RGB values, rasterizes with clipping and
   combines overlaps using pixelwise maximum. This does not exactly implement
   a smooth six-continuous-variable-per-arrow chart everywhere. Reported
   `6 × arrows` ground truth is retained for parity but labelled
   `construction_assumption`. Overlap/quantization sensitivity requires a
   separately versioned row-level covariate artifact and is not claimed by the
   current global aggregate.
5. The top-level generator has no tests or output checksums and globally seeds
   NumPy in several functions; Torch randomness in border augmentation is not
   explicitly seeded.

These defects are not fixed silently in the original imported files.
The adapter first checks the pinned source hashes, then launches the original
entry point in a separate `uv run --frozen` subprocess with the working directory
`lid_benchmarks/`. It does not import the absolute namespace `generators` into the
main process and does not change `sys.path`. The defects are rejected or marked
at the dataset/readout boundary, and extensions are added as separate files,
so the upstream snapshot remains verifiable.
