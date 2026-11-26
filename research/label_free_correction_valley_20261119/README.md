# label_free_correction_valley_20261119

Question: can a label-free rule choose the noise scale lambda of the Full/Response LID readouts? The rule tested
here takes the clean-query correction C(lambda) = ||b(x) - x||^2 / lambda^2 (b = denoiser at the clean query x;
for Gaussian noise C = Full - Response), and selects the first interior local minimum of the median-over-queries
log C curve. The test is offline, on saved benchmark curves; no model is evaluated.

## Layout

- `mincorr.py`: for four Gaussian-family models (VP diffusion, VE diffusion, rectified flow, trigonometric flow)
  and two representations (coefficients, IDR images), finds the valley scale per task, reads Full and Response
  there, and computes the suite-balanced strict score next to the supervised and kneedle selections stored with
  the curves. Writes a JSON file.
- `shift.py`: leave-one-model-out variant: valley index plus an offset equal to the median
  (supervised index - valley index) over the other three models; prints scores.

## How it was run

    /opt/conda/bin/python3 -I mincorr.py <benchmark dir> mincorr.json
    /opt/conda/bin/python3 -I shift.py <benchmark dir>        # reads ./mincorr.json

`<benchmark dir>` was `paper/notes/first_projector_eval_20261012/benchmark` (subfolders `results/<variant>/*.npz`
with `clean_bias2_curve`, `clean_trA_curve`, `grid`, and `summary/strict_scores.csv`).

## Dependencies

numpy only. No module of this repo is imported.

## Caveats

- The input curves (first-projector benchmark evaluation of 2026-10-12) and `mincorr.json` are not included.
- `shift.py` reads `mincorr.json` from the current working directory.
