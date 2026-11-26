# theory_general_principle_20261119

Numerical checks for a theory note on the density-slope readout R_dens(eps) = eps phi_K'(eps) / phi_K(eps),
phi_K(eps) = E_{X~mu}[K((x - X)/eps)]. The question: which conditions on the noise kernel K and on the data law mu
are needed for R_dens to tend to the local dimension d, so that smooth kernels (Gaussian, Laplace, Student t),
kernels with kinks and kernels with jumps (uniform ball, cube) are covered by one statement.
The scripts evaluate the readout on explicit data laws, including counterexamples built to violate one condition at a time.

## Layout

- `common.py`: shared quadratures (log-spaced panels, Gauss-Legendre), kernel definitions, curve readout helper. Not run alone.
- `ex1_named_kernels_on_manifolds.py`: readout for named smooth, kink and jump kernels on smooth curve / surface data.
- `ex1b_corner_point.py`: readout at a corner where two curved arms meet (non-manifold point).
- `ex2_ex3_logperiodic_and_spiral.py`: log-periodic density on a half-line and a bounded log-periodic spiral.
- `ex3b_crosscheck_quad.py`: independent cross-check of two spiral values by finite differences of log phi_K (scipy `quad`, no code shared with `common.py`).
- `ex4_shell_counterexamples.py`: half-line density oscillating in (log t)^2; jump kernels vs smooth kernels.
- `ex4b_wiggly_curve.py`: uniform-ball readout on a differentiable, not C^1 curve.
- `ex5_slow_variation_and_drift.py`: slowly varying ball mass and slow drift of the local shape.
- `ex6_kernel_conditions.py`: one explicit example per dropped kernel condition.
- `ex7_uniform_ball_response.py`: Response and correction terms for uniform-ball noise (exact geometry, finite differences).
- `ex8_sample_probes.py`: sample-based probes of the data condition on three laws (fixed seed).
- `ex9_gaussian_as_average_of_balls.py`: layer-cake check that radial non-increasing kernels average uniform-ball readouts.
- `cantor_readout.py`: ball mass, doubling ratio, Gaussian and secant readouts for the Cantor measure at 0.
- `window_average.py`: readout averaged over a log-scale window of width H (Cantor measure, log-periodic line).

## How the scripts were run

From this folder, CPU only, each script standalone:

    /home/coder/project/lid-repo/.venv/bin/python -B ex1_named_kernels_on_manifolds.py   # writes ex1_results.json

`ex1`, `ex1b`, `ex2_ex3`, `ex3b`, `ex4`, `ex4b`, `ex5`, `ex6`, `ex7`, `ex8`, `ex9` write `<prefix>_results.json` into the
current directory. `cantor_readout.py` and `window_average.py` print to stdout only.

## Dependencies

numpy and scipy. No modules of this repo and no trained models.

## Caveats

- The result JSON files, the report (REPORT.md, BOARD.md) and the LaTeX note (theorem.tex/.pdf) are not included.
- Excluded: `build_standalone_pdf.py` (LaTeX preprocessing that builds a standalone PDF of theorem.tex; not research code).
- Docstrings refer to statements and sections of the unreleased note (e.g. `prop:polar`, "board section 11").
