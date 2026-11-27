# Mathematical check of the manuscript, 4 September 2026

`review_math_20260904.tex` is an English translation of a Russian note. It is a `\section` fragment without a preamble; in the original it was `\input` into a larger review document.
It checks the main theorems of the manuscript and gives standalone derivations:
- a counterexample to the unconditional limiting-variance claim for the raw divergence trace estimator (the fix is to require `a_t/kappa_t -> 0` or to probe a centered matrix);
- a pointwise-consistency calculation for the Brownian-bridge learned error;
- a way to close a gap in the second-order proof without differentiating an `o(eps^2)` remainder;
- the second-order Response bias `Delta log q - Scal/2`, with exact uniform-circle, sphere and half-space boundary-layer controls.
Line numbers and labels such as `thm:affine-fm` refer to a private manuscript snapshot (`notes/review_20260904/source_snapshot/main.tex`), which is not included.
Related numerical circle and trace checks are in the private notes (`review_20260904/circle_and_trace_checks.py`) and are not included.
