# Response / correction: consolidated report (9 September 2026)

English translation of the consolidated report on why adding the correction to the
Response readout sometimes improves and sometimes spoils the local intrinsic dimension (LID)
estimate. It establishes: Full = Response + correction is an exact second-moment identity for a
correct Gaussian posterior (not a guarantee of a better finite-scale LID); three distinct failure
cases (wrongly learned correction, correct correction on a wrong Response, exact summands that
still mix geometry); measured training-side mechanisms (prediction variation across states,
batch sampling, finite optimizer step, off-support derivatives); fixes that helped on some models
(two passes, fitted step) and a negative first moment-regularization; an exact counterexample
showing R and C alone cannot always pick the winner. Statuses (exact / measured / negative) are
marked in the text. All data were produced earlier; no new training.

Files: `response_correction_report.tex` (main document), the five generated table inputs
(`composition`, `moment`, `temporal`, `selected_full`, `selected_response` `.tex`),
`exp_exact_vs_learned.pdf/.png` (Section 8 figure), `make_figure.py` (rebuilds the figure from the
saved curves, needs `notes/response_full_20260907/exp_learned_point_curves/curves.npz`),
`build_evidence.py` (full replay that also writes the tables; needs the original saved-array
artifacts, which are not part of this folder), `formula_verification.json` (formula check receipt).

Build: `pdflatex response_correction_report.tex` (twice). Notes and receipts cited as
`notes/response_full_20260907/...` etc. are references to earlier working notes and are not included;
`numbers.json` and `verification.json` are written by `build_evidence.py` when the artifacts are available.
