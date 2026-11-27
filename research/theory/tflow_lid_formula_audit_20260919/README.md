# t-Flow (Student) Full identity, 19 September 2026

`tflow_lid_formula_audit.md` is an English translation of a Russian note. It re-derives from the radial multivariate Student kernel a closed form of finite-scale Full in terms of Response `R`, the displacement `e=x-b` and the scale derivative of the posterior mean:
`F = (R + (D+nu) h + e^T b_dot / a) / (1+h)`, with `h=||e||^2/a` and `a=(nu-2) lambda^2`.
It checks this identity against the project's implementation (`models/student_density.py`, `models/native_tasks.py`).
It also gives an analytic example in which a constant normal value error leaves `R=d` but inflates Full.
Status: exact identity for the exact posterior; no derivation or implementation error was found. The numerical checks are float64 agreement tests, not LID accuracy claims.
The audit scripts and outputs (`audit.py`, `audit.json`, `exp_quadrature.*`) and the notes it links to remain in the private notes and are not included. Links that pointed into those notes are rendered as plain paths.
