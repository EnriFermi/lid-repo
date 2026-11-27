# Exact posterior on a uniform sphere (2026-09-07)

English translation of a three-page explanatory note (source: `notes/sphere_posterior_20260907/sphere_posterior_ru.tex`).
For X uniform on the surface S^d(a) with isotropic Gaussian noise it derives the von Mises-Fisher posterior,
the closed-form posterior mean b = a A_d(kappa) n, its Jacobian (tangent and radial factors), and the clean-query
Response, Correction and Full: R = kappa(1-A^2), C = kappa(1-A)^2, F = 2 kappa(1-A), with the elementary d = 2 case.
Status: exact population formulas (no trained model); the original folder checked them with 135 deterministic
quadrature/finite-difference checks (`check_formulas.py`, not included). `sphere_numbers.tex` is the generated table
(radius 1, true LID 2) that the main file inputs.
