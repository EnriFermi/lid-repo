# Correction at finite epsilon on a smooth manifold without boundary

Short theory note, dated 22 September 2026 (English translation of the Russian original).

- `correction_finite_eps.tex` -- the note: Full, Response and the correction C as moments of one Gaussian posterior;
  exact flat-support formulas; an O(eps^2) expansion on a curved compact manifold; averaged results; examples
  (curve, cylinder, Clifford torus, sphere, graph surfaces); conclusions.
- `verify.py` -- numerical checks (quadrature vs closed forms, graph-surface coefficients, chi-square probabilities).
  Run with `python -B -I verify.py` (needs numpy and scipy); it prints the numbers quoted in the note.

Status: the flat-support propositions and the curved expansion are stated with proofs in the note
(population quantities, Gaussian kernel); the numerical check agrees with them.
References such as `cor:main-tangent` and `prop:stein` point to other documents of the same project and are kept as plain labels.
There are no figures.
