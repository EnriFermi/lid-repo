<!-- Source map of the original note (its README.md, English, dated 2026-09-07), copied verbatim except that
     references to the Russian source/PDF were renamed to the English translation lid_formulas_intuition.tex.
     check_identities.py, identity_checks.json and the page PNGs are not included in this folder. -->

# LID formula and intuition reference — 2026-09-07

Read the PDF built from [lid_formulas_intuition.tex](lid_formulas_intuition.tex). The first page is a
one-page Gaussian formula sheet; the rest explains its quantities and connects
them to the current English manuscript and classical statistical identities.
This is a user-requested mathematical reference, not a new experiment report
or an edit to the manuscript. No trained-model inference or training is used.

## Reading map

| Page | Question | Central distinction |
|---|---|---|
| 1 | What are R, C and Full? | Possible clean vectors conditional on Y=y; two centers for squared distances. |
| 2 | Why trace, and why a squared correction? | Total variance, center-transfer identity, pairwise distance and conditional minimum MSE. |
| 3 | When does trace count dimensions? | Covariance/Jacobian eigenvalues normalized by noise variance; soft degrees of freedom versus rank. |
| 4 | Why does a second moment reveal dimension? | Density-scale exponent and local quadratic Gibbs energy; half-line/cone correction. |
| 5 | Where else do these terms occur? | SURE and I–MMSE; fixed clean queries versus averaging over the actual noisy marginal. |
| 6 | Is correction geometry or a model error? | Density/curvature mean shift versus learned value/derivative error; no universal rule from C alone. |
| 7 | What do diffusion and FM expose? | Native versus canonical coordinates, rectified time orientation, irreducible conditional FM risk. |
| 8 | What changes for other kernels and SB? | Cross-covariance rather than ordinary variance; effective bridge endpoint posterior rather than the data prior. |
| 9 | What does an NF Jacobian mean? | Fixed-point density derivative versus moving-point transport derivative; calibrated endpoint assumptions. |

Notation: the manuscript's epsilon is lambda here; its noisy random variable
R_epsilon is called Y_lambda, reserving R for the scalar Response readout.
Unhatted b is the EXACT posterior mean, as in the manuscript; a learned function
is hat b. NF's transport F_epsilon is called T_lambda, reserving F for Full.
Native and canonical observations are distinguished explicitly on page7.

## Source map: manuscript identities versus added interpretations

Authoritative source: [paper/eng/main.tex](../../paper/eng/main.tex), inspected
live on 2026-09-07, including its current model interfaces and appendices.
The PDF prints exact TeX equation labels to avoid relying on shifting equation
numbers in the manuscript PDF. `identity_checks.json` binds source digests.

- Gaussian posterior/score/covariance/full: `eq:tweedie`, `eq:cov-jb`,
  `eq:gaussian-bias-variance`, `eq:gaussian-flipd`.
- Small-scale dimension and boundary scope: `eq:tangent-slope`,
  `eq:projector-relations`, `eq:posterior-trace-limit`,
  `eq:cone-decomposition`. The full weighted-limit and regularity assumptions
  remain in the manuscript; the guide does not replace them with a claim
  about arbitrary supports or arbitrary trained models.
- Diffusion, affine FM, rectified FM and risk: `eq:diffusion-interface`,
  `eq:native-fm-identity`, `eq:full-vs-variance`, `eq:rectified-full`,
  `eq:risk-divergence`. Native posterior reconstruction and native Gaussian C
  in the guide are direct algebraic rearrangements, not a new interface.
- General kernels: `eq:stein-scale`, `eq:stein-jacobian`,
  `eq:master-decomposition`. The anisotropic Gaussian example is a direct
  specialization with kernel score −Omega^{-1}z.
- SB: `eq:sb-terminal-posterior`, `eq:sb-denoiser`, `eq:sb-response`,
  `eq:sb-full`, `eq:sb-nelson`, `eq:sb-current-response`. At finite time the
  bridge posterior uses the weighted endpoint measure G. Current-only
  response is not silently identified with the exact drift-based response.
- NF: `eq:nf-fixed-readout`, `eq:nf-material-readout`, `eq:nf-normal-form`,
  `eq:nf-native-lid`, `eq:cnf-native-lid`, `prop:nf-obstruction`. NF's two
  fixed-point transport terms do not generally equal posterior R and C.
- Learned errors: `eq:learned-affine-error`, `eq:full-learned-error`, rewritten
  directly in terms of posterior error. No value-loss-to-Jacobian guarantee.

The following are elementary derivations/interpretations added to the guide,
not claims that these exact presentations already appear in the manuscript:

1. Conditional center-transfer, pairwise-distance, and optimal conditional-MSE
   representations. For any square-integrable posterior, expand
   X−y=(X−E[X|y])+(E[X|y]−y); the cross term vanishes in conditional expectation.
   The Pythagorean identity holds after averaging, not for each drawn triangle.
2. Noise-posterior identities, including E_Y Full(Y)=D. This average is over
   the actual noisy marginal with X and Z both varying; it is not an identity
   for F(x), or generally for E_Z F(x+lambda Z) at a fixed clean x.
3. Gaussian-prior soft eigenvalues tau_j²/(tau_j²+lambda²), and the explicit
   warning that these [0,1] bounds do not hold for every prior. A binary prior
   at its midpoint gives a counterexample; that midpoint is off its support.
4. Gibbs partition representation: Q_lambda(y)=integral exp(−||u−y||²/(2lambda²))
   mu(du), so partial_loglambda log Q=E[||X−y||²|y]/lambda². This is a direct
   calculation, not a new theorem attributed to statistical mechanics.
5. Smooth mean-shift expansion on page6. Under sufficiently smooth isolated
   interior geometry/density and controlled tails, tangent graph coordinates
   u give X(u)=x+u+II(u,u)/2+... . The linear density variation produces
   lambda² grad_M log q; the quadratic normal term averages to lambda² H/2.
   Their orthogonality yields the leading correction. H=tr II (not H/d),
   using the same convention as manuscript `eq:second-order-lid`. This is
   consistent with the current paper's expansion and the earlier project
   derivation [local_geometry_expansion.md](../response_full_20260907/local_geometry_expansion.md),
   but not inferred from its C1 endpoint theorem alone. Boundary layers and
   unresolved branches are excluded. No stronger remainder than o(lambda²)
   is asserted here.
6. The exact pointwise inequality for when positive C improves absolute LID
   error; it needs the unknown true d and is not a deployable selector.

For the observation-derivative identity, a short derivation is also useful.
Writing the posterior density relative to mu as pi_lambda(u|y), one has
partial_{y_j} log pi_lambda(u|y)=(u_j−b_j(y))/lambda². Differentiating its
mean therefore gives partial_{y_j} b_i=Cov(X_i,X_j|y)/lambda². A larger
conditional variance makes posterior weights more responsive to changing the
observation; this derivative is not a training gradient with respect to weights.

## Primary external literature

Accessed with browsing on 2026-09-07. The guide paraphrases the connections,
does not reproduce paper prose and does not claim novelty for them.

- [Efron (2011), Tweedie's Formula and Selection Bias](https://pmc.ncbi.nlm.nih.gov/articles/PMC3325056/),
  eq.(1.4): posterior mean from the marginal score. The search-indexed primary
  article exposed this equation; a subsequent full-page open was blocked by
  the site's browser challenge. The multidimensional identity is also derived
  directly in the current manuscript, so it does not depend on that access.
- [Tibshirani and Taylor (2012), Degrees of Freedom in Lasso Problems](https://www.stat.cmu.edu/~ryantibs/papers/lassodf-aos.pdf),
  section2.1, eqs.(6)–(11): definitions of degrees of freedom, risk estimate and
  Stein divergence formula. Used only for this background, not a claim about
  lasso having manifold LID. The source was read directly. The SURE expression
  is rewritten in noise-normalized R/C units.
- [Guo, Shamai and Verdu (2005), Mutual Information and Minimum Mean-square Error in Gaussian Channels](https://arxiv.org/pdf/cs/0412108),
  Theorem2: vector I–MMSE. Read directly. The equation involving average R and
  log SNR is our chain-rule substitution; pointwise LID equivalence is not claimed.
- [Tempczyk et al. (2022), LIDL](https://proceedings.mlr.press/v162/tempczyk22a.html):
  scale-dependent smoothed likelihood as a dimension readout.
- [Kamkari et al. (2024), FLIPD](https://arxiv.org/abs/2406.03537):
  diffusion-score implementation. The guide takes the displayed adapter
  formula from the audited current manuscript, not from a guessed convention.

No broad literature review or training campaign is implied. Several original
Stein/ESL-host URLs failed retrieval; the accessible original Tibshirani–Taylor
paper supplies the needed degrees-of-freedom and SURE statement instead.

## Verification and reproducibility

From the repository root:

```bash
lid-estimation-generalization/.venv/bin/python notes/lid_formula_guide_20260907/check_identities.py
```

From this directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error lid_formulas_intuition.tex
pdflatex -interaction=nonstopmode -halt-on-error lid_formulas_intuition.tex
pdftoppm -r 100 -png lid_formulas_intuition.pdf page
```

The deterministic checker covers Gaussian finite-sum posterior identities,
pairwise/center-transfer identities, native rectified/VP normalization and
conditional risk, analytic Gaussian SURE/I–MMSE/global-F relationships,
half-normal boundary moments, a smooth non-Gaussian negative-correction
example, learned-error algebra, SB normalization, and NF fixed/material
distinctions. It also checks the existence of all cited manuscript labels.
It does not validate every theorem's hypotheses, prove asymptotic statements
numerically, evaluate a neural network or establish empirical improvement.

An initial two-point finite difference with step1e-5 missed a 1e-9 tolerance
on the rectified divergence check by 1.34e-9. The check was changed to a
fourth-order symmetric stencil, not relaxed; the current residual is about
1.56e-12. This was a numerical differentiation issue in the diagnostic, not a
formula correction. Final build/visual/hash verification is recorded separately.
