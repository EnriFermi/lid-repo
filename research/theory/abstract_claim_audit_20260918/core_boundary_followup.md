# Exact scope of the current core theorem

18 September 2026. This is a second local audit of the displayed statements and proofs, not a literature-priority conclusion. No manuscript source was changed.

## 1. The statistic and the assumptions

Let `mu` be the data law in ambient dimension `D`, `x` a fixed point in its support, and `rho_epsilon` the density after perturbation of physical width `epsilon`. The density statistic is

`L_density(x,epsilon) = D + partial_log(epsilon) log rho_epsilon(x)`.

The statistic itself is explicitly credited to LIDL/FLIPD (`sections/03_unified_setup.tex:25-38`). The manuscript's core statement is a sufficient-condition theorem for its limit and its relationship to reconstruction; it does not claim to invent this scalar quantity.

Three separate conditions matter:

- **A1:** `epsilon^(-d) mu(x + epsilon A)` converges vaguely along the full family `epsilon -> 0` to a nonzero locally finite `d`-homogeneous measure `nu_x`, meaning `nu_x(aA)=a^d nu_x(A)`. This is stronger than existence of the scalar exponent `log mu(B(x,r))/log r`.
- **A2:** positive finite limiting kernel mass and weighted uniform integrability for `K`, `|z|K`, `|grad K|`, and `|z||grad K|` against the magnified data. It controls the contribution from remote portions of the data support.
- **A3:** finite posterior first moments, permitted observation differentiation under the integral, and tangent integration by parts when used. Second-moment claims need their additional integrability condition.

The exact definitions are in `sections/appendix/app_a_assumptions.tex:24-63`. The theorem is kernel-conditional and geometry-conditional; architecture independence does not remove these assumptions or guarantee learned derivative accuracy.

## 2. Additive channels versus class-K channels

The additive channel is `R_epsilon = X + epsilon Z`, where `X` and `Z` are independent and `Z` has a `C^1` probability density `K`.

The more general class-K transition density `Q_epsilon(r|u)` need only become additive after local magnification. Its rescaled value, scale derivative, and observation derivative must tend to `K_x(z)`, `-z^T grad K_x(z)`, and `grad K_x(z)`, respectively. The three errors must converge to zero in weighted `L1((1+|z|) check(nu)_(x,epsilon))`; pointwise closeness of the transition densities does not suffice. Scale differentiation holds both arguments fixed before substituting `u=x-epsilon z`.

Label: `def:class-k`, `sections/appendix/app_a_assumptions.tex:47-64`; expanded errors at `:74-95`.

A conditionally additive model whose kernel varies with the clean endpoint is admitted only if these derivative conditions are checked. An arbitrary nonlinear stochastic interpolant or non-Brownian bridge is not automatically admitted. A deterministic Monge coupling has no transition density of this kind and is explicitly excluded (`sections/appendix/app_c_master_proof.tex:220-230`).

## 3. Density conclusion: homogeneous tangents, not only manifolds

The master theorem `thm:transfer` (also labeled `thm:tangent` and `thm:main-endpoint`) states

`rho_epsilon^Q(x) = epsilon^(d-D) (C_x + o(1))`, and `L_density -> d`.

It also identifies the limiting posterior of `(x-X)/epsilon`, with density proportional to `K_x` relative to the reflected tangent measure. This is valid for general homogeneous tangent measures under the displayed assumptions, including flat planes, half-planes, and cones.

Pointer: `sections/03_unified_setup.tex:89-115`. Proof: `sections/appendix/app_c_master_proof.tex:34-107`.

The proof does **not** differentiate an asymptotic density formula. It first differentiates the exact integral, controls its derivative, and uses the homogeneous Euler identity

`integral [-z^T grad K(z)] d nu(z) = d integral K(z) d nu(z)`.

Label `lem:euler`, `sections/appendix/app_a_assumptions.tex:114-133`. The separate derivative argument matters: `epsilon^(d-D)(C + epsilon sin(1/epsilon))` has the advertised density scaling but an oscillating logarithmic derivative (`app_c_master_proof.tex:80`).

The additive discussion permits nonunique tangent measures if all nonzero subsequential limits are `d`-homogeneous, denominators stay away from zero, and compactness/uniform-integrability conditions hold. A merely existing pointwise dimension is insufficient; the manuscript gives a log-periodically modulated mass-function counterexample. This example is described schematically, with “monotone regularization,” rather than as a fully specified probability law (`app_d_additive_proof.tex:19-32`).

## 4. Response conclusion: matrix geometry is a stronger, different statement

Let `B_epsilon^Q(r)` be the conditional mean of the clean point given the observation. Under A3, the same master theorem states

`J B_epsilon^Q(x) -> A = -Cov_Pi(Z, grad log K_x(Z))`,

`tr A = d + m^T g`, where `m = E_Pi Z` and `g = E_Pi grad log K_x(Z)`.

Thus on a general homogeneous tangent, the response trace is **not** guaranteed to converge to `d`.

If the tangent is a flat `d`-plane, integration by parts gives `m` tangent and `g` normal, hence `m^T g=0`. More strongly, in tangent/normal coordinates,

`A = [[I_d, B], [0, 0]]`.

This is an oblique projector with rank and trace `d`. Radial kernels make `B=0`, producing the orthogonal tangent projector. Label `thm:endpoint` / `prop:flat-projector` / `cor:main-tangent`, `sections/03_unified_setup.tex:122-139`; proof `app_c_master_proof.tex:147-158`.

A response matrix on a nonflat homogeneous tangent need not have rank `d`, even when its trace equals `d`. As a direct illustrative consequence, equal Gaussian-weighted mass on two perpendicular lines through the query gives `A=(1/2)I_2`: trace one, rank two, not a projector. The manuscript's projector conclusion is specifically a flat-tangent result.

The geometric appendix verifies flat blow-ups for an embedded `C^1` manifold with positive continuous density, and extends the conclusion to almost every point of a countably rectifiable support once weighted tails are controlled. Separated mixture components can be treated individually. At intersections of different-dimensional strata the smallest exponent dominates the density; the intended dimension target must be specified separately. General fractals are not covered merely because their pointwise dimension exists (`app_e_manifold_proof.tex:16-27`; `app_j_tangent_measures.tex:17-35`).

## 5. Correction: exact additive identity, asymptotic class-K relation

For additive noise, `prop:stein` / `prop:main-decomposition` proves the exact finite-scale identity

`L_density = tr J b_epsilon + (b_epsilon-r)^T grad log rho_epsilon`.

It uses differentiation under the integral and no local-geometric assumption. The three underlying identities are

`L_density = E[-Z^T grad log K(Z) | r]`,

`grad log rho_epsilon = epsilon^(-1) E[grad log K(Z)|r]`,

`J b_epsilon = -Cov(Z,grad log K(Z)|r)`.

Pointers: `sections/03_unified_setup.tex:40-53`; `sections/appendix/app_b_stein_proof.tex:15-60`.

For **general class-K Q**, the manuscript does not claim that exact finite-scale identity. Its proof yields the corresponding limit: response tends to `d+m^T g`, correction tends to `-m^T g`, and their sum tends to `d`. In the notation of the proof, one can verify the finite-scale residual directly:

`L_density - [tr J B + (B-x)^T grad log rho] = integral [e_scale(z) + z^T e_observation(z)] d check(nu)_(x,epsilon) / C_epsilon -> 0`.

This expression is an audit derivation from the displayed proof formulas, not an additional named theorem in the manuscript. It states precisely what weighted derivative convergence buys beyond the additive case (`app_c_master_proof.tex:74-78,119-145`).

For a general kernel, the correction need not be positive. It is also not exclusively a boundary phenomenon: at finite scale it can be nonzero at interior points. Flat geometry makes its endpoint limit vanish.

## 6. Gaussian specialization and what FLIPD already contains

For Gaussian `K`, `grad log K(z)=-z`, so the exact formulas reduce to Tweedie's formula and

`Response = tr Cov(X|r) / epsilon^2`,

`Correction = ||b_epsilon(r)-r||^2 / epsilon^2 = epsilon^2 ||score||^2`,

`Full = D + epsilon^2 (div score + ||score||^2)`.

The last formula is explicitly FLIPD. It **already includes** the squared-score correction. The boundary theorem does not fix a missing term in FLIPD; it explains what is lost when only the posterior-response/divergence branch is retained and gives the limiting geometric amount.

For a smooth Gaussian boundary, `cor:gaussian-boundary-main` / `cor:main-boundary` gives Response `d-2/pi`, Correction `2/pi`, Full `d`. For a cone, `thm:cone` gives the limiting normalized posterior covariance and mean, with `tr Cov(W_C)+||E W_C||^2=d`, where `W_C` is a Gaussian conditioned on that cone. Gaussian-weighted second-moment UI is explicit. General non-Gaussian boundary corrections are described by `-m^T g`; the constant `2/pi` is Gaussian-specific.

Pointers: `main.tex:90-119`; `sections/appendix/app_f_gaussian_boundary.tex:6-46,57-92`.

## 7. Adapter principle and separate model conclusions

`cor:model-adapter` pulls a model density back from `y=Phi_t(r)` into data coordinates, retaining the Jacobian determinant and moving evaluation point. The pulled-back density must equal `w_t(r) rho_(epsilon(t))^Q(r)`, where the logarithmic scale rate is known and `partial_t log w_t / partial_t log epsilon -> 0`. Dividing the time derivative by that scale rate then yields the density theorem. Response transfer additionally assumes convergence of the reconstructed Jacobian (`app_c_master_proof.tex:168-218`). The abstract architecture claim is this conditional translation, not a theorem about every available generative model.

- **Independent affine FM:** `thm:affine-fm` exactly relates normalized velocity divergence to posterior response for an independent affine source, with a flat-tangent endpoint limit; Gaussian noise is unnecessary. A full density interface generally requires the score as well (`main.tex:123-184`).
- **Gaussian affine FM:** `thm:gaussian-fm` identifies posterior covariance and irreducible conditional FM risk with the same Response, while Full retains the bias term (`main.tex:450-490`). These do not assert equality of complete learned algorithms or of dataset-averaged losses.
- **Generalized Brownian SB:** `thm:sb` applies Gaussian smoothing to the reweighted terminal measure `G`, whose local tangent exponent is preserved under a positive continuous factor. The backward heat kernel and terminal factors produce explicit drift, covariance, Response, and Full formulas (`main.tex:189-273`). It is not evidence for a genuinely non-Gaussian kernel merely because the posterior itself is non-Gaussian.
- **Scale-indexed NF:** `thm:nf-likelihood` uses a density path satisfying the kernel criterion; a single fixed regular NF is ruled out by `prop:nf-obstruction`. The separate singular-flow projector theorem has its own calibrated transverse-collapse assumptions (`main.tex:278-391`).

## 8. Precision issues to keep separate from priority

1. The formal class-K theorem uses `C^1` kernels and weighted UI, but `app_a_assumptions.tex:22` explicitly excludes polynomial tails such as Student-t. This previously flagged scope mismatch must be reconciled before claiming the Student experiment is a theorem instance.
2. The raw uniform-ball indicator kernel is not `C^1`; the current theorem does not literally subsume that nonsmooth case without extending the derivative argument. Smooth compactly supported kernels are covered.
3. `app_c_master_proof.tex:145` has a prose sign error: it calls `m^T g` the correction limit. The displayed theorem and decomposition are consistent with correction limit **`-m^T g`**.
4. `app_j_tangent_measures.tex:33` says symmetry of a conical configuration makes the posterior mean zero. This additionally needs an even kernel (Gaussian/radial suffices); geometric symmetry alone does not force a symmetric posterior for an arbitrary asymmetric kernel.

These are manuscript-audit findings, not grounds to inflate or dismiss novelty. The literature boundary should be stated against the exact previous assumptions and conclusions, comparing density slope, response matrix, correction geometry, and model translation separately.
