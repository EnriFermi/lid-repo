# Exact sampling does not certify the posterior readout

Status: constructive mathematical counterexample, checked against the actual
Exp population oracle. This is **not** an explanation assigned to the measured
models and not a counterexample to the manuscript's population-FM theorem.

The broader gauge-freedom distinction between correct density transport and
correct local score information is established by
[Horvat and Pfister, ICLR 2024, Sections 3–5](https://arxiv.org/html/2402.03845v1).
The construction below specializes that principle to the actual narrowing
tube and fixes the time convention and readout factors explicitly.

## 1. Fix the time variable before converting the velocity

Let `X` follow the benchmark Exp law, in its three active raw coordinates:

\[
X=(U-4,3e^{-U}\sin\Theta,3e^{-U}\cos\Theta),\qquad
U\sim\mathrm{Unif}[0,8],\quad\Theta\sim\mathrm{Unif}[0,2\pi].
\]

Write `p_sigma` for the density of `Y=X+sigma Z` and use the **standard
deviation sigma itself as flow time**. Then

\[
\partial_\sigma p_\sigma=\sigma\Delta p_\sigma,
\qquad v_\sigma(x)=-\sigma\nabla\log p_\sigma(x)
=\frac{x-b_\sigma(x)}{\sigma}.
\]

Here `b_sigma(x)=E[X|Y=x]`. Thus the canonical independent-FM adapter is
`b=x-sigma v`, not `x-sigma^2 v`. In heat time `t=sigma^2/2`, the velocity is
instead `-score`; the velocity and added rotation rate must both be divided
by sigma when switching from sigma time to that heat-time convention.

## 2. Add rotation without changing any marginal distribution

Let

\[
A=\begin{pmatrix}0&0&0\\0&0&-1\\0&1&0\end{pmatrix},\qquad
q_\sigma(x)=\omega(\sigma)Ax,
\qquad\widetilde v_\sigma=v_\sigma+q_\sigma.
\]

This rotates the two transverse coordinates around the tube's axis. The
actual tube law and its isotropic Gaussian convolutions are rotationally
invariant, so `p_sigma(x)` depends only on the axial coordinate and transverse
radius. Consequently

\[
\nabla\cdot q_\sigma=\omega\operatorname{tr}A=0,
\qquad q_\sigma\cdot\nabla\log p_\sigma=0,
\qquad\nabla\cdot(p_\sigma q_\sigma)=0.
\]

Therefore `v` and `v+q` have the same continuity equation and the same
`p_sigma` at every scale, when initialized with the same correct marginal.
There is also an explicit trajectory construction: if `y(sigma)` solves the
original flow, `exp(theta(sigma)A)y(sigma)` solves the modified flow whenever
`theta'=omega`. Set `theta` to zero at the common initial scale. Equivariance
of `v` proves this directly. Each marginal is merely rotated by a symmetry of
its own density. Individual paths differ, but neither the generated law nor
the tube geometry changes. On every interval bounded away from sigma zero
the fields are regular; an integrable rotation rate also preserves the weak
endpoint distribution.

## 3. The converted vector is no longer the true posterior

Applying the original algebraic adapter to this deliberately altered field
gives

\[
\widetilde b=x-\sigma\widetilde v
=b+e,\qquad e=-\sigma\omega(\sigma)Ax.
\]

Its divergence error is zero. The true posterior displacement has only axial
and radial components, whereas `e` is angular, so their inner product is zero.
Hence the two adapter readouts satisfy the exact identities

\[
\boxed{\widetilde R=R,\qquad
\widetilde C=C+\omega(\sigma)^2\|Ax\|^2,\qquad
\widetilde F=F+\omega(\sigma)^2\|Ax\|^2.}
\]

At a smooth interior point with radius `r=3exp(-u)`, a constant nonzero
rotation rate gives

\[
R\longrightarrow2,\quad F\longrightarrow2,\quad
\widetilde F\longrightarrow2+\omega^2r^2.
\]

Thus even the endpoint adapted full estimate can be biased while the entire
generative density path remains exact. This does not require inaccurate
samples, an altered data manifold, or numerical differentiation error.

The genuine **density-scale** statistic is unchanged because the density is
unchanged. In the continuity-equation representation, the additional velocity
has both zero divergence and zero inner product with the **true** score.
Only substituting the pseudo-score `-v_tilde/sigma`, or the pseudo-posterior
`b_tilde`, into the score/posterior formula creates the extra squared term.
Do not call `b_tilde` a conditional mean or equate its full readout with the
true density derivative.

## 4. What this does and does not establish

- **Established:** generated samples alone do not certify the vector field's
  posterior/score identification or its resulting LID readout. This remains
  true even if every marginal, rather than only the endpoint samples, is exact.
- **Not a theorem violation:** the manuscript explicitly defines the
  independent-FM population velocity as the conditional expectation of the
  interpolant derivative. The modified velocity is a valid transport for the
  same density path but is not that conditional expectation. Its original
  conditional-regression objective is strictly larger by
  `E||q_sigma(Y)||^2`. Analogously, the posterior regression risk increases
  by `E||e_sigma(Y)||^2`; the orthogonality identity for conditional means
  proves this without an approximation.
- **Not an observed cause:** no trained checkpoint was modified here. The
  current learned Exp failure contains only a small angular-error component
  according to the root's geometric decomposition. This construction limits
  the implication from sampling quality to LID; it does not replace the
  measured radial/axial error explanation.
- **Not a general statement that response is safe:** response happens to be
  unchanged for this divergence-free rotational construction. Other field
  errors need not share that property.

## Numerical verification

Source: nested `experiments/response_full_oracle_20260907_gauge.py`.
Results: `artifacts/response_full_20260907/oracle_rotational_gauge/checks.json`.
Two focused unit tests pass. Five cases include four clean points and one
off-support point; all use raw sigma `.0442778` and rotation rate one.

Maximum normalized weighted-divergence residual is `1.60e-13`; an independent
central difference of the density-weighted flux gives `8.88e-9` (step
`1e-4 sigma`). Rotating the query changes log mass by at most `7.11e-15` and
the equivariant posterior by `4.45e-16`. The correction-inflation identity
holds to `1.60e-14`. These finite-difference checks verify the construction,
not learned training dynamics.

For example, at `u=2`, the true `R=1.999411`, `C=.004099`, `F=2.003510`;
the unchanged-density rotated flow has adapted `R=1.999411`, `C=.168940`,
`F=2.168351`. The precise inflation is `r^2=.16484075` for unit rotation rate.
Arbitrary ambient zero coordinates can be added: rotate only this active
radial plane, and the same proof applies after isotropic Gaussian smoothing.
