# Robust conditional-location Response: a local argument for practical LIM

Status: root mathematical derivation, written before the LIM pilot results,
with the [independent review](../../lim_response_independent_review_20260921/REVIEW.md)
incorporated. It does not alter the frozen readout or training recipe. This is
not a claim about the Jacobian error of a finite trained model.

## Question and distinction

The published practical LIM loss is coordinatewise Huber regression of
`u(Y,t)` against `-epsilon/alpha`, where `Y=a X+gamma epsilon` and
`lambda=gamma/a`. Its algebraic clean-state predictor is

\[
 Q_\lambda(w)=w+\alpha\lambda u(aw,t),\qquad
 R_\lambda(x)=\operatorname{tr}D_w Q_\lambda(x).
\]

At the population optimum, each coordinate of `Q` is the conditional Huber
location of `X` given `W=X+lambda epsilon=w`, with clean-coordinate threshold
`alpha lambda`. It need not equal the conditional mean. The question here is
whether the population Jacobian nevertheless approaches a tangent projector.

## Sufficient regular setting

Let `x0` be an interior point of a compact embedded `C^3` d-dimensional manifold
in `R^N`. The data law has a positive `C^1` density relative to its volume near
`x0`. A local chart has a full-rank orthonormal tangent frame `U`, so
`phi(u)=x0+Uu+g(u)`, where `U^T g(u)=0` and `g(0)=Dg(0)=0`,
and `P=UU^T` is the orthogonal tangent projector.
Other portions of the support are separated from a sufficiently small local
chart. Boundary points are excluded.

Assume the additive noise has a strictly positive radial `C^1` density `K`,
with `K` and its first derivatives bounded by a polynomial times a decaying
Gaussian. This convenient sufficient tail condition is stronger than needed;
it covers the continuous real-arithmetic version of the bounded-variance
Gaussian mixture with the practical LIM sampler's same caps, not the ideal
untruncated stable law. Finite-precision random-number implementations are
discrete approximations; no literal smooth density is asserted for their bits.

For differentiability of the Huber estimating equations, exclude mass on the
two moving clipping hyperplanes in a neighbourhood of the local solution.
A sufficient coordinatewise condition is that a nonconstant coordinate of the
data has a nonatomic pushforward; a globally constant coordinate is also
allowed, since its residual is zero at the solution and stays away from the
Huber kinks nearby. The analytic Exp/Spiral renderers have nonconstant analytic
coordinates or constant coordinates, at interior parameter points. This
condition should not silently be omitted for arbitrary smooth data supports.

Under these conditions the local conditional Huber optimum is unique for
small positive lambda, is differentiable in the query near `x0`, and

\[
 D Q_\lambda(x_0)\longrightarrow P,\qquad
 \operatorname{tr}D Q_\lambda(x_0)\longrightarrow d.
\]

## Proof operation

Use `psi(r)=max(-1,min(1,r))`, query `w=x0+lambda v`, and candidate coordinate
`q_j=x0_j+lambda h_j`. A conditional Huber optimum solves

\[
 \int_M \psi\!\left(\frac{h_j-(x_j-x_{0j})/\lambda}{\alpha}\right)
 K\!\left(v-\frac{x-x_0}{\lambda}\right)\rho(x)\,dV(x)=0.
\]

The posterior normalizer can be dropped because it is positive and independent
of `h`. Divide by `lambda^d`, set chart coordinates `u=lambda z`, and pass to
the local limit. Gaussian tail control makes the remote chart contribution,
including its query derivative, vanish. Taylor expansion of the chart and
density, followed by dominated convergence on growing chart domains, gives
the limiting estimating equation

\[
 G_j(h_j,v)=\rho(x_0)\int_{\mathbb R^d}
 \psi\!\left(\frac{h_j-(Uz)_j}{\alpha}\right)K(v-Uz)\,dz=0.
\]

The convergence is uniform, with first derivatives, on sufficiently small
compact neighbourhoods of `(h,v)=(0,0)`. The graph chart gives
`|v-(phi(lambda z)-x0)/lambda| >= |z|-|v|`. First restrict z to a fixed large
compact set, where the chart and density expansions are uniform; the Gaussian
bound controls the complementary tails uniformly. The query
derivative differentiates `K`, not the data law or an indicator support.

For the `h_j` derivative, `psi'(r)=1{|r|<1}` almost everywhere. If row j of U
is nonzero, each limiting Huber boundary is an affine hyperplane of zero
d-dimensional measure. Within a fixed z-ball the measure of a boundary strip
of width delta is bounded by a constant times delta, uniformly over h and v
in their chosen compact neighbourhoods. Away from those strips, the perturbed
indicators converge uniformly. Remove the strips and then let delta tend to
zero to obtain uniform convergence of the integrated derivatives. If row j
of U is zero, choose `|h_j|<alpha/2`: on every fixed z-ball the Huber arguments
stay strictly in the quadratic branch for small lambda. The uniform Gaussian
tail bound handles the rest. The non-kink condition above supplies ordinary
differentiability for each finite lambda. No moving-boundary identity is used.

Set `z=U^T v+s`. Radiality makes `K(v-Uz)=K((I-P)v-Us)` even in `s`.
At `h_j=(Pv)_j`, the Huber factor is odd in `s`. Its integral is therefore
zero. Moreover,

\[
 \partial_{h_j}G_j((Pv)_j,v)=\frac{\rho(x_0)}{\alpha}
 \int 1\{|(Us)_j|<\alpha\}\,K((I-P)v-Us)\,ds>0.
\]

For a zero tangent row this indicator is identically one. For every other row
the indicated slab has positive volume and `K` is strictly positive. The
continuous positive derivative has a positive lower bound on a sufficiently
small compact v-neighbourhood. Uniform implicit-function stability therefore
supplies local roots with `h_lambda(v) -> Pv` in `C^1` near `v=0`.
Only continuity in the one-sided parameter lambda is needed, not its derivative.
Each coordinate's Huber risk is convex. A locally strictly increasing zero of
its derivative is already its unique global minimizer: a second zero would
force an intervening flat interval, contradicting local strict increase.
Thus the constructed roots are the conditional Huber optima. Since
`Q_lambda(x0+lambda v)=x0+lambda h_lambda(v)`, differentiating with respect to
the query cancels the two lambda factors:

\[
 D_w Q_\lambda(x_0)=D_v h_\lambda(0)\to P.
\]

Taking the trace yields d. The fixed positive Huber coefficient alpha changes
the slab in the derivative but not the limiting projector.

## Why the continuous source kernel with the same caps fits these conditions

In real arithmetic the audited alpha1.8 sampler draws a scalar variance `V>0`, caps it
at a finite `Vmax`, and sets `epsilon=sqrt(V) G`, with standard isotropic
Gaussian `G`. Its CMS angular interval is a closed subinterval away from the
singular endpoints. For the positive alpha/2-stable mixer, the remaining
positive angular factors are bounded above and away from zero; inverse powers
of the uncapped mixer are powers of an exponential random variable. Thus
`E[V^{-m}]` is finite for each fixed finite m, also after the upper cap.

Consequently
`K(z)=E[(2 pi V)^(-N/2) exp(-|z|^2/(2V))]` is positive and radial. The inverse
moment bounds justify differentiation and bound the density/gradient by
constants times `(1+|z|) exp(-|z|^2/(2 Vmax))`. This is an argument for the
practical clipped kernel; it does not identify that kernel with an exact
alpha-stable distribution or validate the published reverse SDE for that law.

## Limits for the intended experiment

- This is a zero-scale population statement at interior points, not a bound
  at any of the finite29 evaluation scales. Tightly wound Spiral portions and
  narrow Exp radii can require much smaller scales than a trained model resolves.
- The practical reverse sampler is separately approximate and uses its own
  radius cap. Good Response and good generation are different measurements.
- A learned network must approximate the relevant derivatives for its trace
  to inherit this result; low native loss alone does not establish that.
- The result concerns our robust-denoiser Response readout of published LIM,
  not a source-proposed LID estimator, a Full density identity, or an exact
  conditional-mean assertion for Huber regression.

Source law/loss evidence and independent generic numerical canaries are in
`../../lim_independent_audit_20260921/AUDIT.md`, `source_receipt.json`, and
`check.json`. The primary paper is [Yoon et al., NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8011b23e1dc3f57e1b6211ccad498919-Abstract-Conference.html).
