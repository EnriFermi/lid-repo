# Which curvature makes correction helpful?

Status: independent verification of the root's proposed coefficients, with
classical primary antecedents and exact-law numerical checks. This is an
interpretation tool for the current experiments, not a claim of a new
Gaussian-convolution theorem or an extension of the paper's minimal regularity.

## Scope and notation

Fix a clean **interior** point of a locally isolated smooth embedded
`d`-manifold in Euclidean `D`-space, with positive smooth density `rho` relative
to induced surface volume. For the displayed fourth-order remainders, assume
`C-infinity` geometry and density in a neighborhood, with a smooth local
cutoff and a separated far field of finite total mass. This deliberately
strong sufficient setting covers the analytic benchmark interiors; no minimal
regularity claim is made. The fixed point stays away from boundaries and
other branches on the scale sigma. The manuscript's C1 endpoint theorem alone
does **not** imply these higher-order statements.

Let `II` be the second fundamental form and **H=tr II**, not its average over
dimension. Write `S=||H||^2-||II||^2` for scalar curvature (the Euclidean Gauss
equation), `f=log rho`, and use `Delta=div grad`, so that
`Delta=sum_i partial_ii` in Euclidean coordinates. The channel is `Y=X+sigma Z`.

## Classical antecedents, not new theory

[Hein, Audibert and von Luxburg, JMLR 2007, Proposition 22](https://jmlr.csail.mit.edu/papers/volume8/hein07a/hein07a.pdf)
gives the second-order ambient-distance kernel integral, including the
surface-density Laplacian and extrinsic curvature term. With a normalized
Gaussian their constants C1=C2=1 and their kernel-curvature term is
`S_H=(−S+||H||^2/2)/2`. Their outer factor `sigma^2 C2/2` multiplies
`rho*S_H+Delta rho`, so the relative density coefficient is
`S_H/2+(Delta rho)/(2 rho)`, exactly matching the coefficient below. Their
stated density regularity is C3 and remainder O(sigma^3), so that source must
not be cited as directly granting our stronger remainder under weak assumptions.

For the denoiser interpretation,
[Brosse and Dalalyan, 2026, Section 4](https://arxiv.org/html/2607.04514v1#S4)
explicitly identifies the score's intrinsic density drift and half the traced
curvature vector in the smooth case, while treating boundary layers separately.
The local formulas below can also be derived directly as follows.

## Independent local calculation

Use orthonormal tangent graph coordinates centered at x:

\[
X(u)=x+u+\tfrac12\mathrm{II}(u,u)+O(\|u\|^3).
\]

After `u=sigma z`, the leading tangent law is standard Gaussian. At order
sigma squared the volume element contributes `||II||^2/2`; the ambient
Gaussian exponent contributes `−(||H||^2+2||II||^2)/8`; density variation
contributes `Delta rho/(2rho)`. The identity
`E||II(Z,Z)||^2=||H||^2+2||II||^2` is just Gaussian fourth moments. Therefore

\[
p_\sigma(x)=(2\pi\sigma^2)^{-(D-d)/2}\rho(x)
\left[1+\sigma^2\left(\frac{\Delta\rho}{2\rho}
+\frac{\|\mathrm{II}\|^2}{4}-\frac{\|H\|^2}{8}\right)
+O(\sigma^4)\right].
\]

The tangent numerator of the posterior mean picks up the density's linear
term; its normal numerator picks up the quadratic embedding term. Hence

\[
b_\sigma(x)-x=\sigma^2\left(\nabla_M f+\tfrac12H\right)+O(\sigma^4).
\]

The two leading vectors are orthogonal, giving the correction below. Full
can be obtained from the density's scale response. Alternatively, to avoid
silently differentiating an unspecified remainder, compute its normalized
second moment directly: for a homogeneous Gaussian polynomial Q of degree k,
`Cov(||Z||^2,Q)=k E Q`. Applying this to the quadratic amplitude, quartic
exponent, and the extra `||II(Z,Z)||^2/4` in the squared chord length gives
the same coefficient. Subtract C to obtain R:

\[
\boxed{
\begin{aligned}
R^*&=d+\sigma^2\left(\Delta_M f-\frac S2\right)+O(\sigma^4),\\
C^*&=\sigma^2\left(\|\nabla_M f\|^2+\frac{\|H\|^2}{4}\right)+O(\sigma^4),\\
F^*&=d+\sigma^2\left(\frac{\Delta_M\rho}{\rho}
+\frac{\|\mathrm{II}\|^2}{2}-\frac{\|H\|^2}{4}\right)+O(\sigma^4).
\end{aligned}}
\]

Odd powers disappear by tangent-Gaussian parity in this smooth interior
setting. Boundary truncation and unresolved branches are not covered by that
argument. Smoothness/tail hypotheses ensure the retained moment remainders;
they are not being inferred from a C1 geometric limit.

## A curvature criterion, with its limits

If `R=d+sigma^2 a+...` and `C=sigma^2 c+...`, the pointwise difference of
squared errors starts as `sigma^4 c(2a+c)`. When the leading c is positive
and `2a+c` is nonzero, its sign decides the small-noise ordering. For constant
surface density this gives

\[
\boxed{F\text{ improves on }R\text{ at leading order}
\iff \|H\|^2>\tfrac43\|\mathrm{II}\|^2.}
\]

Equality requires higher-order terms; vanishing c also needs separate analysis.
Thus curvature magnitude alone is insufficient. On a d-sphere of radius a,
`||II||^2=d/a^2` and `||H||^2=d^2/a^2`. The criterion holds for every integer
d at least2. A circular cylinder of dimension2 instead has one nonzero
principal curvature: `||H||^2=||II||^2=1/a^2`; response has zero quadratic
bias while correction creates a positive quadratic bias. The sphere and
cylinder have the **same local dimension2** but opposite orderings.

For varying density, the corresponding sign is
`2Delta f+||grad f||^2+||II||^2−3||H||^2/4`; density can change the answer
without changing the support. Neither form is a label-free selector: local
curvature and surface density are additional unknown quantities, and this
is an asymptotic rule, not a guarantee at the selected finite scale.

## Original Exp law: density nearly cancels the response curvature bias

Put `r=3exp(-u)`, `t=r^2`, `g=1+t`. Up to simultaneous orientation reversal,
the principal curvatures are `−r/g^(3/2)` and `1/(r sqrt(g))`. Thus

\[
S=-\frac2{g^2},\qquad \|H\|^2=\frac1{tg^3},\qquad
\|\mathrm{II}\|^2=\frac{1+2t+2t^2}{tg^3}.
\]

Uniform sampling of u and angle is **not** uniform surface-area sampling:
`rho proportional to 1/(r sqrt(g))`. Therefore

\[
f=u-\tfrac12\log g+\mathrm{const},\quad
\Delta_M f=-\frac{1+4t}{g^3},\quad
\|\nabla_M f\|^2=\frac{(1+2t)^2}{g^3}.
\]

The coefficients specialize to

\[
a_R=-\frac{3t}{g^3},\qquad
a_C=\frac{(1+2t)^2+1/(4t)}{g^3},\qquad
2a_R+a_C=\frac{4(t-1/4)^2+3/4+1/(4t)}{g^3}>0.
\]

So on every fixed smooth interior point of the **original** tube, sufficiently
fine resolved-scale full is worse than response. The geometric response term
`−S/2=1/g^2` is almost canceled by the original density Laplacian when the
tube is thin. Normal curvature still gives a large correction coefficient
`1/(4tg^3)`. Under the distinct uniform-area counterfactual, response's
coefficient becomes `+1/g^2`, while the same normal correction remains.

This does not contradict full's small improvement at unresolved u6 in the
finite-scale experiment: that sigma is larger than the local circular radius.
Even when sigma/r is small, the tiny R quadratic coefficient can be masked
by a quartic term. At u4 the order-sigma-squared coefficient is approximately
−.008976, but the measured scaled bias is still positive at sigma/r=.02.
The full original finite-scale reference at sigma/r about.806 must never be
replaced by this leading expansion.

## Exact-sphere strengthening checked independently

For an isolated uniformly sampled d-sphere and an on-sphere query, let
`kappa=a^2/sigma^2` and `A=I_{(d+1)/2}(kappa)/I_{(d-1)/2}(kappa)`.
Then `F=2kappa(1-A)`, `C=kappa(1-A)^2`, `R=F-C`. For d greater than2,
A solves `A'=1-A^2-dA/kappa`. Compare it with `L=1-d/(2kappa)`.
Initially A-L is positive (L is nonpositive up to kappa=d/2). At a possible
zero, `(A-L)'=d(d-2)/(4kappa^2)>0`, precluding a first downward crossing.
For d2, `A=coth(kappa)-1/kappa>L` explicitly. Thus `R<F<d` at every
finite kappa for integer d at least2: full strictly improves. This exact
statement excludes mixtures, boundaries and nonuniform spherical densities.

## Numerical coefficient check, not a new experiment campaign

Nested `experiments/response_full_local_geometry_20260907.py` checks u1/u2/u4
under the original and area-uniform laws at three decreasing scales. The
exact population quadrature differences are below `1.24e-13` in R and
`2.27e-16` in C. Coefficient residuals decrease by approximately four under
scale halving, as the next sigma-squared term predicts. Two focused tests
verify the sphere/cylinder sign contrast and original-Exp cancellations.

For example, u1 gives theoretical `(a_R,a_C)=(-.334872795,1.100792649)`;
the last two scales' Richardson check gives `(-.334872796,1.100792648)`.
At u4, the corresponding values are `(-.008975946,83.061895577)` versus
`(-.008976255,83.061895463)`, where subtraction of nearly equal R and d
amplifies double-precision quadrature error. The very thin u6 R coefficient
was not claimed numerically resolved. Raw finite-scale values remain in
`artifacts/response_full_20260907/local_geometry_expansion/exp_coefficients.json`.
