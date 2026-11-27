# Convergence rates of Response and Full on smooth manifolds

**Status:** a separate mathematical analysis for the author, 2026-09-24.
The material has not been added to the paper. Below is a finite-order derivation for
isotropic Gaussian noise and the exact posterior, with a numerical check of the
coefficients. This is not a statement about the error of a trained model and not a claim
of novelty for the known expansions of the Gaussian integral operator.

Question: can one obtain a class of distributions on which the correction
improves the order of convergence to LID, thereby admitting a larger noise scale?
Yes: under an explicit condition that cancels the quadratic term, Full has error
O(ε⁴), whereas Response has Θ(ε²). For an arbitrary smooth distribution both
typically have O(ε²); continuity of the density alone does not fix any general power.

## 1. Model and exact quantities

Let M ⊂ Rᴰ be a d-dimensional embedded manifold without boundary,
μ = p dvol_M, X ∼ μ, Z ∼ N(0,I_D), with X and Z independent, and
Y_ε = X + εZ. Denote by ρ_ε the density of Y_ε with respect to volume in Rᴰ.
Fix the query point x on M, where p(x)>0; the LID at this point equals d.

Denote the conditional mean
\[
b_\varepsilon(x)=\mathbb E_{X\sim\mu(\cdot\mid Y_\varepsilon=x)}[X]
\]
and the three population readouts:
\[
R_\varepsilon(x)=\operatorname{tr}Jb_\varepsilon(x),\qquad
F_\varepsilon(x)=D+\varepsilon\partial_\varepsilon\log\rho_\varepsilon(x),
\qquad C_\varepsilon=F_\varepsilon-R_\varepsilon.
\]
For Gaussian noise the following identities are exact:
\[
R_\varepsilon(x)
=\varepsilon^{-2}\operatorname{tr}
\operatorname{Cov}_{X\sim\mu(\cdot\mid Y_\varepsilon=x)}(X),
\]
\[
F_\varepsilon(x)
=\varepsilon^{-2}\mathbb E_{X\sim\mu(\cdot\mid Y_\varepsilon=x)}
[\|X-x\|^2],\qquad
C_\varepsilon(x)=\varepsilon^{-2}\|b_\varepsilon(x)-x\|^2.
\]
It is precisely these moments that are expanded below. The derivative of the unknown
O(ε⁴) remainder is not used: that would require a separate justification.

## 2. General estimate with explicit coefficients

A sufficient class for the following statement: M is compact, without boundary,
of class C⁶; p ∈ C⁴(M), p ≥ p_min > 0, and the integral of p over M equals 1.
For constants uniform over the class of manifolds we additionally fix
a common radius of the normal graphs, bounds on their C⁶ norms and on the C⁴ norms of the
density, as well as p_min, d and D. For one fixed compact M these
local geometric bounds can be chosen uniformly in x.

Let II_x be the second fundamental form and
\[
H(x)=\sum_{i=1}^{d}\mathrm{II}_x(e_i,e_i),\qquad
\|\mathrm{II}_x\|^2=\sum_{i,j=1}^{d}\|\mathrm{II}_x(e_i,e_j)\|^2.
\]
Here H is the **trace**, not the mean-curvature vector averaged over d.
The operators ∇_M and Δ_M act along M; the sign of the Laplacian is chosen as
Δ_M = div_M grad_M, i.e. on the plane it is the sum of the second derivatives.

Introduce
\[
A(x)=\frac{\Delta_M p(x)}{p(x)}
      +\frac12\|\mathrm{II}_x\|^2-\frac14\|H(x)\|^2,
\qquad
Q(x)=\|\nabla_M\log p(x)\|^2+\frac14\|H(x)\|^2\ge0.
\]
Then there exist ε₀>0 and K<∞ such that, uniformly in x∈M and
0<ε≤ε₀:
\[
\boxed{\begin{aligned}
|F_\varepsilon-d-\varepsilon^2A|&\le K\varepsilon^4,\\
|C_\varepsilon-\varepsilon^2Q|&\le K\varepsilon^4,\\
|R_\varepsilon-d-\varepsilon^2(A-Q)|&\le K\varepsilon^4.
\end{aligned}}
\tag{1}
\]
In particular, both readouts are O(ε²) if no additional
conditions are imposed. The constant K depends on the stated geometric and density
bounds: it is not a universal constant for arbitrary images or dimensions.

The Gauss equation Scal_M = ||H||² − ||II||² gives a compact form of the
Response coefficient:
\[
A-Q=\Delta_M\log p-\tfrac12\mathrm{Scal}_M.
\tag{2}
\]

### Derivation of the coefficients and of the remainder

Move x to the origin and write M as a normal graph
u ↦ (u,h(u)), where h(0)=Dh(0)=0 and
\[
h(u)=\tfrac12\mathrm{II}_x(u,u)+O(\|u\|^3).
\]
In these coordinates the first derivative of the metric at the origin vanishes,
so the trace of the Hessian of p at the origin coincides with Δ_M p(x).
Set u=εw and W∼N(0,I_d). After the standard Gaussian factor is extracted, the weight of the
local integral has the expansion
\[
1+\varepsilon\nabla_M\log p(x)\cdot w
 +\varepsilon^2 q_2(w)+\varepsilon^3q_3(w)
 +O\bigl(\varepsilon^4 P(w)\bigr),
\]
where q₃ is odd, P has finite Gaussian moments, and
\[
q_2(w)=\frac{\operatorname{Hess}_M p(x)[w,w]}{2p(x)}
 +\frac12\sum_i\|\mathrm{II}_x(w,e_i)\|^2
 -\frac18\|\mathrm{II}_x(w,w)\|^2.
\tag{3}
\]
The three terms come, respectively, from the density, the area of the graph and the
Gaussian factor exp(−||h(εw)||²/(2ε²)). Odd polynomials
integrate to zero over a symmetric local domain.

The expansion is understood after integration against the Gaussian weight. To
control the remainder, we split the local domain into ||w||≤ε^(−γ), with a small
fixed γ>0, and its complement. In the first domain the Taylor remainders are
bounded by ε⁴ times integrable polynomials; in the second the Gaussian
tail is smaller than any required power of ε. The contribution outside the normal graph
is exponentially small thanks to the fixed positive distance
from x. Compactness and the common bounds make the estimates uniform.

The Gaussian moments give
\[
\mathbb E_{W\sim N(0,I_d)}[\|\mathrm{II}_x(W,W)\|^2]
=\|H\|^2+2\|\mathrm{II}\|^2,
\]
\[
\mathbb E_{W\sim N(0,I_d)}[q_2(W)]
=\frac{\Delta_M p}{2p}+\frac14\|\mathrm{II}\|^2-\frac18\|H\|^2
=\frac A2.
\]
Consequently, the normalizing integral has the form
\[
\rho_\varepsilon(x)
=(2\pi)^{-(D-d)/2}\varepsilon^{d-D}p(x)
 [1+\tfrac12 A(x)\varepsilon^2+O(\varepsilon^4)].
\tag{4}
\]

To obtain Full without formally differentiating the remainder, we expand the
numerator of its exact second moment. The additional factor equals
\[
\frac{\|(\varepsilon w,h(\varepsilon w))\|^2}{\varepsilon^2}
=\|w\|^2+\frac{\varepsilon^2}{4}\|\mathrm{II}_x(w,w)\|^2
 +\text{odd term of order }\varepsilon^3+O(\varepsilon^4P(w)).
\]
After division by the normalization, the coefficient of ε² equals
\[
\operatorname{Cov}_{W\sim N(0,I_d)}(\|W\|^2,q_2(W))
 +\frac14\mathbb E_{W\sim N(0,I_d)}[\|\mathrm{II}_x(W,W)\|^2].
\]
For a homogeneous polynomial P_m of degree m, Gaussian integration by
parts gives
\[
\mathbb E_{W\sim N(0,I_d)}[(\|W\|^2-d)P_m(W)]
=m\mathbb E_{W\sim N(0,I_d)}[P_m(W)].
\]
Applying this separately to the quadratic and quartic parts of (3), we obtain
exactly A. The remainder of the second moment after division is O(ε⁴).

Similarly for the first moment:
\[
b_\varepsilon(x)-x
=\varepsilon^2\left(\nabla_M\log p(x)+\tfrac12 H(x)\right)
 +O(\varepsilon^4).
\tag{5}
\]
The gradient vector is tangent and H is normal, so the squared norm of (5),
divided by ε², gives ε²Q+O(ε⁴). Subtracting C from F completes (1).

## 3. When the correction accelerates convergence

At a fixed point x, two conditions suffice:
\[
\boxed{A(x)=0,\qquad Q(x)>0.}
\tag{6}
\]
Then
\[
F_\varepsilon(x)-d=O(\varepsilon^4),\qquad
R_\varepsilon(x)-d=-Q(x)\varepsilon^2+O(\varepsilon^4)
                 =-\Theta(\varepsilon^2).
\]
This is an improvement of the order, not only of the coefficient. On a domain U the result
is uniform if A≡0 on U and Q≥q₀>0 there.

Condition (6) expresses a specific balance of density and geometry:
\[
\Delta_M p+
\left(\tfrac12\|\mathrm{II}\|^2-\tfrac14\|H\|^2\right)p=0.
\tag{7}
\]
This is an additional condition, not a consequence of smoothness. If only |A|≤η,
then the useful estimate
\[
|F_\varepsilon-d|\le\eta\varepsilon^2+K\varepsilon^4
\]
is retained, but with nonzero A the asymptotic order generally remains second.
If Q>0, Full has a leading coefficient of smaller modulus than Response
exactly when A<Q/2: this is the comparison |A|<|A−Q|, not a guarantee of fourth order.

## 4. Classes and examples, not just one lucky point

**Uniform two-dimensional sphere.** On S²_a: ||II||²=2/a²,
||H||²=4/a², A=0, Q=1/a². Therefore R−2=−ε²/a²+O(ε⁴), F−2=O(ε⁴).
In fact, Full is more accurate here than any power:
\[
F_\varepsilon=2-\frac{4\kappa}{e^{2\kappa}-1},\qquad
\kappa=a^2/\varepsilon^2.
\]

**Products of two-dimensional spheres.** For
\[
M=S^2_{a_1}\times\cdots\times S^2_{a_k}\subset\mathbb R^{3k}
\]
with the uniform product measure and isotropic independent Gaussian noise,
the posterior factorizes and the readouts add up. Therefore on all of M,
of dimension d=2k,
\[
R_\varepsilon-d=-\varepsilon^2\sum_j a_j^{-2}+O(\varepsilon^4),\qquad
F_\varepsilon-d=-\sum_j\frac{4a_j^2/\varepsilon^2}
                                  {e^{2a_j^2/\varepsilon^2}-1}.
\]
This is a class of compact smooth manifolds without boundary with acceleration at all
points, for any k≥1 and positive radii. For fixed k and
radii in the interval [a_min,a_max], a_min>0, the estimates are uniform over the class.

**What changes under averaging.** If A≡0 and Q≥q₀>0 on all of M, then the
uniform estimates give MAE and RMSE of order O(ε⁴) for Full versus Θ(ε²)
for Response, when the query points are distributed as X∼μ. The corresponding
MSE have orders O(ε⁸) and Θ(ε⁴).

On a product of two-dimensional spheres there is a broader but weaker fact:
for any positive C⁴ density p, not necessarily uniform,
the geometric part of A vanishes identically. Therefore
\[
\mathbb E_{X\sim p\,d\mathrm{vol}_M}[F_\varepsilon(X)-d]
=\varepsilon^2\int_M\Delta_Mp\,d\mathrm{vol}_M+O(\varepsilon^4)
=O(\varepsilon^4),
\]
\[
\mathbb E_{X\sim p\,d\mathrm{vol}_M}[R_\varepsilon(X)-d]
=-\varepsilon^2\left(
\mathbb E_{X\sim p\,d\mathrm{vol}_M}[\|\nabla_M\log p(X)\|^2]
+\sum_j a_j^{-2}\right)+O(\varepsilon^4).
\]
This is an acceleration of the mean **signed bias**: the local errors of Full can
cancel each other. It does not mean an acceleration of MAE or RMSE for
nonuniform p; their leading coefficients generally remain nonzero.

**A more general local class.** Condition (7) can be imposed in a neighbourhood
of the query; outside it, the density and geometry can be extended smoothly with control of
the tails. On the plane, Δp=0 with ∇p≠0 suffices: for example, a positive
affine density on a neighbourhood. To construct a probability density,
it is extended smoothly with decay outside this neighbourhood; a positive
nonconstant affine density on all of Rᵈ is not assumed.

**Uniform surfaces in R³.** At a point with principal curvatures k₁,k₂:
\[
R_\varepsilon-2=-k_1k_2\varepsilon^2+O(\varepsilon^4),\quad
C_\varepsilon=\tfrac14(k_1+k_2)^2\varepsilon^2+O(\varepsilon^4),
\]
\[
F_\varepsilon-2=\tfrac14(k_1-k_2)^2\varepsilon^2+O(\varepsilon^4).
\]
When k₁ and k₂ are close, Full can greatly reduce the error coefficient;
for k₁=k₂≠0 the order improves. Near cylindrical geometry k₂=0
the opposite happens: Response has O(ε⁴), Full has Θ(ε²).

**Counterexample to general acceleration.** On a uniform smooth curve
Scal_M=0, so R−1=O(ε⁴), whereas for nonzero curvature κ_g
F−1=κ_g² ε²/4+O(ε⁴). Consequently, no theorem "Full is faster
on all smooth manifolds with smooth density" is possible.

## 5. What can be said under continuity alone

Smoothness of M does not replace smoothness of p. Already on the line, take
\[
p(u)\propto e^{-u^2/2}(1+c|u|^\alpha),\qquad c>0,\quad 0<\alpha<2,
\]
and the query x=0. This is a positive continuous density on a smooth support.
By symmetry b_ε(0)=0, hence C_ε(0)=0 for every ε.

Let v=ε²/(1+ε²) and
m_α=E_{G∼N(0,1)}[|G|^α]. Direct integration gives
\[
R_\varepsilon(0)=F_\varepsilon(0)
=\frac{1}{1+\varepsilon^2}
 \frac{1+c(\alpha+1)m_\alpha v^{\alpha/2}}
      {1+c m_\alpha v^{\alpha/2}},
\]
therefore
\[
R_\varepsilon(0)-1=F_\varepsilon(0)-1
=c\alpha m_\alpha\varepsilon^\alpha+o(\varepsilon^\alpha).
\]
Choosing α arbitrarily small rules out any universal positive
power of convergence for the class of all continuous densities. And the correction
in this example cannot accelerate convergence at all, since it is zero.

If p belongs to a fixed class C^{0,α}, 0<α≤1, then local
moment estimates give |R−d|+|F−d|≤K(ε^α+ε²), under the standard uniform
geometric bounds and p_min>0. The expansion (1) with O(ε⁴) requires
the stronger assumptions stated in Section 2.

## 6. Consequence for the admissible ε

On the cancellation domain A=0, Q≥q₀>0 and under common remainder bounds:
\[
|F_\varepsilon-d|\le K\varepsilon^4,\qquad
|R_\varepsilon-d|\ge\tfrac12q_0\varepsilon^2
\]
for sufficiently small ε. Also |R−d|≤K_R ε² for some K_R.
For a required accuracy δ>0 it suffices to choose
\[
\varepsilon_R\le(\delta/K_R)^{1/2},\qquad
\varepsilon_F\le(\delta/K)^{1/4}
\]
to control the population bias, together with the condition ε≤ε₀. For Response
the lower bound on the error also requires ε≤(2δ/q₀)^{1/2}; for Full the
fourth-order estimate gives a sufficient, but not necessarily maximal, scale.
This is a comparison after the units of the geometric scale are fixed, not a
numerical rule for choosing ε without knowledge of K, K_R and ε₀. If Full has an even
smaller error, as on the sphere, the admissible scale can be even larger.

For inexact cancellation it suffices that
ηε²+Kε⁴≤δ. For K>0 an explicit sufficient bound is:
\[
\varepsilon^2\le\frac{\sqrt{\eta^2+4K\delta}-\eta}{2K},
\qquad \varepsilon\le\varepsilon_0.
\]

## 7. Error of a trained model

Suppose that at the point under consideration
\[
\widehat b=b+e,\qquad \|e\|\le\eta_b(\varepsilon),\qquad
|\operatorname{tr}J\widehat b-\operatorname{tr}Jb|
 \le\eta_J(\varepsilon).
\]
For the Gaussian readout
\[
|\widehat F-d|\le |F-d|+\eta_J
 +\frac{2\|b-x\|\eta_b+\eta_b^2}{\varepsilon^2}.
\]
From (5), ||b−x||≤Lε², therefore
\[
|\widehat F-d|\le |F-d|+\eta_J+2L\eta_b
 +\eta_b^2/\varepsilon^2.
\tag{8}
\]
For Response, |R̂−d|≤|R−d|+η_J suffices. A larger ε reduces the explicit
factor 1/ε² for a fixed bound η_b, which mathematically explains the
potential gain. But in a real network η_b and η_J themselves depend on ε;
an improvement of the population bias does not prove an improvement of the final error.

## 8. Verification and literature

`check_rates.py` independently integrates the posterior on six smooth
two-dimensional graphs in R³ without boundary, with a positive normalizable density
relative to area. Four scales ε=0.1,0.05,0.025,0.0125 are used,
and two Gauss–Hermite quadratures of order 96 and 144 in each coordinate.
This is not a random sample, not a trained model and not a benchmark.

The graphs are given by
\[
y(u)=(u_1,u_2,\tfrac12(k_1u_1^2+k_2u_2^2)),\qquad
p(y(u))\propto\exp\left(g\cdot u+\tfrac12\sum_i a_i u_i^2
                                  -0.05\|u\|^4\right),
\]
where p is the density relative to the area of the graph, and the query is x=(0,0,0).
The quartic decay ensures normalizability and control of the tails;
what is checked are the local coefficients, not the compactness of these examples.
The figure shows the following three cases:

| Case | (k₁,k₂) | g | (a₁,a₂) | Observed orders R / F |
| --- | --- | --- | --- | --- |
| Umbilic paraboloid | (1,1) | (0,0) | (0,0) | 2.002 / 3.993 |
| Plane with nonuniform density | (0,0) | (0.6,−0.3) | (−1,−1) | 2.000 / 2.000 |
| Parabolic cylinder | (1,0) | (0,0) | (0,0) | 3.996 / 1.990 |

The observed order is log₂ of the ratio of absolute errors at the two last
scales, 0.025 and 0.0125. In the plot the smaller ε is on the left;
a steeper slope means faster decay of the error.

The umbilic paraboloid and the density/curvature cancellation example show
Full orders of about 3.99 with Response orders of about 2.00. The cylindrical graph
shows the reverse orders. All ε² coefficients agree with (1).
Quadrature accuracy, remainders, parameters and observed orders are stored
in `rate_checks.json`; the visualization is `rates.pdf` / `rates.png`.
Corrections that are zero at rounding level are not used for estimating the order.
The numerical check confirms the computations, while the general estimate follows from the
local derivation above.

The connection with the known literature was checked against primary sources:

- [Vaughn, Berry, Antil, *Diffusion Maps for Embedded Manifolds with Boundary*](https://arxiv.org/html/1912.01391v2#S1.E3),
  formula (1.3): the local integral operator has a quadratic term
  with density and geometry and a fourth-order remainder in the interior.
- [Liou, Lu, *Asymptotic Expansion of the Gaussian Integral Operators*](https://arxiv.org/html/2506.13238v1#S3),
  end of Section 3: an explicit first coefficient in terms of the mean and scalar
  curvature. The comparison requires the substitution of their parameter t=ε²/2,
  H_here=d H_paper and the opposite sign of the Laplacian. The authors treat the full series
  under analytic assumptions; here only a
  finite order is derived, with the explicit assumptions of Section 2.

The Response and correction formulas, the cancellation criterion and the comparison of the admissible
ε above are obtained in the notation of our readout from the exact posterior moments.
They do not transfer automatically to Student/logistic kernels: those have different
moment coefficients and separate requirements on the tails.

## 9. How special the acceleration is: clarification after the author's question

The improvement of the order ε²→ε⁴ requires the exact equality A=0. Presenting
products of spheres as confirmation of a broad, robust acceleration would
be too strong an interpretation: these examples prove the possibility,
but not the typicality, of the effect.

### Instability under arbitrary changes of the density

On a fixed M, change the density:
\[
p_\delta=\frac{p\,e^{\delta f}}{\int_M p\,e^{\delta f}\,d\mathrm{vol}_M},
\qquad f\in C^\infty(M).
\]
Then the exact change of the quadratic coefficient equals
\[
A_\delta=A+\delta(\Delta_M f+2\nabla_M\log p\cdot\nabla_M f)
               +\delta^2\|\nabla_M f\|^2.
\]
At any chosen point x one can take a smooth local function f with
∇f(x)=0 and Δf(x)≠0. If A(x)=0, then A_δ(x)=δΔf(x)≠0 for δ≠0,
while Q_δ(x)=Q(x). The perturbation of p can be made arbitrarily small
in the C⁴ norm; positivity is preserved. Consequently, the property
Full−d=O(ε⁴) at x has no open neighbourhood among all positive
smooth densities on a fixed M. The acceleration can persist
in a specially restricted class, but not under arbitrary small
changes of the density.

### Rigidity for compact surfaces in R³

Let M be a compact connected smooth surface without boundary in R³,
p>0 smooth, and A≡0 on M. Then
\[
\Delta_M p+\tfrac14(k_1-k_2)^2p=0.
\]
Integrating over M and using the absence of boundary, we obtain
\[
0=\int_M\Delta_M p\,d\mathrm{vol}_M
 =-\tfrac14\int_M(k_1-k_2)^2p\,d\mathrm{vol}_M.
\]
Positivity of p forces k₁=k₂ everywhere. Hence M is totally umbilic
and therefore a round sphere. Moreover, Δ_M p=0 on a compact
connected M forces p to be constant. Thus, in this natural
class, acceleration of Full to O(ε⁴) **at all points** indeed reduces
to the uniform sphere. The classification of compact umbilic surfaces
is also given in [Liou–Lu, Section 4](https://arxiv.org/html/2506.13238v1#S4);
the step with an arbitrary positive p above follows from integrating (7).
This statement does not classify manifolds of other dimensions or
codimensions and does not exclude acceleration at individual points.

### A stable class with an improvement of the coefficient, not of the order

Let p be uniform on a smooth compact strictly convex surface
without boundary in R³, with principal curvatures satisfying
\[
0<k_1,k_2,\qquad \frac12\le\frac{k_1}{k_2}\le2.
\]
This is not an equality of curvatures: different shapes with comparable
principal curvatures are allowed. Under the assumptions and units of Section 2:
\[
\lim_{\varepsilon\downarrow0}
\frac{|F_\varepsilon(x)-2|}{|R_\varepsilon(x)-2|}
=\frac{(k_1-k_2)^2}{4k_1k_2}\le\frac18.
\]
Thus the leading absolute error of Full is at least eight times
smaller. Under uniform remainder bounds and positive lower bounds on the curvature
this is a uniform asymptotic comparison. The fourth-order remainders enter
as an O(ε²) addition to the error ratio, so no exact
eightfold guarantee at any finite ε is claimed.

A broader improvement condition: 3−2√2<k₁/k₂<3+2√2. If it holds
with a uniform strict margin, the advantage is stable under small changes of the
geometry and under small nonuniformity of the density in the C² norm, provided
smoothness control for the remainders is kept. The specific constant 1/8 may then
change, but the strict advantage persists.

For uniform hypersurfaces of any dimension, the same conclusion about a
smaller leading coefficient holds when
\[
\|H\|^2>\tfrac43\|\mathrm{II}\|^2.
\]
This is a sufficient strict geometric inequality. It follows from
|A|<|A−Q| and admits open classes of geometries; it does not promise a change of
order. A smaller error constant also admits a larger ε at
fixed accuracy, so for the practical argument it is not necessary to
prove fourth order specifically.
