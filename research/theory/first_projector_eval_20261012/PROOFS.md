# First-projector scale selection: derivation and scope

This is a research note, not an independently refereed theorem or a validated
SDXL method. The matrix-path statements below have proofs. Their application
requires an accurate Gaussian score path and the stated local regularity.
Numerical Lanczos approximations in the accompanying code are NOT certified
operator-norm bounds or certified continuous minimizers. Literature priority of
the proposed combination has not been established.

## 1. Known Gaussian conditional-mean identity

For a probability law μ, let p_s=μ*N(0,sI) and
m_s(y)=E[X | X+sqrt(s)Z=y]. Then

    m_s=y+s grad log p_s,
    A_s=J_y m_s=I+s Hess log p_s=Cov(X|Y=y)/s.

The derivative/covariance identity is known, e.g. Dytso, Poor and Shamai,
https://arxiv.org/abs/2104.01883 . It is not claimed as a new result here.

At a regular point x of a smooth embedded manifold with positive smooth density,
A_s(x) tends to the orthogonal tangent projector P. Under sufficient local
regularity (C^6 is a convenient sufficient assumption), an isolated local chart,
and control of the remaining probability mass, the local Laplace expansion has

    A_s(x)=P+E(s),   ||E(s)|| + s||E'(s)|| = O(s).

For a fixed finite vector z, along y_s=x+sqrt(s)z the corresponding order is
O(s^(1/2)). These statements hold for fixed ambient dimension; their constants
need not be uniform in D, curvature, density derivatives or ||z||.

To see the leading term, choose local coordinates
X(u)=x+(u, (1/2)II[u,u]+O(|u|^3)) and substitute u=sqrt(s)v in the posterior
integrals. The leading tangent posterior is a unit-covariance Gaussian in v,
possibly translated by z_T; its normal fluctuations vanish after division by
sqrt(s). Consequently Cov(X|Y)/s=P+O(sqrt(s)). At y=x the odd-order terms
cancel and the error is O(s). Differentiating the localized Gaussian integrals
gives the stated derivative orders. The contribution outside the isolated
chart is exponentially small. Positivity and smoothness of the local density
are essential. Boundary points, singular intersections and fractal measures
are not covered by this argument.

## 2. Model-native reference level

Suppose the model exposes additive variances τ in [a,b], with a>0 fixed by its
training/noise specification, not fitted to the data. Define

    B_a(τ,y)=I+(τ-a) Hess log p_τ(y),  τ>a.

This is precisely the conditional-mean Jacobian for μ*N(0,aI) observed with
additional variance t=τ-a. It can also be written

    B_a(τ,y)=(a/τ)I+(1-a/τ)A_τ(y).

Thus B_a(a)=I, independent of the score value at the endpoint. This anchoring
prevents simply selecting the network's extension at zero noise.

If the provided score is instead exactly that of μ*N(0,βI) after variance τ,
where β>=0 is an unknown additional blur, put δ=a+β and t=τ-a. Then exactly

    B_δ(t,y)=δ/(t+δ) I + t/(t+δ) A_{t+δ}(y).

Neither the algorithm nor its scale criterion needs β. This is a specified
model-error class, NOT a claim that arbitrary neural errors are Gaussian blur.

## 3. The normalized projection defect

For a symmetric matrix B other than 0 or I define

    Φ(B)=||B-B²||op / (||B||op ||I-B||op).

Set Φ(0)=Φ(I)=1 by continuous extension. Submultiplicativity gives 0<=Φ<=1.
For any scalar c other than 0 or 1, Φ(cI)=1. For a nontrivial orthogonal
projector P, Φ(P)=0. Hence a uniformly weak response or a uniformly identity
response is not confused with an informative intermediate projector.

Use the FIRST local minimum of t -> Φ(B_δ(t)), starting from t=0, rather
than the global minimum over all available noise scales. A coarse scale may
become close to a different, lower-rank projector. The first-minimum result
below is about resolving the finest available tangent regime, not about
assuming that every low-defect matrix encodes the correct dimension.

## 4. Matrix-path theorem for the first minimum

Let 0<rank(P)=d<D and suppose A:(0,s0] -> Sym(D) satisfies

    A(s)=P+E(s),
    ||E(s)||+s||E'(s)|| <= C s^κ,  κ>0.

Assume there are arbitrarily small s>0 with Φ(A(s))>0. Assume enough tame
regularity to speak of a first local minimum when one exists (piecewise
analytic paths suffice). Define

    B_δ(t)=δ/(t+δ) I + t/(t+δ) A(t+δ).

For sufficiently small δ>0 the first local minimum t_δ of Φ(B_δ(t)) exists
inside (0,s0-δ), and

    t_δ -> 0,      t_δ/δ -> infinity,
    B_δ(t_δ) -> P.

Consequently, for all sufficiently small POSITIVE δ,

    tr 1_(1/2,infinity)(B_δ(t_δ)) = d.

The threshold 1/2 is fixed nearest-orthogonal-projector rounding. No curvature,
density bandwidth, dimension, or blur δ is supplied to the selector.

### Proof

Write N=I-P. Then

    B_δ(t)=P+δ/(t+δ) N + t/(t+δ) E(t+δ).

On the microscopic scale t=δu, for u in any fixed bounded interval,

    B_δ(δu)=P+(1+u)^(-1)N+R_δ(u),
    ||R_δ(u)||=O(u δ^κ),   ||R_δ'(u)||=O(δ^κ).

At R=0 the normalized defect is exactly (1+u)^(-1). The norm factors have
separated relevant eigenspaces for u>0. Their one-sided derivatives are the
extreme Rayleigh derivatives on these eigenspaces; perturbing the above
C^1 matrix path perturbs these derivatives by O(δ^κ), uniformly for u in a
bounded interval. The cancellation at u=0 is handled before differentiation:
write B=I+uC_δ(u), where

    C_δ(u)=(-N+E(δ(1+u)))/(1+u),
    Φ(B)=||C_δ(I+uC_δ)||/(||I+uC_δ|| ||C_δ||).

The active eigenvalues of C_δ are a cluster near -(1+u)^(-1) and a cluster
near zero. This expression therefore has one-sided derivatives

    d/du Φ(B_δ(δu))=-(1+u)^(-2)+O(δ^κ).

In particular it is strictly decreasing on [0,Kδ] for every fixed K, when δ
is sufficiently small. There is no first local minimum on a bounded multiple
of the blur scale.

Next fix a small s>0 for which Φ(A(s))>0. Take a trial time r_δ=sqrt(δ).
Then r_δ ->0 and δ/r_δ ->0, so B_δ(r_δ)->P and Φ(B_δ(r_δ))->0.
On the other hand Φ(B_δ(s))->Φ(A(s))>0, whereas Φ(B_δ(0))=1.
A continuous function with these three values has an interior local minimum
before s. Its FIRST local minimum is also before s. Since such s can be
arbitrarily small, t_δ ->0. The microscopic monotonicity above implies
 t_δ/δ -> infinity. Substituting in the displayed expression for B proves
B_δ(t_δ)->P. Weyl's eigenvalue inequality then puts exactly d eigenvalues
above 1/2 for all sufficiently small positive δ. QED.

The result is pointwise for each admissible distribution. It is not a uniform
finite-resolution guarantee over unbounded curvature or arbitrarily weak
additional directions. The consistency proof uses δ->0 to establish that a
finite interval of positive resolutions has the correct discrete index. It
does not establish that any particular pretrained SDXL satisfies that bound.

### Query rays and unknown blur

For an exact model, β=0 and δ=a, the theorem applies directly to the path
A(s)=A_s(x+sqrt(s)z), with κ=1/2, for each fixed finite z. For unknown β and
queries at x, the same theorem applies directly with κ=1.

For the code's noisy ray x+sqrt(τ)z and unknown β, the corresponding family
A_{t+δ}(x+sqrt(t+a)z) has uniform versions of the required boundary-layer
expansion when a/δ stays bounded below by a positive constant. This is enough
for the same proof. If β/a is allowed to diverge without control, this note
does not claim the noisy-ray first-minimum theorem as stated. The Gaussian
finite-noise result below does not have this restriction because its
conditional covariance is independent of the query location.

### Why the weak nonflatness assumption is reasonable

For proper finite-second-moment laws the positive-noise covariance path is
analytic along fixed x and smooth analytic rays. It cannot equal one fixed
nontrivial projector throughout an open interval and also tend to zero at
large noise. The explicit nonflatness condition above avoids relying on this
analytic continuation observation for arbitrary abstract matrix paths. No
assumption of equal tangent eigenvalues, spherical curvature, or polynomial
constraints is used in the matrix theorem.

## 5. Exact finite-noise theorem for arbitrary anisotropic affine Gaussians

Let μ be a Gaussian on a d-dimensional plane with strictly positive tangent
variances λ_1,...,λ_d. Add unknown isotropic blur δ>0. The reference denoiser
has tangent eigenvalues and normal eigenvalues

    b_i(t)=(λ_i+δ)/(λ_i+δ+t),     n(t)=δ/(δ+t).

Write l=min λ_i and L=max λ_i. If δ<l/3, the FIRST minimum is exactly

    t_* = sqrt(δ(δ+l)).

At this time n_*<1/3 and min b_i=1-n_*>2/3. Thus the spectral count at 1/2
is EXACTLY d, with a gap of more than 1/6 to the threshold. No upper bound on
L/l and no bound involving D is needed. The algorithm does not know δ,l,L.

Before t_*, the normal idempotency error dominates and

    Φ(t)=n(t)/max b_i(t),

which decreases strictly. The first crossover occurs when n=1-min b_i,
equivalent to t²=δ(δ+l). Immediately after the crossover,

    Φ(t)=(l+δ)(t+δ)(t+δ+L)/((t+δ+l)²(L+δ)).

Its logarithmic derivative is

    1/(t+δ)+1/(t+δ+L)-2/(t+δ+l).

This is positive at t_* when δ<l/3: t_*+δ<l, and the numerator after taking
a common denominator is (t+δ)(2l-L)+Ll>0. Therefore t_* is the first local
minimum. This theorem was independently checked numerically in 100 random
anisotropic instances; all had the stated first minimum and correct rank.

## 6. Perturbations and limitations

If at the selected population scale ||B-P||<=η<1/2, and a symmetric learned
operator obeys ||B_hat-B||<1/2-η, its spectral index is still d. This is a
finite-error, finite-noise statement, not a trace-bias approximation.

This statement protects counting AT A GOOD SCALE. It does not automatically
protect the first-minimum selector. Tiny-amplitude, high-frequency dependence
on the noise coordinate can create spurious earlier local minima. Stability
of the first minimum requires control of scale variation as well, or a suitable
strict basin/monotonicity margin. A denoising loss bound alone does not imply
these derivative controls. Symmetrizing the neural Jacobian does not enforce
the Gaussian heat-path equations. No such guarantees have been verified for
SDXL here.

A small idempotency defect or a gap around 1/2 ALONE is not a certificate of
true LID: a coarse or incorrectly learned operator may approximate a projector
of the wrong rank. The scale theorem supplies the missing identification step
under its stated assumptions.

Numerical norm estimates can also miss rare extreme eigenvalues. The code's
Krylov estimates are lower approximations to three separate norms; their
quotient is neither an upper nor a lower bound on Φ. A high-dimensional
stress-test produced wrong coarse selections for the earlier global-grid
variant at 12 and 16 Lanczos steps. These failures are preserved in the results.
The first-minimum prototype performed better on these tests, but it is still
not a certified numerical optimizer.

## 7. Relation to existing work

The denoiser/covariance identity and tangent-normal spectral separation are
known. Spectral purification via idempotency is classical in quantum chemistry:
https://journals.aps.org/pre/abstract/10.1103/PhysRevE.68.066701 .

LHSD already combines Hessian spectral filtering, SLQ and a noise-scale
diagnostic, with filter cutoff/shape and transition-margin parameters:
https://arxiv.org/html/2605.01221v2 . The candidate contribution here is the
reference-floor anchoring, normalized projector equation, first-minimum rule,
and the above recovery argument. It is NOT the observation that a denoiser
Jacobian contains tangent information, and NOT the invention of SLQ or matrix
purification. No priority claim is made for this combination.
