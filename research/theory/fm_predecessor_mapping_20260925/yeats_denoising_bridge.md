# Yeats denoising loss: exact Gaussian bridge and a sufficient consistency class

25 September 2026. Research derivation; not inserted into the manuscript.

## Question and attribution

The previous mapping correctly distinguished a clean-query denoising loss from
a fixed-observation posterior Response, but omitted a stronger finite-scale
identity. It is not necessary to leave the former outside our framework.

Primary source: [Yeats et al., v2](https://arxiv.org/html/2510.12975v2), Eq. (2),
Theorem 3.1, Remark 3.2 and Appendix A.1. They propose Gaussian denoising loss
as LID, state a small-noise averaged lower bound under local flatness/constant
density, and explain the tangent-noise mechanism. Neither the estimator nor
that geometric intuition is a new contribution of this note. The identity
below is Gaussian integration by parts (the classical denoising-risk identity),
expressed in our Full/Response notation; no priority claim is made.

## Exact finite-scale identity

Fix a clean query x in R^D and epsilon > 0. Let Z ~ N(0,I_D), Y=x+epsilon Z.
For a differentiable reconstruction b_epsilon, define

    L_epsilon(x) = E_{Z ~ N(0,I_D)} ||b_epsilon(x+epsilon Z)-x||^2 / epsilon^2,
    R_epsilon(y) = div b_epsilon(y),
    C_epsilon(y) = ||b_epsilon(y)-y||^2 / epsilon^2,
    F_epsilon(y) = R_epsilon(y)+C_epsilon(y).

For the exact Gaussian posterior mean, F and R are our Full and Response.
For a fitted denoiser, F is the corresponding algebraic Gaussian readout;
it is not automatically the density derivative of a correctly learned law.
Assume Gaussian integrability and vanishing boundary terms for the following
integration by parts; compact-support posterior means satisfy these conditions.

Put r(y)=b_epsilon(y)-y. Expansion and Gaussian integration by parts give

    L_epsilon(x)
      = E_Z [||r(Y)||^2/epsilon^2 + 2 Z dot r(Y)/epsilon + ||Z||^2]
      = E_Z [C_epsilon(Y) + 2 div r(Y) + D]
      = E_Z [2 R_epsilon(Y) + C_epsilon(Y) - D]
      = E_Z [F_epsilon(Y) + R_epsilon(Y) - D].

Here every E_Z is over the fixed distribution N(0,I_D), with x held fixed.
The equality is exact at positive epsilon. It holds for a compatible fitted
denoiser too, subject to the same analytic conditions. It does not assert
L_epsilon(x)=R_epsilon(x), F_epsilon(x), or E_Z R_epsilon(Y).

## A concrete sufficient manifold class and proof of the limit

Let M be a compact embedded C^2 d-dimensional manifold without boundary in
R^D, with positive reach, and let mu=q H^d|M be a probability measure. Assume
q is continuous and bounded above and below by positive constants on M.
Use the exact Gaussian posterior mean b_epsilon and fix x in M. Then

    (b_epsilon(x+epsilon Z)-x)/epsilon -> P_{T_x M} Z
          in L^2(Z ~ N(0,I_D)),
    L_epsilon(x) -> d.

Proof:

1. For fixed z, rescale a local graph around x by epsilon. The density and
   volume factors converge to q(x), the manifold tends to T_x M, and the
   Gaussian posterior in tangent coordinates is proportional to
   exp(-||z-u||^2/2), u in T_x M. Its mean is P_{T_x M} z. Contributions away
   from the local chart are exponentially small. Thus the first limit holds
   pointwise for every fixed z. This uses the manuscript's rescaled-posterior
   construction at shifted argument z, not merely its derivative at zero.

2. Choose a fixed tube radius r smaller than half the reach. For y in that
   tube, let p=pi_M(y) be its unique nearest point. Positive reach implies
   uniform constants c,C>0 such that, for u in M,

       c ||u-p||^2 <= ||y-u||^2-||y-p||^2 <= C ||u-p||^2.

   Uniform local volume bounds, the positive lower/upper density bounds and
   Gaussian integration then give

       E_{U ~ p_epsilon(.|Y=y)} ||U-p|| <= C_1 epsilon,
       ||b_epsilon(y)-p|| <= C_1 epsilon.

   In particular, when y=x+epsilon z and ||epsilon z||<r, the nearest-point
   property gives ||p-x|| <= 2 epsilon ||z||, so

       ||b_epsilon(x+epsilon z)-x||/epsilon <= C_1+2||z||.

   This is a square-integrable Gaussian majorant. Dominated convergence
   applies on these growing sets of z.

3. On ||Z||>=r/epsilon, compactness and the convex-hull property of posterior
   means bound the remaining squared error expectation by

       diam(M)^2 / epsilon^2 * P_{Z ~ N(0,I_D)}(||Z||>=r/epsilon) -> 0.

   The projected-noise second moment on the same tail also vanishes. This
   proves L^2 convergence and hence L_epsilon(x)->E_Z ||P_T Z||^2=d.

These conditions are sufficient, not claimed minimal. For noncompact supports
or only pointwise tangent hypotheses, a suitable shifted-kernel/tail condition
must replace the uniform tube/compact-tail argument. The existing clean-query
Response theorem alone is not a proof of this averaged statement.

The same Gaussian local posterior moments also yield, for fixed z,

    R_epsilon(x+epsilon z) -> d,
    C_epsilon(x+epsilon z) -> ||P_{T_x M perpendicular} z||^2.

Thus correction does NOT tend to zero along a general noisy query at distance
of order epsilon. Its limiting noise average is D-d. The finite-scale identity
then has the correct geometric balance 2d+(D-d)-D=d; replacing Full and Response
by their clean-query limits inside that identity would be incorrect.

## Learned denoisers

Let delta_epsilon = b_hat_epsilon-b_epsilon and put

    a_epsilon(x) =
      (E_{Z ~ N(0,I_D)} ||delta_epsilon(x+epsilon Z)||^2 / epsilon^2)^(1/2).

The triangle inequality for the L^2 norm yields

    |sqrt(L_hat_epsilon(x))-sqrt(L_epsilon(x))| <= a_epsilon(x).

Therefore a_epsilon(x)->0 is sufficient to transfer consistency. This is a
neighborhood prediction-error requirement, unlike Response's derivative-error
requirement. It does not follow just from a small global training loss.

## Limits of a non-Gaussian extension

The displayed finite-scale bridge uses the Gaussian integration-by-parts
identity. It must not be asserted unchanged for arbitrary noise. A general
noise law changes the score/Stein operator, and an ordinary squared denoising
loss need not have dimension as its limit without extra noise structure and
normalization. The generic non-Gaussian Response theorem remains broader.

## Numerical algebra checks

Used 120-node probabilists' Gauss-Hermite quadrature per coordinate (SciPy
roots_hermitenorm), no learned model or training. For uniform data on the unit
circle in R^2 the exact Gaussian posterior mean is

    b_epsilon(y) = [I_1(k)/I_0(k)] y/||y||, k=||y||/epsilon^2,

with ratio evaluated using scaled Bessel functions scipy.special.ive. Its
Response is (1-||b_epsilon(y)||^2)/epsilon^2. At x=(1,0):

| epsilon | denoising loss | E_Z[Full(Y)+Response(Y)-2] | absolute discrepancy |
|---|---:|---:|---:|
| 0.500 | 1.0987581734 | 1.0987581734 | 1.08e-11 |
| 0.300 | 1.0614588135 | 1.0614587730 | 4.05e-8 |
| 0.150 | 1.0119565891 | 1.0119565891 | 7.16e-13 |
| 0.075 | 1.0028530662 | 1.0028530662 | 1.42e-14 |

For the arbitrary scalar reconstruction b(y)=tanh(y)+0.2y, x=0.4,
epsilon=0.7, both sides are 0.803635653782 (difference 7.77e-16).
These are quadrature checks of the formula, not empirical evidence for a new
estimator or a substitute for the proof above.

## Editorial implication

The current paper can connect Yeats DSM explicitly through the exact
noise-averaged Full+Response identity and a separately stated smooth-manifold
corollary. Credit the Gaussian estimator and tangent-noise interpretation to
Yeats, and the algebra to Gaussian integration by parts. Do not claim that all
FM diagnostics are pointwise Response, or that this Gaussian calculation
establishes consistency for arbitrary kernels. No manuscript changes made.
