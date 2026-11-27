# Beta fixed-alpha residual-dilation Full: valid finite-scale construction

Prepared2026-09-21 in response to the author's request to complete Full from all six retained checkpoints. No fitting, GPU or benchmark/model inference was performed for this mathematics check. The method below changes the **declared density derivative**, not the model, loss or weights. It is a concrete route beyond the earlier native-alpha obstruction.

**Result:** the proposed residual dilation has a valid local density-slope identity at dilation1, even with a clean-dependent residual law. For ideal Beta its ordinary score closes in the posterior mean, so all components are available from the retained head and its spatial trace. A fresh correlated-mixture calculation verifies the identity and density finite differences at all29 native times. Source Gamma-floor effects on the continuous density at bounded clean queries have a uniform negligible bound, despite potentially substantial unconditional first-Gamma clipping. Exact half-ratio atoms are a separate guarded exception. This does not prove a small-noise LID limit or turn the readout into a derivative along native time.

## Density family and exact derivative

Let `X` be the bounded clean coordinate in `[.4,.9]^D`, `D=784`. Fix one native anchor `alpha`, keep `eta=10000`, and let `W` have the corresponding conditional Beta observation law in canonical mean coordinates:

\[
 Z_i\mid X=u\sim\mathrm{Beta}(\eta\alpha u_i,\eta-\eta\alpha u_i),
 \qquad W=Z/\alpha.
\]

The published KLUB conditional-mean target and retained source interface are unchanged. See [Beta Diffusion, Lemmas3 and5](https://papers.nips.cc/paper_files/paper/2023/file/5fe1b43c882d746c187456eb4c8cdf52-Paper-Conference.pdf) and the [source audit](beta_audit.md). The following dilation/readout is our explicit construction.

For the fixed anchor define

\[
 Y_\varepsilon=X+\varepsilon(W-X),\qquad
 k_\varepsilon(y\mid u)=\varepsilon^{-D}
 k_\alpha\!\left(u+\frac{y-u}{\varepsilon}\mid u\right),
 \qquad p_\varepsilon(y)=\int k_\varepsilon(y\mid u)\mu(du).
\]

This scales the residual about each fixed clean value. It does **not** require the residual distribution to be independent of that value. At `epsilon=1`, `p_epsilon` is the original ideal Beta canonical marginal. Define Full at that point by

\[
 F^{\mathrm{dil}}_\alpha(y)
 =D+\left.\partial_{\log\varepsilon}\log p_\varepsilon(y)\right|_{\varepsilon=1}.
\]

Write `Q(y)=E[X|W=y]`, `s(y)=grad_y log p_1(y)`, and
`s_c(y|u)=grad_y log k_alpha(y|u)`. Direct differentiation gives

\[
 \left.\partial_{\log\varepsilon}\log k_\varepsilon(y\mid u)\right|_1
 =-D-(y-u)^\top s_c(y\mid u).
\]

Taking the posterior expectation,

\[
 F^{\mathrm{dil}}_\alpha(y)
 =\mathbb E[(X-y)^\top s_c(y\mid X)\mid W=y].
\]

Differentiating the posterior mean separately yields

\[
 \operatorname{tr}D Q(y)
 =\mathbb E[X^\top s_c(y\mid X)\mid W=y]-Q(y)^\top s(y).
\]

Therefore

\[
 \boxed{F^{\mathrm{dil}}_\alpha(y)
 =\operatorname{tr}DQ(y)+(Q(y)-y)^\top s(y).}
\]

The plus sign is required. The proof explicitly allows heteroscedastic and otherwise clean-dependent kernels. Its applicability here comes from the newly defined conditional dilation, not from treating native Beta time as an additive fixed-shape clock.

## Bounded support does not invalidate the local calculation

For any clean and query coordinates `u,y in [.4,.9]` and `epsilon in [.9,1.1]`,

\[
 u+(y-u)/\varepsilon\in[0.344444\ldots,0.955555\ldots].
\]

For every original alpha, indeed for `alpha in [2.25e-6,1]`, the corresponding Beta argument lies strictly inside `(0,1)`. Thus the moving support boundary does not cross any query in this neighborhood. On this compact clean support and epsilon neighborhood, the ideal Beta density and its needed derivatives have finite uniform bounds. Differentiation under the clean-law integral is justified locally at1. This argument does not rely on behavior at the Beta support faces in a separate small-noise limit.

At fixed alpha, the conditional standard deviation is

\[
 \mathrm{sd}(Y_{\varepsilon,i}\mid X=u)
 =\varepsilon\sqrt{\frac{u_i(1-\alpha u_i)}{\alpha(\eta+1)}}.
\]

Hence epsilon is a genuine uniform physical dilation of the conditional residuals. The native fixed-eta resolution floor vanishes as epsilon tends to0 in this **auxiliary** family. The network need only supply its posterior/score at epsilon1 for the local identity. This is not a claim that the network was trained over epsilon, nor a proof that the entire family satisfies the manuscript's tangent-integrability assumptions: small Beta shapes and support-face singularities still need separate analysis. No asymptotic LID theorem is claimed by this check.

## Computable ideal-Beta score

For `a_i=eta*alpha*u_i`, `b_i=eta-a_i`, the canonical conditional score is affine in the clean value. Its posterior expectation gives

\[
 s_i(y)
 =\frac{\eta\alpha(Q_i(y)-y_i)+2\alpha y_i-1}
 {y_i(1-\alpha y_i)}.
\]

This is evaluated in FP64 scalar arithmetic using the actual FP32 neural output/query and effective alpha. The retained64-probe trace is only the trace component; the score correction must be newly computed. All29 anchors get a Full-specific holdout selection. Retained weights approximate the population mean; the identity is a population-identity plug-in, not a guarantee that an arbitrary learned head describes an exactly normalized density.

This is inexpensive: one ordinary posterior-mean forward pass per point and anchor suffices for the correction, while the already retained Response trace is reused. No coordinate tilts, new posterior-moment head, density-normalization integral or new training is required. This is possible precisely because the new derivative direction differs from the native-alpha/eta directions considered in `beta_audit.md`.

## Quantified Gamma-floor effect at these queries

The source training corruption floors both independent Gamma values at `c=float32.tiny` before forming their log-ratio. We analyze the continuous, real-arithmetic interpretation of this explicit floor. Floating-point random-number generation, shape rounding and neural arithmetic remain separate numerical approximations.

For one coordinate, let `G1~Gamma(a,1)`, `G2~Gamma(b,1)`, `a+b=eta` and `z=max(G1,c)/(max(G1,c)+max(G2,c))`. Denote the ideal Beta density by `f(z)`, lower Gamma CDF by `P`, and upper Gamma CDF by `Q`. The both-unclipped contribution is exactly

\[
 f(z)\,Q\!\left(\eta,\frac{c}{\min(z,1-z)}\right).
\]

When `z<1/2`, the one-clipped contribution is

\[
 P(a,c)\frac{[c(1-z)/z]^{b-1}e^{-c(1-z)/z}}{\Gamma(b)}\frac{c}{z^2}.
\]

Using `P(a,c)<=c^a/Gamma(a+1)`, its ratio to the ideal Beta density is at most

\[
 \frac{(c/z)^\eta}{a\Gamma(\eta)}.
\]

For `z>1/2`, exchange `z,a` with `1-z,b`. The missing both-unclipped fraction is at most `[c/min(z,1-z)]^eta/Gamma(eta+1)`. These are relative-density bounds, not unconditional clipping probabilities.

Take a conservative alpha envelope `[2.25e-6,1]` covering the entire native grid and its FP32 evaluation. Then `z in [9e-7,.9]`, `delta=min(z,1-z)>=9e-7`, and both shape parameters are at least `m=.009`. Set

\[
 A=c/\delta,\qquad H=A^\eta/\Gamma(\eta),\qquad
 B=H(1/\eta+1/m).
\]

The relative continuous-density error is bounded by `B`. Away from the half-ratio exceptional set, differentiating the ratio terms gives

\[
 |\partial_z(f_{\mathrm{clip}}/f)|
 \le \frac{H}{\delta}\left(1+\frac{\eta+A}{m}\right)=J.
\]

Because `B<1/2`, the conditional score difference is at most `2J` in z coordinates, and also at most `2J` in canonical y coordinates since alpha is at most1. Even if `Q` is the **actual clipped-channel** population mean, the ideal affine conditional score averaged under its posterior is exactly the score formula computed from `Q`. Its discrepancy from the actual clipped score therefore has the same bound. Since `|Q_i-y_i|<=.5`, the resulting784-dimensional Full substitution error is at most `784*.5*2J`.

The passing receipt evaluates these conservative bounds in log space:

| Quantity | log10 upper bound |
|---|---:|
| Per-coordinate relative continuous-density error | -354493.6281 |
| Per-coordinate canonical score error | -354483.2814 |
| Full population error from this score substitution | -354480.6881 |

For comparison, the unconditional probability that the first Gamma falls below the floor at shape`.009` is approximately`.458`. Thus a large unconditional clipping frequency does not imply a large clipping effect at the interior clean-query ratios.

There is also a singular atom at `z=1/2` when both Gamma values floor. Convexity of `logGamma` gives the dimension-union bound

\[
 \Pr(\text{any both-floored coordinate})
 \le D\frac{c^\eta}{\Gamma(\eta/2+1)^2}
 <10^{-411946.15}.
\]

The smooth-score claim is **not exact at that exceptional coordinate**. The evaluator must guard both its real-arithmetic and effective FP32 half-ratio cases without silently filtering, jittering or replacing a query. Away from the exceptional hyperplanes, their moving atom supports also stay off a fixed query in a sufficiently small epsilon neighborhood. None of these bounds controls learned-model error.

## Independent CPU checks and launch receipt

[beta_dilation_math_check.py](beta_dilation_math_check.py) defines the dilated conditional density directly and tests a correlated two-dimensional four-component mixture at all29 source anchors. It computes Full three ways: direct posterior conditional-score expectation; posterior mean/Jacobian plus ordinary-score correction; and a central difference of the normalized mixture log-density at `epsilon=exp(plus/minus h)` for four shrinking h values. The posterior clean law is held fixed in every density derivative.

The [receipt](beta_dilation_math_check.json) passes:

- Conditional-expectation versus reconstructed Full gap at most`5.69e-13`.
- Spatial score-closure gap at most`5.46e-12`.
- Direct density-slope finite-difference gap at most`2.19e-5` at `h=.00025` over all29 anchors.
- The earlier pair of mean/Jacobian-matched priors correctly has equal **dilation** Full, while its previously measured native-alpha/eta slopes remain different. Both earlier and new mathematical statements therefore remain true.
- Support-neighborhood and conservative clipping/atom bounds above are computed without benchmark queries, labels or checkpoints.

Frozen scriptSHA `238f24af22990b143112aa70f608b5507676a502de2e926bf783f9de3add4c85`;
receiptSHA `47aaacda70a23e189c6584f999ce2db826408fca0e26b6a4a5e88b024d1d877a`.
The root-owned [protocol](BETA_DILATION_PROTOCOL.md) and evaluator control the actual six-checkpoint measurement. This mathematics receipt validates the construction and implementation-independent population identities; it does not predict or certify the empirical LID results.
