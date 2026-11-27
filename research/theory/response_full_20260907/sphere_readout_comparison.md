# Uniform spheres: normal correction is not intrinsically harmful

Independent derivation, 2026-09-07. The analytic argument concerns a **single uniform sphere and an on-support query**, not a mixture or a generic curved manifold. The final section separately reports the actual four-component benchmark and its learned-model comparison; that calculation retains the full mixture posterior.

Let X be uniform on a sphere S^d of radius a, where d is its intrinsic dimension. It may be isometrically embedded in a larger Euclidean ambient space. Observe Y=X+sigma Z with isotropic standard Gaussian Z, and evaluate at a clean query x on the sphere. Define kappa=a²/sigma² and

\[
A(\kappa)=\frac{I_{(d+1)/2}(\kappa)}{I_{(d-1)/2}(\kappa)}.
\]

Here I is the modified Bessel function of the first kind. The conditional law on the sphere is von Mises–Fisher with concentration kappa, so its mean is b=A x when the sphere is centered at zero. The posterior spread and displacement identities give

\[
R=\kappa(1-A^2),\qquad C=\kappa(1-A)^2,
\qquad F=R+C=2\kappa(1-A).
\]

Translations and additional ambient coordinates do not change these on-support quantities. For finite positive kappa, 0<A<1: the posterior has a positive mean in the query direction but is not concentrated at a single point.

## All-scale comparison for d at least two

For every integer d>=2 and every finite sigma>0,

\[
0<R<F<d.
\]

Thus full is closer to d than response in both absolute and squared error at every noise scale in this particular model. It can still underestimate badly when the whole sphere is unresolved.

To prove the upper bound, put L(kappa)=1−d/(2 kappa). The Bessel ratio obeys

\[
A'=1-A^2-\frac d\kappa A.
\]

For kappa<=d/2, A>L because A>0 and L<=0. For d>2, at any hypothetical crossing A=L,

\[
(A-L)'=\frac{d(d-2)}{4\kappa^2}>0.
\]

This excludes a first downward crossing from A−L>0; hence A>L for every positive kappa. Therefore F=2 kappa(1−A)<d. Strictly positive C gives R<F. For d=2, the exact expression A=coth(kappa)−1/kappa supplies the same strict bound directly:

\[
F=2-\frac{4\kappa}{\exp(2\kappa)-1}<2.
\]

The proof does not assume that the finite-scale posterior occupies a tangent plane. It uses the exact spherical conditional law.

## Small-noise coefficients and the circle exception

At large kappa,

\[
\begin{aligned}
A&=1-\frac d{2\kappa}+\frac{d(d-2)}{8\kappa^2}+O(\kappa^{-3}),\\
R&=d-\frac{d(d-1)}{2\kappa}+O(\kappa^{-2}),\\
C&=\frac{d^2}{4\kappa}+O(\kappa^{-2}),\\
F&=d+\frac{d(2-d)}{4\kappa}+O(\kappa^{-2}).
\end{aligned}
\]

For d>=3, correction partially cancels a genuine negative response bias; the ratio of leading absolute full and response biases is (d−2)/[2(d−1)]. For d=2 the full bias is exponentially small by the exact expression above. For the circle d=1, the leading response term instead vanishes: R=1+1/(8 kappa²)+O(kappa^-3), whereas C=1/(4 kappa)+O(kappa^-2). Full is therefore worse at sufficiently small noise.

The distinction is **not dimension alone**. Adding independent flat directions to a circle leaves its correction unchanged and adds their dimension to response. A two-dimensional cylinder S¹×R consequently retains the small-noise circle overshoot, while a two-dimensional sphere S² has the opposite response/full comparison. The pattern of bending across tangent directions matters. A generic curvature claim requires the appropriate curvature invariants and density terms.

## Verification and limits

The owned sphere_expansion_review.py/json uses130-digit arithmetic to check intrinsic d=1,2,3,5,10 at kappa=1e3,1e4,1e5. The scaled coefficients agree with the stated limits, and the d2 exact identity is independently checked at kappa10,30,100 to absolute error below1e-120. This is numerical confirmation of the formulas, not the proof of the all-scale inequality.

Mixture membership, nearby components, nonuniform surface density, off-support queries and imperfect learned posteriors are outside the theorem. In particular, the benchmark's four-sphere mixture requires its mixture posterior; one must not apply the isolated-component comparison to it without checking posterior component weights.

## Measured benchmark: four S5 components, not an isolated sphere

The actual `sphere4_pca` generator chooses one of **four** components with
probability1/4 each. Every component is a uniform five-dimensional sphere
surface S5 in the first six coordinates of the D=30 coefficient-space data.
The remaining24 coordinates are zero. The radii are3,1,1/3,1/9 and the first
two center coordinates are, respectively, `(3,3)`, `(-3,-3)`, `(3,-3)`,
`(-3,3)`; all other center coordinates are zero. Thus local d=5, containing
span dimension6, and number of mixture components4 are different quantities.

The exact reference uses analytic von Mises–Fisher moments for every component
and then the Gaussian likelihood's posterior component probabilities. Those
probabilities need not equal the prior1/4. The covariance includes both
within-component covariance and covariance between component means. No
nearest-component posterior approximation is made: component membership is
used only to report stratified metrics.

All256 preserved held-out queries and all nine fixed scales from.01 to1 are
retained. The query component counts are75,62,54,65, not an artificially
balanced evaluation sample. The model is the preserved VE checkpoint with
its original normalization. Raw noise equals canonical lambda times the
checkpoint RMS. At lambda.01 and1, raw sigma is.00827818 and.827818,
respectively. These are coefficient-space diagnostics, not new measurements
of the historical rendered benchmark.

### The network reverses a genuinely useful correction at small scale

Errors in this table are means of absolute pointwise errors against d=5.

| Lambda | Exact response error | Exact full error | Learned response error | Learned full error |
|---|---:|---:|---:|---:|
| .01 | .015538 | .005873 | .817083 | 1.450647 |
| 1 | 3.373664 | 3.006410 | 3.380730 | 3.021035 |

At.01, the true correction improves the estimate, whereas the learned
correction makes it worse. Its mean has the exact decomposition

```
mean C_theta = mean C* + mean signed cross term + mean posterior-error energy
    .660313 = .009665 + .004684 + .645964.
```

The energy term is `mean ||b_theta-b*||²/lambda²`, not the size of the true
geometric displacement. It accounts for97.83% of the learned **mean** C at
this scale. The signed cross term is retained rather than assumed zero.
Consequently this reversal is a measured posterior-value error effect, not
evidence that the mixture's true curvature correction is intrinsically bad.
The other-component posterior mass is numerically zero on these fine-scale
queries, but this was checked after computing the full mixture reference;
it was not imposed by substituting the single-sphere theorem.

At lambda1 the situation is different. The exact finite-scale full readout
already has dimension MAE3.00641. The learned value3.02103 is close as an
aggregate, but that fact alone would not establish pointwise agreement.
The separately measured `mean |F_theta-F*|` is.233047 (and response's
corresponding gap is.200171). Thus the reference itself has a large
same-scale dimension error, while a nonzero model discrepancy remains.
This is not a claim of an exact learned posterior or perfect generated
geometry. Mean other-component mass is7.50e-5 here; poor resolution of the
smaller spheres is not principally caused by confusing mixture labels.

### Independent numerical and provenance checks

The executed source is
`lid-estimation-generalization/experiments/response_full_sphere_20260907.py`.
The preserved model arrays and complete nine-scale analytic reference are
under `artifacts/response_full_20260907/ve_sphere4_shared256/` and
`population_oracle_ve_sphere4_256/` in that nested repository. The full
component probabilities, covariance/Jacobian and query-level signed error
decomposition are saved, not just the two illustrative table rows.

The independent `sphere_artifact_review.py/json` verifies the generator,
all component moments, query precision and source hashes. An additional
read-only replay for this subsection confirms256 matching IDs/queries,
all reviewed hashes unchanged, and the displayed correction identity within
4.45e-16. Five sphere unit tests pass, including independent circle moments,
the full mixture Jacobian, translation and the S2 identity.

The original network queries use a float32 normalization and need not invert
exactly to the stored raw generator coordinates. This is not hidden:
conditioning the oracle at the exactly round-tripped query changes full by
at most7.09e-6 at.01 (mean7.41e-7), too small to account for the measured
reversal. Historical arrays are preserved. The mixture measurements above
do not extend the isolated-sphere all-scale inequality to arbitrary mixtures.
