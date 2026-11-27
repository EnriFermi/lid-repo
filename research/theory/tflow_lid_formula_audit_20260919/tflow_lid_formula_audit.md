# Check of the LID formula for t-Flow

19 September 2026. The author's question: is the large Correction explained by an
error in the derivation of Student Full or in its implementation after the noise-head
was replaced by a posterior-head?

**Result:** no error was found in the checked derivation or in the active implementation.
The identity was re-derived from the Student density and checked by independent
computations. This is not a guarantee of network quality: the identity concerns the exact
conditional mean, and the value at a finite scale need not equal the LID.
There was no new training and no change to the formulas or main sources.

## Channel, units and notation

In the code the training path has the form Y=tX+(1−t)η, where
η=G/sqrt(U/ν), G is a standard D-dimensional Gaussian, and U is a single chi-square(ν)
variable for the whole vector. For the current models ν=5. This is a radial
multivariate Student, not a product of independent one-dimensional Students.
This path and the noise-target correspond to
[Appendix B of the original t-Flow paper](https://arxiv.org/html/2410.14171v2).
The paper defines the generative channel; the LID identity below is checked
separately and is not attributed to the t-Flow authors.

The canonical input is x=Y/t=X+sη, s=(1−t)/t. Its per-coordinate noise RMS
is λ=s sqrt(ν/(ν−2)). Hence,

\[
a=(\nu-2)\lambda^2=\nu s^2,\qquad m=D+\nu,
\]

\[
K_\lambda(v)=C\lambda^{-D}
  \left(1+\frac{\|v\|^2}{a}\right)^{-m/2}.
\]

Here C does not depend on λ. Put ρλ(x)=∫Kλ(x−X) μ(dX),
b=E[X|x,λ], e=x−b, R=div_x b and ḃ=∂logλ b at fixed x.
Definition of finite-scale Full: F=D+∂logλ log ρλ(x).
Under local regularity conditions F tends to the LID as λ→0.

## Derivation without reference to the Full implementation

Denote V=x−X and S=∇x log ρλ(x). All the following expectations are conditional on x,λ.
Direct differentiation of the Student kernel gives

\[
F=m\,\mathbb E\frac{\|V\|^2}{a+\|V\|^2},\qquad
S=-m\,\mathbb E\frac{V}{a+\|V\|^2}.
\]

The derivative of the conditional mean with respect to x is the covariance of X with the kernel score.
Taking the trace, we obtain

\[
R=F+e^\top S,\qquad F=R-e^\top S.
\]

By the rule for the derivative of a ratio of integrals,

\[
\dot b=\operatorname{Cov}\left(X,-D+
 m\frac{\|V\|^2}{a+\|V\|^2}\right)
=ma\operatorname{Cov}\left(V,\frac1{a+\|V\|^2}\right)
=-aS-e(m-F).
\]

Substituting this equality into F=R−eᵀS and denoting h=||e||²/a,
we obtain

\[
\boxed{F=\frac{R+(D+\nu)h+e^\top\dot b/a}{1+h}.}
\]

The full additive Correction, that is K=F−R, equals

\[
K=\frac{(D+\nu-R)h+e^\top\dot b/a}{1+h}.
\]

The sign of the derivative term is positive with the definition e=x−b.
The denominator 1+h is mandatory; a=(ν−2)λ² corresponds to the RMS convention.
Replacing a by νλ² or using the Gaussian Correction is not allowed.
For the exact posterior the direct formula also shows 0≤F<D+ν,
but does not establish the upper bound F≤D.

## Comparison with the active code and the two heads

- `models/student_density.py` (in the original note a link into the project code)
  implements exactly the identity obtained. In the contraction the vector e is detached
  from autograd: b is differentiated, not the product of the varying e and b.
- `models/native_tasks.py` (in the original note a link into the project code)
  converts the RMS λ into s and uses, for the noise-head,
  b(x,λ)=x−s·network(tx,1−t). The derivative passes through s, t, tx and the condition.
- `notes/tflow_posterior_exp_128k_20260919/intervention.py` (private notes, not included)
  uses b(x,λ)=network(tx,1−t) for the trained posterior-head.
  The old noise subtraction and the factor s do not remain. The Jacobian with respect to x itself
  accounts for t; no additional division of the result by t is required.
- For ∂logλ the canonical normalized x is held fixed. Holding the
  native input tx fixed would be an error: it must change together with λ.
- The decomposition of the formula does not depend on how b is trained. Switching to a direct
  posterior-target does not require a different Student Full, as long as the target remains the
  ordinary conditional mean of the same channel.

The SHA-256 hashes of all 159 producing source files, of the intervention sources
and of both checkpoints used were verified. These are the current retained weights, not a
reconstruction of the experiment from model names.

## New independent numerical checks

The errors in the table are maximum absolute differences of the scalar Full
between the indicated methods, not MAE relative to the nominal LID.
All audit computations were performed in float64.

| Check and data | Comparison | Maximum difference |
|---|---|---:|
| 40 finite-prior conditions × 4 queries: D∈{2,30,784,3072}, ν∈{5,128}, λ∈{1/256,0.1,1,√2048,64} | Production Full vs. direct mean of the kernel derivative | 2.28e−12 |
| The same mixtures | D+autograd(log ρ) vs. direct kernel derivative | 3.82e−9 |
| The same mixtures, exact noise-output through the real native adapter | Full vs. direct kernel derivative | 1.32e−11 |
| The same mixtures, exact posterior-output through the real intervention | Full vs. direct kernel derivative | 1.34e−11 |
| Continuous Exp, D784, ν5, holdout positions 0/1/2/31, λ√2048 and 64 | Formula via integral b/R/ḃ vs. direct kernel derivative | 9.20e−14 |
| The same Exp | D+central difference of log ρ, step in log λ=1e−4 | 5.09e−9 |
| The same Exp integrals | Quadrature refinement 256×256→512×512 | 1.88e−13 |
| Saved noise/posterior networks, first 2 holdout, λ1/256/1/√2048/64 | Production VJP vs. JVP for ḃ at the same R | 1.14e−13 |
| The same networks | Replacing ḃ by a central difference, step in log λ=1e−5 | 8.54e−10 |

The new Exp quadrature integrates the Student kernel directly over
continuous u∈[0,8] and the angle, without the old Gamma/Gaussian reference code.
The full normalization λ^-D is included in the checked log-density.
The derivative checks on the networks use the same 16 trace probes for the
compared expressions; they check the algebra/derivative, not the accuracy
of this random estimate of R. There is no new test metric and no scale fitting here.

Two analytic geometric controls were also checked:
on a flat 2-dimensional measure Full=Response=2; at the end of a homogeneous ray
Full=1, although Response at D784, ν5 equals 0.362976. This checks Correction
in a situation with genuine asymmetry, where removing it would be wrong.
The homogeneous measures serve as analytic local models, not as training
probability distributions.

Negative controls detect injected errors: replacing (ν−2)λ²
by νλ² changes Full on the mixtures by up to 383.08; omitting the scale-term, by up to 0.0760.
Freezing tx instead of x on the real networks gives a discrepancy of up to 0.825.
The active implementation contains none of these substitutions.

## What this means for the large Correction

A derivation error is not confirmed. The identity requires the exact b together with its
derivatives; a good estimate of the single trace R does not ensure this.
For example, on a d-plane the shifted field b_hat=P x+δ, where δ is a constant
normal vector, preserves R=d. But on clean x its Full receives a
spurious addition

\[
K_{\rm error}=\frac{(D+\nu-d)\|\delta\|^2}
 { (\nu-2)\lambda^2+\|\delta\|^2}.
\]

This is an analytic example of sensitivity to a value error, not a new
approximation of the measured checkpoint. The large dimension factor
follows from the correct Student density and is not a superfluous D in the code.

Full at λ45/64 cannot be identified with the exact LID even for an ideal b:
for example, at one checked Exp point at λ64 the exact Full=1.50485
with nominal LID 2. This is a finite-scale effect, separate from the network error.

A separate editorial problem is already recorded in
the theorem-scope check, `notes/real_nongaussian_validation_20260919/student_scope.md` (private notes, not included):
the appendix excludes Student from two simple kernel classes, although the abstract
weighted-tail conditions admit the ideal Student under the usual regular
manifold premises. This is an inconsistency in the description of the scope, not an error
of positive scale in the derived identity. Clipped PFGM++ and arbitrary
coordinatewise Students are not covered by this derivation.

## Reproduction and artifacts

From the repository root:

```sh
python notes/tflow_lid_formula_audit_20260919/audit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python notes/tflow_lid_formula_audit_20260919/exp_quadrature.py
```

`audit.json` contains all cases, negative controls,
checkpoint/source hashes; `exp_quadrature.json` contains
the direct Exp quadrature, its refinement and provenance. The scripts perform no
optimizer updates and do not modify earlier artifacts.
(These scripts and JSON files are in the private notes and are not included here.)
