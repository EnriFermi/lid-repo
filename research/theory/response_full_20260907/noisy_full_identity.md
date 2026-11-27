# Why full at noisy-centered queries is not the jitter readout

Status: exact identities; no empirical or universal-selector claim.

Let `X` have any proper data distribution in ambient dimension `D`, and let
`Y=X+sigma Z`, where `Z~N(0,I_D)` is independent. For the exact posterior,

\[
 F^*_{\sigma}(y)
 =\frac{\mathbb E[\|X-y\|^2\mid Y=y]}{\sigma^2}.
\]

The law of total expectation immediately gives

\[
 \mathbb E_{Y\sim p_\sigma}[F^*_{\sigma}(Y)]
 =\frac{\mathbb E\|X-Y\|^2}{\sigma^2}
 =\mathbb E\|Z\|^2=D.
\]

This averages over the noisy population, hence over both the clean draw and
its corruption. It does **not** assert
`E_Z F*(x0+sigma Z)=D` for every fixed clean point `x0`. It also does not apply
as a global-probability statement to the improper uniform-half-line local
reference used in the mechanism figure.

Consequently the mean of noisy-centered full values is a different statistic
from the fixed antithetic operator used in this investigation. For its finite
tape, write `y_j=x+sigma z_j`, `b_j=b_sigma(y_j)`, `mean z_j=0`, and
`g(x)=mean b_j`. Its response is the mean of the individual Jacobian traces,
but its correction is `||g(x)-x||²/sigma²`, centered at the original query.
Direct expansion gives

\[
 \frac1n\sum_j F_\sigma(y_j)-F_g(x)
 =\frac1{n\sigma^2}\sum_j\|b_j-g\|^2
 -\frac2{n\sigma}\sum_j(b_j-g)^\top z_j
 +\frac1n\sum_j\|z_j\|^2.
\]

In the ideal local affine-subspace example `b(y)=P y`, with an orthogonal
projector `P` and `x` on that subspace, antithetic averaging gives `g(x)=x`
and `F_g=d`. Averaging noisy-centered full instead gives
`d+mean ||(I-P)z_j||²`, whose Gaussian expectation is `D`.
The extra term comes from measuring each posterior displacement from the
*noisy* point rather than the clean query.

This explains a centering/definition issue, not a theorem that the new operator
must improve LID. On curved data `g` generally differs from the original Bayes
posterior; its extra finite-scale bias was explicitly measured with the exact
Spaghetti population reference. Any proposed method that intentionally averages
noisy-centered full would need its own target and justification.
