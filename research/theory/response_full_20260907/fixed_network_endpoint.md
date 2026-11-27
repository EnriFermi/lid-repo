# A fixed-network endpoint obstruction, distinct from a Gaussian tube

For the **actual fixed VP noise-head and EDM-preconditioned networks in
this project**, the response necessarily approaches ambient dimension D as
lambda tends to zero. This conclusion follows from the architecture and
its external identity skip, without assuming the network has learned a
Gaussian tube or even a consistent family of posterior distributions.

It does not imply that the full readout approaches D, and it does not by
itself explain the error at the smallest **trained** scale .01. The
fixed-network limit and a sequence of increasingly accurate/trained models
need not commute.

## Check the actual architecture, not its name

The relevant source is `models/neural_fields.py`, with the VP wrapper in
`experiments/response_full_training_20260907.py` and the EDM wrapper
`diffusion_denoiser_output` in `models/training.py`.

The scale embedding is **not bounded Fourier-only conditioning**. It
concatenates the scalar condition itself with sine/cosine features. For
the actual log-conditioned adapters, that scalar diverges as lambda tends
to zero. The proof below does not assume it is bounded.

What matters is that conditioning enters the hidden states additively;
all weights are finite and fixed; SiLU has a globally bounded derivative;
and every LayerNorm has a fixed strictly positive epsilon. The existing
evaluated models use dropout0 and evaluation mode. The scale condition is
held fixed when differentiating spatial inputs.

## Uniform bound on the raw head's spatial Jacobian

Let the raw field be `H_theta(u,condition)`. For a hidden LayerNorm of width
h, write `z_c=z-mean(z)` and `s_z=sqrt(||z_c||^2/h+epsilon)`. Its Jacobian is

\[
D\operatorname{LN}(z)
 =\operatorname{diag}(\gamma)
   \left[\frac{P_c}{s_z}-\frac{z_cz_c^\top}{h s_z^3}\right],
\qquad P_c=I-\frac{\mathbf1\mathbf1^\top}{h}.
\]

The centered bracket has eigenvalues `1/s_z` perpendicular to z_c,
`epsilon/s_z^3` along z_c, and0 along the all-ones vector. Thus

\[
\|D\operatorname{LN}(z)\|_2
 \le \|\gamma\|_\infty/\sqrt\epsilon
\]

uniformly in z. Also, for `phi(t)=t sigmoid(t)`,
`|phi'(t)|<=1+|t| exp(-|t|)<=1+1/e`; call this convenient upper bound M.

For one residual block
`h_next=(h+W_o phi(W_h LN(h)+B condition))/sqrt2`, its spatial derivative
norm is at most

\[
\frac{1+\|W_o\|_2 M\|W_h\|_2
             \|\gamma_{\rm LN}\|_\infty/\sqrt{\epsilon_{\rm LN}}}
     {\sqrt2}.
\]

The additive condition has no spatial derivative. Taking the finite product
over all blocks and including input/final layers gives

\[
\|D_uH_\theta\|_2\le L_\theta<\infty,
\]

uniformly over **all spatial inputs and all finite condition values**.
An explicit bound is input weight norm, times the block bounds, times
`||W_final|| M ||gamma_final||_infinity/sqrt(epsilon_final)`.
It remains valid when the raw log condition diverges through finite values.

The final LayerNorm also bounds the head value uniformly. Since
`||z_c/s_z||<=sqrt(h)` and `|SiLU(t)|<=|t|`,

\[
\|H_\theta\|_2\le
 \|W_{\rm final}\|_2
   (\|\gamma_{\rm final}\|_\infty\sqrt h+
      \|\beta_{\rm final}\|_2)
 +\|b_{\rm final}\|_2
 =B_\theta<\infty.
\]

These are sufficient global bounds, not useful numerical estimates of the
observed crossover scale. A product of weight norms and inverse square
roots of epsilons can be extremely large.

## Consequences for the exact implemented adapters

### VP noise head

The implemented posterior-form function is

\[
b_\theta(r,\lambda)=r-\lambda
 H_\theta(\alpha(\lambda)r,\log\lambda),
\qquad\alpha=(1+\lambda^2)^{-1/2}.
\]

Therefore

\[
D_rb_\theta=I-\lambda\alpha D_uH_\theta,\qquad
R_\theta=D-\lambda\alpha\operatorname{tr}D_uH_\theta,
\qquad C_\theta=\|H_\theta\|^2.
\]

The operator-norm error from identity is bounded by `lambda L_theta`, so
`R_theta→D`. The correction is bounded but **need not tend to zero or have
a limit**. In particular only `liminf F_theta>=D` follows, not `F_theta→D`.

### EDM-preconditioned VE head

For the actual positive `data_std=s`,

\[
b_\theta=c_{\rm skip}r+c_{\rm out}H_\theta(c_{\rm in}r,\lambda),
\quad c_{\rm skip}=\frac{s^2}{\lambda^2+s^2},\quad
c_{\rm out}=\frac{\lambda s}{\sqrt{\lambda^2+s^2}},\quad
c_{\rm in}=\frac1{\sqrt{\lambda^2+s^2}}.
\]

The raw field applies its own log transform to the positive scale. Exactly,

\[
R_\theta=\frac{Ds^2}{\lambda^2+s^2}
 +\frac{\lambda s}{\lambda^2+s^2}\operatorname{tr}D_uH_\theta,
\]

\[
C_\theta=\left\|-
 \frac{\lambda r}{\lambda^2+s^2}
 +\frac{s}{\sqrt{\lambda^2+s^2}}H_\theta\right\|^2.
\]

For every fixed r, `R_theta→D`; C is bounded and need not vanish, so again
only `liminf F_theta>=D` is guaranteed. Computing C with these residual
expressions is essential at tiny scales: direct floating subtraction of
`b_theta-r` can incorrectly return zero.

### Direct posterior head is a different case

For the other implemented VP head, `b_theta=H_theta(alpha r,log lambda)`.
There is no external identity skip and no forced `D_rb→I` or `R→D`.
Its derivatives and values remain bounded by the same head bounds, but its
readout may behave differently. A nonvanishing clean-value error can make
its correction diverge like an inverse squared scale. That is a possible
behavior, not a forced one for every fixed parameter set.

## Why the exact manifold posterior can evade this bound

At a smooth interior clean point on a genuine lower-dimensional manifold,
with positive regular surface density and locally isolated support, the
Gaussian posterior satisfies `D_rb*→P_T`, the tangent projection. A VP
noise head representing this posterior must have

\[
\lambda\alpha D_uH^*\longrightarrow I-P_T.
\]

Its derivative in normal directions consequently grows like `1/lambda`.
The corresponding EDM head needs a normal derivative of order `-s/lambda`.
A single network with the finite uniform bound above cannot match that
entire endpoint family down to arbitrarily small scales. It may still
approximate it on a fixed finite interval, and different or growing
networks may push the obstruction to smaller scales.

This distinguishes two statements that were previously easy to conflate:

- A model represents a smoothed, full-dimensional data distribution, and
  sufficiently fine probes see the smoothing thickness.
- A fixed identity-skip neural parameterization cannot make its raw head's
  spatial derivative grow as required when the scale tends to zero.

The second is proved here for the actual architecture. It is sufficient
for the response rebound without proving the first. It neither rules out
a learned tube nor identifies one as Gaussian. An arbitrary learned
posterior-form family need not satisfy curl-free, positive-semidefinite
Jacobian or cross-scale density-consistency conditions required to assign
it that posterior interpretation.

## Optional consequence for the implemented initialized transport

For VP noise, the canonical probability-flow-form vector is
`dr/dlambda=(r-b_theta)/lambda=H_theta`; for EDM it is
`lambda*r/(lambda^2+s^2)-s H_theta/sqrt(lambda^2+s^2)`. Their spatial
Lipschitz constants are uniformly bounded near zero. On any fixed finite
scale interval, they have integrable global Lipschitz and linear-growth
bounds; the possibly unbounded log condition does not change these bounds.

Gronwall's inequality gives upper and lower distance bounds
`exp(±integral L(lambda) dlambda)` between transported points. Thus the
exact endpoint map remains bi-Lipschitz and cannot collapse an absolutely
continuous initial distribution onto a lower-dimensional manifold. This
is a statement about the distribution **induced by this ODE**, not proof
that the supplied posterior-form functions are its Gaussian posterior
means. The bound gives no useful lower bound on practical thickness and
no claim of Gaussian cross-sections.

## Verification and empirical scope

The proof and exact adapter formulas were independently checked against the
actual source by the scientific reviewer. The probe's owned endpoint code
`experiments/response_full_models_20260907_endpoint.py` was independently
read: native versus canonical head Jacobians, data_std factors, stable
correction formulas, fixed model/query sources and out-of-training-range
labels agree with the derivation. Its six tests check all three adapters
against generic autograd, nonzero correction despite tiny-scale subtraction
cancellation, and the direct-posterior negative control.

The separate numerical replay uses 33 fixed scales from `1e−8` to1 on the
preserved Spaghetti/Spiral states. Every value below .01 is explicitly
out-of-training-range extrapolation. Numerical outcomes are owned and
reported by the probe, not assumed by this proof. No new training or
manuscript edit is involved.
