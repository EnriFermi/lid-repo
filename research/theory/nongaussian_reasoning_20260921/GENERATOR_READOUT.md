# A local diffusion generator is an alternative to a posterior-mean interface

Status: mathematical/source audit after the completed negative Student pilots;
no CIR or multiplicative model has been trained. This note does not replace
any measured result or authorize an automatic next recipe. A data-free
finite-mixture calculation below checks the CIR density algebra only.

Correction to the earlier search restriction: a posterior mean plus an
ordinary score is not necessary for every model. A known local diffusion
generator and its learned ordinary score can directly supply a density-time
derivative. Earlier exclusions based only on absence of a q interface were
therefore too broad. Fractional/nonlocal generators and singular kernels still
need their own treatment; the Gaussian or radial Student formula cannot be
transplanted into them.

Let a forward diffusion satisfy dY=b(Y,t)dt+B(Y,t)dW, with covariance
matrix a=B B^T, density p_t, and score s=grad_y log p_t. Expanding its
Fokker--Planck equation gives

    partial_t log p = -div b - b dot s
        + 1/2 sum_ij partial_i partial_j a_ij
        + (div a) dot s
        + 1/2 tr(a D s) + 1/2 s^T a s.

Here (div a)_j=sum_i partial_i a_ij. This is a density identity, not by
itself a theorem that a proposed clock has the desired LID limit. If a
nondegenerate small-noise channel has physical diffusion clock tau and
noise width proportional to sqrt(tau), the candidate density readout is
N+2*tau*partial_tau log p_tau(y), evaluated at the clean query. Its endpoint
conditions, data coordinates and finite-scale bias must still be justified.

## CIR: a concrete published non-Gaussian family with one vector output

Tang, Touzi, Zhang and Zhou,
[Tweedie's Formulae and Diffusion Generative Models Beyond Gaussian](https://arxiv.org/html/2605.19391v1),
Section4.1, equations4.2--4.3 and AppendixB, specifies

    dY_i = alpha(t)*(1-Y_i)dt + sqrt(2*alpha(t)*Y_i)dW_i.

The source law is Gamma(shape1,scale1). For A(t)=integral_0^t alpha(u)du,
a0=exp(-A), c=1-a0, the conditional law is

    Y_i | X_i = (c/2) * noncentral_chi_square(df2, 2*a0*X_i/c).

Their single network output is epsilon_theta=c*s_theta+1. The stated
weight lambda(t)=a0 in equation4.2 simplifies the native per-coordinate
loss to

    Y_i * (epsilon_theta_i - sqrt(a0*X_i/Y_i)*I1(z_i)/I0(z_i))^2,
    z_i=2*sqrt(a0*X_i*Y_i)/c.

This simplification is our algebra from the source objective; I0/I1 are
modified Bessel functions. Because Y is fixed inside a conditional
regression problem, the Y weight does not alter its conditional target.
At the population optimum this predicts the ordinary marginal score.

Our inferred CIR density readout is

    F_CIR = N + 2*A * [N + sum_i (Y_i+1)*s_i
                            + sum_i Y_i*(partial_i s_i+s_i^2)].

It uses the same N-component score network and a weighted Jacobian trace,
without another learned head. The clock sqrt(A) is not a global coordinate
RMS: the small-time covariance depends on the clean positive image.
For an interior smooth manifold and elliptic local covariance, the usual
small-time codimension expansion motivates its LID limit. This inference
has not been added to, or proved under, the current manuscript's assumptions.

Unresolved implementation matters: benchmark pixels include negative
values, while CIR requires positive states. The paper's image experiment
quantizes pixels into3 categories represented by3 positive channels; that
would change this benchmark and its one-channel network. A continuous,
invertible domain adapter with a common rule needs a separately declared
protocol. There is no source-native CIR image result on our data yet.

`cir_generator_identity.py/json` checks the identity against the exact
time derivative of a two-dimensional finite mixture of product CIR
transition densities. The state derivative includes the mixture posterior
covariance term. Moderate fixed positive states/times are chosen without
Exp/Spiral data. Success checks algebra and implementation, not achievable
neural accuracy or the endpoint theorem.

## Conservative multiplicative diffusion

Gruhlke, Resseguier and Talla,
[Multiplicative Diffusion Models, ICLR2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/b05cd0262afc98ce2536bba9629545ee-Paper-Conference.pdf),
equations3.4 and3.14, use skew-symmetric linear multiplicative noise.
It preserves each sample's norm and learns u=G^T*s by sliced score matching.
For the unscheduled equation partial_t p=1/2 div(G G^T grad p), the
corresponding density identity is

    N+2*t*partial_t log p = N+t*[div(G*u)+||u||^2].

This is another possible one-vector interface. It is not GBM and its
conditional transition lies on a sphere; the full-rank additive-kernel
endpoint theorem does not apply directly. Norm-critical or constant-norm
data require particular care. The optional log-radius embedding in the
paper's high-dimensional network adds parameters; omitting it preserves
the core but must be declared as an adaptation. Forward simulation cost,
generator choice, small-time asymptotics and finite-network performance
are unresolved. No training or generative/LID result is claimed.
