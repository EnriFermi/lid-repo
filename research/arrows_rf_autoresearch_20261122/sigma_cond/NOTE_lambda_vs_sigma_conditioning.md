# Why λ-conditioning breaks the LID readout under Student noise, and why σ-conditioning helps

Arrows, grid v2 and the sigma_cond run, 2026-11-22.

English translation of the note `why_lambda_conditioning.pdf` (text embedded in `sigma_cond/note/build_pdf.py`;
numbers in `sigma_cond/note/numbers.json`, produced by `sigma_cond/note/numbers_and_fig.py`).

> **Correction (2026-11-23), short form.** The exact theory of Sections 1–7 stays valid as a statement about exact
> posteriors. The attribution of the readout failure to λ-conditioning (Sections 0, 8, 9 and the title) is not
> supported by later experiments; see the full correction block after Section 9.

## 0. Summary

Under Student noise, the exact denoiser at a clean point $x$ at nominal level $\lambda$ coincides with the Gaussian
denoiser at level $\sigma \approx s_d\,\lambda$; for $\nu=5$, $D=3072$ this is $s_d = 0.031$. A network that is given
$\lambda$ has not seen a single training input with this effective level at the given $\lambda$ (probability
$\sim 10^{-662}$). Therefore at a clean point it answers with what it learned at level $\sim\lambda$, and at the
$\lambda \approx 160$–$640$ where the readout has to be taken it has learned nothing. If the network is given $\sigma$,
the required level occurs in training, and the readout recovers.

> **Correction (2026-11-23).** The last two sentences attribute the readout failure to λ-conditioning and present
> σ-conditioning as the fix. This attribution is not supported; see the correction block after Section 9.

## 1. Setup

- A point $y \in \mathbb{R}^D$ splits as $y=(y_\parallel, y_\perp)$: $y_\parallel \in \mathbb{R}^d$ along the data
  plane, $y_\perp \in \mathbb{R}^{D-d}$ perpendicular to it.
- Data: $X=(X_\parallel, 0)$, $X_\parallel \sim p$, a smooth density on the plane (curvature changes the constants, but
  not the gap below).
- Noising $Y = X+\lambda Z$. In rectified flow $Y_t = tX+(1-t)Z$, $\lambda=(1-t)/t$, $Y_t/t = X+\lambda Z$.
- The network receives $(Y_t, t)$, i.e. it knows $\lambda$, and learns
  $q(y,\lambda) = \mathbb{E}_{(X,Z)\sim p\otimes K}[\,X \mid X+\lambda Z = y\,]$.
- LID readout: $T(x,\lambda) = \mathrm{tr}\,\partial_y q(y,\lambda)|_{y=x}$ at a clean point $x$ (lying on the data).

Student noise with unit coordinate variance ($G$ and $W$ independent):

$$Z = \frac{c\,G}{\sqrt{W}},\quad G\sim\mathcal{N}(0, I_D),\quad W\sim\Gamma\left(\frac{\nu}{2},\ \mathrm{rate}\ \frac{\nu}{2}\right),\quad c^2=\frac{\nu-2}{\nu}$$

Check: $\mathbb{E}_{W}[c^2/W] = c^2\,\nu/(\nu-2) = 1$.

## 2. Given W, the noise is Gaussian

$$Y \mid X, W\ \sim\ \mathcal{N}\left(X,\ \sigma^2(W)\, I_D\right),\qquad \sigma^2(W) = \frac{\lambda^2 c^2}{W} \qquad (1)$$

Student noise is Gaussian noise with a random magnitude $\sigma$, set by $W$.

## 3. The Student denoiser is a mixture of Gaussian denoisers

Let $q_G(y,\sigma) = \mathbb{E}_{X\sim p,\,G\sim\mathcal{N}(0,I)}[\,X \mid X+\sigma G=y\,]$ be the Gaussian denoiser. By
the law of total expectation (averaging over $W$ at fixed $Y=y$):

$$q(y,\lambda) = \mathbb{E}_{W\sim p(\cdot\mid Y=y)}\left[\,q_G\left(y,\ \sigma(W)\right)\right] \qquad (2)$$

The answer is the average of Gaussian denoisers over the levels $\sigma(W)$ with weights $p(W \mid Y=y)$. The weights
depend on the input $y$ itself; this is the key point.

## 4. Posterior distribution of W

By Bayes, $p(W\mid y) \propto p(W)\,p(y\mid W)$, where
$p(y\mid W) = \int p(X_\parallel)\,\mathcal{N}_D(y;(X_\parallel,0),\sigma^2 I)\,dX_\parallel$. Since $X_\perp = 0$, the
Gaussian factorizes:

$$\mathcal{N}_D\left(y; (X_\parallel, 0), \sigma^2 I\right) = \mathcal{N}_d\left(y_\parallel; X_\parallel, \sigma^2 I_d\right)\cdot\mathcal{N}_{D-d}\left(y_\perp; 0, \sigma^2 I_{D-d}\right)$$

Along the plane: $\int p(X_\parallel)\,\mathcal{N}_d(y_\parallel; X_\parallel,\sigma^2 I_d)\,dX_\parallel = p(y_\parallel) + O(\sigma^2)$
(assumption: $\sigma$ is small compared with the scale on which $p$ varies). To leading order this does not depend on
$\sigma$: for any magnitude there is a nearby $X_\parallel$ that explains $y_\parallel$. The tangential coordinates say
nothing about $\sigma$.

Perpendicular:

$$\mathcal{N}_{D-d}\left(y_\perp; 0, \sigma^2 I\right) = (2\pi\sigma^2)^{-\frac{D-d}{2}}\ \exp\left(-\frac{|y_\perp|^2}{2\sigma^2}\right)$$

Substitute $\sigma^2 = \lambda^2c^2/W$ and the prior $p(W) \propto W^{\nu/2-1}e^{-\nu W/2}$:

$$p(W\mid y)\ \propto\ W^{\frac{\nu}{2}-1}e^{-\frac{\nu W}{2}}\cdot W^{\frac{D-d}{2}}\ \exp\left(-W\,\frac{|y_\perp|^2}{2\lambda^2c^2}\right)$$

$$\boxed{\ W \mid Y=y\ \sim\ \Gamma\left(a,\ \mathrm{rate}\ b\right),\qquad a = \frac{\nu+D-d}{2},\qquad b = \frac{\nu}{2} + \frac{|y_\perp|^2}{2\lambda^2 c^2}\ } \qquad (3)$$

- Everything the input says about $W$ is one number, $|y_\perp|^2$, the squared distance to the data plane.
- The shape parameter $a \approx 1535$ is huge, so the posterior is narrow: relative s.d. $1/\sqrt{a} \approx 2.6\%$.
- For $W \sim \Gamma(a,b)$: mean $a/b$, $\mathbb{E}[1/W] = b/(a-1)$.

## 5. Two inputs: a training input and a clean point

(a) A training input $y = X+\lambda Z$ with true $W_0$. Then $y_\perp = \lambda c\,G_\perp/\sqrt{W_0}$ and
$|y_\perp|^2 \approx \lambda^2 c^2 (D-d)/W_0$ (the spread of $|G_\perp|^2$ is $\sqrt{2/(D-d)} \approx 2.6\%$). Hence

$$b \approx \frac{\nu}{2}+\frac{D-d}{2W_0},\qquad \mathbb{E}_{W\sim p(\cdot\mid Y=y)}[W] = \frac{a}{b} = W_0\,\frac{\nu+D-d}{\nu W_0 + D - d}\ \approx\ W_0$$

The input itself reveals its $W_0$ to within $\sim 2.6\%$: on training inputs the network effectively learns
$q_G(y,\sigma_0)$, $\sigma_0 = \lambda c/\sqrt{W_0}$.

(b) A clean point $y = x$ on the plane: $y_\perp = 0$, hence $b = \nu/2$:

$$W\mid Y=x\ \sim\ \Gamma\left(\frac{\nu+D-d}{2},\ \frac{\nu}{2}\right),\qquad \mathbb{E}_{W\sim p(\cdot\mid Y=x)}[W] = \frac{\nu+D-d}{\nu}$$

$$\mathbb{E}_{W\sim p(\cdot\mid Y=x)}\left[\sigma^2(W)\right] = \lambda^2c^2\,\frac{\nu/2}{\frac{\nu+D-d}{2}-1} = \lambda^2\,\frac{\nu-2}{\nu+D-d-2} = \lambda^2 s_d^2$$

Hence $q(x,\lambda) \approx q_G(x, s_d\lambda)$ and $T(x,\lambda) \approx T_G(x, s_d\lambda)$: the slice theorem, obtained
directly.

Numbers for $\nu = 5$, $D = 3072$, $d = 6$:

| | training inputs at a given λ | clean point |
|---|---|---|
| W | W₀ ~ Gamma(2.5, 2.5), quantiles 1/50/99%: 0.11 / 0.87 / 3.0 | E[W \| Y=x] = 614 (±2.6%) |
| σ/λ = c/√W | 0.45 / 0.83 / 2.3 | s_d = 0.031 |

![Fig. 1](fig_sigma_over_lambda.png)

Fig. 1. Effective noise level σ/λ at the same nominal λ. Dark: the levels at which the network was trained; dashed: the
posterior at a training input (the input reveals its W₀); light: the posterior at a clean point, 27 times quieter and
outside the training distribution.

## 6. What the network has not seen

At nominal $\lambda$, training inputs have level $\sigma_0 = \lambda c/\sqrt{W_0}$, $W_0 \sim \Gamma(2.5, 2.5)$. For the
level to be as at a clean point, $W_0 \approx 614$ is needed:

$$P_{W_0\sim\Gamma(2.5,\,2.5)}\left(W_0 \geq 614\right) = 10^{-662},\qquad P\left(W_0\geq 154\right) = 10^{-163}\quad(\sigma \leq 2 s_d\lambda)$$

Pairs "$\lambda$ at the input, effective level $0.031\lambda$" do not occur in training. The network output at
$(x,\lambda)$ is an extrapolation of the function learned at levels $\sim\lambda$.

## 7. Why the Gaussian does not break

- The Gaussian has no $W$: $q(y,\lambda) = q_G(y,\lambda)$ for every $y$, including a clean point.
- A query at a clean point asks for the function at the same level at which the network was trained at this $\lambda$.
- The point $x$ itself does not occur in training either: training inputs lie at distance $\approx\lambda\sqrt{D-d}$
  from the plane. But the function at this level has been learned, and the extrapolation to the center works (Arrows:
  MAE 3.3 Full, 2.1 Response).

## 8. What this gives on Arrows (measured)

- The Gaussian model reads $\approx d$ at $\lambda \approx 5$–$20$. Student $\nu=5$ asks about the same level
  $\sigma = 5$–$20$ at $\lambda = \sigma/s_d \approx 160$–$640$.
- At $\lambda \in [160, 640]$ the training inputs have $\sigma_0 \approx 0.8\lambda \approx 130$–$530$: the image is
  drowned in noise, the Bayes answer $\approx$ the data mean, there is nothing to learn. Measured ($\nu=5$, 500 val):
  $L_v$(model) = 0.999 versus $L_v$(analytic part) = 1.000 at $\lambda = 169$; 0.995 versus 0.996 at $\lambda = 410$.
  The network adds nothing there (Fig. 3).
- At $(x, \lambda\approx 160$–$640)$ the model's answer is the pixel analytic part plus an untrained network term. The
  pixel part near $\sigma\approx 1$ counts occupied pixel channels ($\approx$120 per arrow, $\approx$20 per unit of
  $d$), and beyond that it decays identically for all $d$. Result: Response at the selected $\lambda^*$ equals 7.6 for
  every $d$; the curves of all $\nu$ coincide on the $\lambda s_d$ axis, but not with the Gaussian one (Fig. 2).

![Fig. 2](../grid_v2_summary/collapse_b2_v2.png)

Fig. 2. Grid v2, β = 2: mean Response by true d along the λ·s_d axis. All ν < ∞ coincide with one another, but not
with the Gaussian (thick line); near λ·s_d ≈ 1 they return to the pixel count ≈ 20d.

![Fig. 3](../grid_v2_summary/loss_by_t_b2_v2.png)

Fig. 3. Held-out loss by λ: model (solid) and the analytic part alone (dashed); on the right, their ratio. The bands are
the readout window λ ∈ [5, 20]/s_d for each ν. For the Gaussian the window lies where the ratio is 0.2–0.8 (the network
works); for heavy tails, where the ratio is ≈ 1.

(Figures 2–4 are study result files in `grid_v2_summary/` and `sigma_cond/`; they are referenced, not reproduced here.)

## 9. The fix: give the network σ

- During training we sample $W$ ourselves, so $\sigma = \lambda c/\sqrt{W}$ is known.
- $Y_t/t = X + \sigma G$, so the pair can be trained as a Gaussian rectified-flow pair at time $t' = 1/(1+\sigma)$:
  input $t'X + (1-t')G$, targets $X - G$ (velocity) and $G$ (score). The noising of each pair is still exactly Student.
- The model is an ordinary Gaussian rectified flow whose training time is sampled from the law given by
  $t \sim U(0.001, 1)$ and $W \sim \Gamma(\nu/2, \nu/2)$. The Gaussian pixel analytic part is exact for it in every
  cell.
- The readout asks for $q_G(x, \sigma)$ directly, at a level that occurred in training.

Result, seed 0, 2000 test images (scale selected on holdout by the same readout):

| model | Response: MAE | mean Response at true d = 6/12/18/24 | Full: MAE |
|---|---|---|---|
| Gaussian, seeds 0/1/2 | 2.54 / 2.15 / 1.55 | 3.5 / 9.7 / 16.0 / 21.9 (seed 0) | 3.20 / 3.42 / 3.30 |
| ν = 5, network gets λ | 5.95 | 17.9 / 17.9 / 18.0 / 18.0 | 3.63 |
| ν = 5, network gets σ | 1.56 | 6.7 / 12.9 / 19.0 / 24.8 | 3.56 |

![Fig. 4](sigma_vs_grid_n5.png)

Fig. 4. Mean estimate by true d, seed 0: Gaussian, ν = 5 with λ-conditioning, ν = 5 with σ-conditioning. The grey line
is the scale selected on holdout by Full.

> **Correction (2026-11-23).** Sections 8–9 (and the summary in Section 0 and the title) attribute the readout failure
> of the Student-noise models to λ-conditioning and present σ-conditioning as the fix. Later experiments refuted this
> attribution.
>
> - The exact theory in the earlier sections stays valid as a statement about exact posteriors: at a clean point the
>   latent scale concentrates at $\sigma = s_d\,\lambda$, and $s_d = \sqrt{(\nu-2)/(\nu+D-d-2)}$.
> - The attribution is not supported:
>   - (i) λ-conditioned Student models trained with the Gaussian pixel analytic part (grid v1) read $d$ well:
>     $\nu=3$, seed 0, Response MAE 1.27 (mean readout 6.7/12.6/18.2/23.0 for $d$ = 6/12/18/24);
>   - (ii) λ-conditioned models with the corrected per-noise analytic part (grid v2) fail even at $\nu=3000$, where the
>     window shift is only 1.4x: Response is $d$-blind, MAE 5.4–6.0;
>   - (iii) a plain two-head U-Net with no analytic part, λ-conditioned, 97 200 steps, seed 0, reads $d$ at $\nu=5$:
>     Response MAE 2.49 (7.7/12.6/17.7/21.9) at $\lambda^* = 44$, versus the Gaussian 3.37 (the same plain U-Net with
>     no analytic part, Gaussian noise);
>   - (iv) the σ-conditioned run also switched to the Gaussian analytic part, which confounds it.
> - Current interpretation (hypothesis): the corrected per-noise analytic part, not the conditioning variable, causes
>   the failure.
> - The selected $\lambda^* = 44$ of the plain $\nu=5$ model is neither the exact-theory window
>   $[5,20]/s_d = 160$–$640$ nor the Gaussian one ($\lambda \approx 5$–$20$).
> - All results are single-seed.

## 10. What follows and what we do not know

- At a clean point, Student with σ-conditioning is a Gaussian rectified flow with a different training distribution of
  noise levels. The readout kernel is Gaussian; the heavy tail only affects how much training falls on each $\sigma$.
- One seed; the Gaussian's seed spread in Response is 1.55–2.54, so "better than Gaussian" is not shown.
- The derivation is for flat data and $\sigma$ much smaller than the scale on which $p$ varies; curvature changes the
  corrections, but not the gap by a factor $1/s_d \approx 32$.
- Laws with $\beta > 2$ and the ball are not Gaussian scale mixtures: they have no hidden $\sigma$, so the trick does
  not apply.
