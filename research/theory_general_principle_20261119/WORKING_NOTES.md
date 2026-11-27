# Working notes: what the density-slope criterion needs (board, 2026-11-19/20)

Source: the working board of this study (Russian original, not released). Sections 0-5 and 7 of the board summarize
`REPORT.md` and `theorem.tex` and are omitted here; section 9 (open questions about where the material goes) is omitted.
Sections 6 and 8 and sections 10-14a are translated in full. Everything refers to the exact smoothed density
$\rho_\varepsilon$, not to a trained network. Theorem numbers such as 1.6, 1.8, 1.12 follow the numbering of the
compiled `theorem.tex`. Lines marked `> Claude:` are comments by the AI assistant that maintained the board. "Fable" denotes the agent (Fable 5.2) that wrote `REPORT.md` and
`theorem.tex`. References to sections 2, 4.x, 5 and 7 point to the omitted part of the board; their content is in
`REPORT.md`.

---

## 6. Kernel = mixture of balls (link to our $\beta\times\nu$ grid)

For a radial monotone profile $k$: $k(s) = \int \mathbf 1\{s<\tau\}\,(-dk)(\tau)$, hence

$$R^{K}(\varepsilon) = \int S(\varepsilon\tau)\,w_\varepsilon(d\tau),\qquad S(r) = \frac{r\,m'(r)}{m(r)},\qquad
w_\varepsilon(d\tau)\propto m(\varepsilon\tau)\,(-dk)(\tau).$$

The criterion of any radial kernel is a weighted average of ball criteria over radii. For the Gaussian and $d$-dimensional
data the weight is the chi law with $d+2$ degrees of freedom: the criterion at noise level $\varepsilon$ probes radii
around $\varepsilon\sqrt{d+1}$. Median and 5–95% quantiles of $\tau$: $d=1$: 1.54 (0.59–2.80); $d=10$: 3.37 (2.29–4.59);
$d=100$: 10.07 (8.93–11.25). Check (`ex9`): direct Gaussian criterion 1.232531 = weighted average of balls 1.232531.

> Claude: this is directly about our experiment. The kernel profile sets the **window of radii** over which the slope of
> the neighbor count is averaged. For the radial Student kernel $k(t) = (1+t^2/\nu)^{-(\nu+D)/2}$ the weight is
> $\propto \tau^{d+1}(1+\tau^2/\nu)^{-(\nu+D+2)/2}$: a heavy tail widens the window, while at large $D$ the factor
> $(\nu+D+2)$ shrinks it towards the Gaussian one with a different scale — the same effect as in section 4g of the
> prior_pointiness board (at $D=784$ only $\beta$ has an effect). This could explain the width of the step in the grid
> without training. The link is my hypothesis; I have not checked it numerically.

---

## 8. My assessment (Claude)

**Strong (can be relied on):** 4.1 (Gaussian ⇔ regular variation of the ball mass), 4.2 (necessity of (A1′)),
4.4 (weakening of the kernel condition, a cheap fix), counterexample 5(a).

**Weak point of the presentation:** item (b) of the "unified theorem" (see section 2).

**Not checked:**
- references: Feller vol. 2 ch. XIII §5, Bingham–Goldie–Teugels theorem 1.7.1, Mattila 1995 ch. 14–17, Mattila 2005,
  the exact statement of Mason 1982 — Fable cited the numbers from memory;
- lemma 4 (I did not check it line by line);
- everything concerns the exact density; what a trained smooth network outputs for kernels with a jump is an open
  question.

**Not proven by Fable itself:** kernels with an unbounded radial derivative at the edge, jumps on surfaces to which rays
are tangent, the limit of the Jacobian for kernels with a jump on curved data.

---

## 10. Theorem 1.6 versus the paper: condition by condition (answer to the author's question of 2026-11-20)

> Claude: short answer — for the criterion we use (the derivative in $\log\varepsilon$), theorem 1.6 is **not
> stronger** than our master theorem. The improvements lie in corollary 1.8 and theorem 1.12, not in 1.6.

Notation common to the paper and Fable. Magnified data around $x$: $T_\varepsilon(u) = (u-x)/\varepsilon$.
- Paper: $\nu_{x,\varepsilon} = \varepsilon^{-d}(T_\varepsilon)_\#\mu$ (normalization by $\varepsilon^d$).
- Fable: $\bar\nu_{x,\varepsilon} = (T_\varepsilon)_\#\mu\,/\,m(\varepsilon)$, $m(\varepsilon) = P_{X\sim\mu}(\|X-x\|\le\varepsilon)$
  (normalization by the ball mass; the mass of the unit ball equals 1).
- The check: $\check\nu(A) = \nu(-A)$, the reflection. It is needed because the kernel is evaluated at $(x-u)/\varepsilon$,
  while the magnification is at $(u-x)/\varepsilon$. This is in the paper as well: $\check\nu_x$ in (A2).
- Tangent measures $\mathcal T_x$: all subsequential limits of $\bar\nu_{x,\varepsilon_n}$. In the paper, (A1) requires the
  limit to be unique.

| | Paper, master theorem (density part, additive noise) | Fable, theorem 1.6 | Fable, corollary 1.8 / theorem 1.12 |
|---|---|---|---|
| Data | (A1): $\nu_{x,\varepsilon}\to\nu_x\neq0$, a single limit, hence $m(r)/r^d\to c$ | (A1′): $m(2r)/m(r)$ bounded; every limit is homogeneous of degree $d$ | the same (A1′); for radial kernels (1.12) only $m(ar)/m(r)\to a^d$, **no tangent measures** |
| Kernel smoothness | $K\in C^1$ | (V1): $K$ is continuous $\check\nu$-almost everywhere (discontinuities not where the data are) | no jumps along rays (kinks allowed) **or** jumps on sets $E_i$ + thin-shell condition on the data |
| Tails | (A2): $\int_{\|z\|>R} W_K\,d\check\nu_{x,\varepsilon}\to0$, $W_K = K+\|z\|K+\|\nabla K\|+\|z\|\|\nabla K\|$ | (V2): the same with $K$ only | the same with $K+\|z\cdot\nabla K\|$ |
| Kernel sees the data | $\int K\,d\check\nu_x>0$ | (V3): $\liminf\Phi_K(\varepsilon)/m(\varepsilon)>0$ — the same | the same |
| Conclusion | $R(\varepsilon)\to d$ (derivative) | (a) only the secant $R(\varepsilon;h)\to d$ at fixed $h$; (b) derivative $\Leftrightarrow$ condition (9) of the PDF, which has to be checked separately | $R(\varepsilon)\to d$ (derivative) |
| Converse | none | (b) is "if and only if", but the condition is almost equal to the conclusion | Gaussian: $\Leftrightarrow$ $m\in RV_d$ (1.12(c)); all smooth compactly supported kernels: $\Leftrightarrow$ (A1′) (1.11) |

What condition (9) of item (b) is (the formula number in the PDF). $A_\varepsilon(h) = [\Phi_K(\varepsilon e^{h}) - \Phi_K(\varepsilon)]/(h\,m(\varepsilon))$ is
the difference quotient in $\log\varepsilon$. The condition: for small $\varepsilon$ these quotients almost do not depend
on the step $h$ when $h$ is small. This is exactly "the derivative in $\log\varepsilon$ exists uniformly", i.e. almost
the conclusion itself.

**What is actually new compared with the paper** (all for the exact density):
1. **Kernels with a jump** (ball, cube, any convex body): not covered in the paper at all. In Fable: covered under the
   thin-shell condition (corollary 1.8); on a $C^1$ manifold with density continuous at $x$ it holds (corollary 1.17);
   without it the statement is false (example 1.18: the ball oscillates in $[0.5, 1.5]$, although (A1) holds).
2. **Kernels with kinks** (Laplace, triangular, Epanechnikov): not covered in the paper ($C^1$). In Fable: covered without
   any additional conditions on the data; the tail weight has two terms instead of four.
3. **Radial kernels without tangent measures** (1.12): from the data only a function of one variable $m(r)$ is needed,
   regular variation $m(ar)/m(r)\to a^d$. For the Gaussian this is necessary and sufficient.
4. **Necessity** (1.11): (A1′) cannot be weakened if we want convergence for all smooth compactly supported kernels.
5. (A1) → (A1′): formally weaker (a slowly varying factor, drift of the shape), practically useless.

**Why tangent measures cannot be avoided in the general case.** Spiral (example B, section 5): $m(r) = r$ exactly, i.e.
the "neighbor count" is ideal, yet the anisotropic Gaussian oscillates in $[0.573, 1.855]$. A non-radial kernel sees the
**shape** of the neighbor cloud, not only the number of neighbors; a condition on $m(r)$ alone is not sufficient for it.
The tangent measure can be stated without measure theory: the law of the neighbor cloud $W_r = (X-x)/r$ conditional on
$\|X-x\|\le r$, $X\sim\mu$, converges as $r\to0$ (section 7 of the board). (A1′) in this language: for every limit law,
$\|W\|^d$ is uniform on $(0,1)$ and the direction $W/\|W\|$ is independent of $\|W\|$; the direction law itself may wander
slowly.

---

## 11. Data condition 1 ("the number of neighbors grows as a power"): formally, and why it breaks on fractals

$m(r) = P_{X\sim\mu}(\|X-x\|\le r)$ is the fraction of the data in the ball of radius $r$ around $x$.

**Three levels, from weak to strong:**

| | Formula | In words |
|---|---|---|
| (0) numerical dimension | $\dfrac{\log m(r)}{\log r}\to d$ | growth order $r^d$ "up to any bounded factor" |
| (1) regular variation | $\dfrac{m(ar)}{m(r)}\to a^{d}$ as $r\to0$ for **every** $a>0$ | enlarge the radius $a$ times and there are $a^d$ times more neighbors, at every small scale |
| (2) level (A1) | $\dfrac{m(r)}{r^{d}}\to c\in(0,\infty)$ | the density of dimension $d$ exists |

$(2)\Rightarrow(1)\Rightarrow(0)$, the converses are false. Equivalent forms of (1):
- $m(r) = r^{d}L(r)$ with slowly varying $L$: $L(ar)/L(r)\to1$ (e.g. $L=$ const, $\log(1/r)$, $1/\log(1/r)$);
- the secant slope on any fixed window in $\log r$ converges: $\dfrac{\log m(e^{h}r)-\log m(r)}{h}\to d$ for every $h\ne0$.

Theorem 1.12(c): the Gaussian criterion $R(\varepsilon)\to d$ $\Longleftrightarrow$ (1).

**Why (1) is needed and not (0).** Write $\log m(r) = d\log r + \log L(r)$. Condition (0) requires only
$\log L(r)/\log r\to0$: any bounded oscillation of $\log L$ is divided by $\log r\to-\infty$ and vanishes. The criterion,
however, is a **slope**, a derivative in $\log\varepsilon$; it sees the oscillation of $\log L$ in full. (1) is exactly
the requirement that $\log L$ stops changing on any window of fixed width in $\log r$.

### Fractal: the Cantor set, $x=0$ (`cantor_readout.py`, exact sums over $2^{22}$ points)

The Cantor measure (middle thirds), $x = 0$ is the left end of the support. Self-similarity: the left third is a copy of
the whole, scaled down by a factor of 3, with half the mass, hence
$$m(r/3) = \tfrac12\,m(r)\quad(r\le1).$$
Hence $m(r) = r^{d}P(\log r)$ with $d = \log2/\log3\approx0.631$ and a function $P$ that is **periodic** in $\log r$ with
period $\ln3$: $P(\log r-\ln3) = \dfrac{m(r)/2}{r^{d}/3^{d}} = P(\log r)$, since $3^{d}=2$. $P$ is not constant (the Cantor
set has a gap on $[1/3, 2/3]$, and $m$ is flat there). Then
$$\frac{m(ar)}{m(r)} = a^{d}\,\frac{P(\log r+\log a)}{P(\log r)},$$
which depends on $r$ for every $a$ except $a = 3^{k}$. There is no limit: (1) is violated. (0) holds, since $P$ is
bounded.

| Quantity (three periods, $r,\varepsilon\in[3^{-14},3^{-11}]$) | Values |
|---|---|
| $m(r)/r^{d}$ | 0.648 … 1.000 ((2) needs a constant) |
| $m(2r)/m(r)$ | 1.000 … 2.000 ((1) needs $\to2^{d}=1.549$) |
| secant slope with factor 2 | 0.000 … 1.000 |
| secant slope with factor 3 | 0.631 (exactly $d$: the factor coincides with the self-similarity) |
| Gaussian criterion $R(\varepsilon)$ ($D=1$) | 0.566 … 0.695, average over a period 0.631 |
| ball criterion $r\,m'(r)/m(r)$ | undefined: $m'=0$ almost everywhere (the measure is singular) |

The Gaussian criterion is exactly periodic: 0.6235 at $\varepsilon = 3^{-14}, 3^{-13}, 3^{-12}$ and 0.6450 at
$\varepsilon = 1.7\cdot3^{-14}, 1.7\cdot3^{-13}, 1.7\cdot3^{-12}$. Reason: $\Phi_K(\varepsilon/3)\approx\tfrac12\Phi_K(\varepsilon)$
(the right third lies at distance $\ge 2/3$ from zero and carries almost no weight at small $\varepsilon$), hence
$\log\Phi_K(\varepsilon) = d\log\varepsilon + (\text{periodic function of } \log\varepsilon) + o(1)$, and
$R(\varepsilon) = d + (\text{its derivative})$, an oscillation around $d$ with zero mean over a period.

**The mechanism is discrete scale invariance, not the "fractality" of the support.** The picture repeats under
magnification by exactly a factor of 3 and changes between these magnifications. The same happens on a smooth support:
the paper's counterexample is a line with density $\tfrac45(1+\tfrac12\cos\log t)$, Gaussian criterion 0.667 … 1.333.
Conversely, a measure invariant under **all** dilations (an exact cone) satisfies the condition for any $d$, including a
fractional one.

**What follows in practice.** Regressing $\log\rho_\varepsilon$ on $\log\varepsilon$ over a window covering whole periods
(as in LIDL) gives $d$; the derivative at a single point oscillates. The wider the window of radii over which the kernel
averages (section 6), the smaller the amplitude: the Gaussian smooths the oscillation down to $\pm0.065$, while the ball,
with its zero window width, gives nothing meaningful at all.

---

## 12. How fractal dimension is defined then

> Claude: all standard fractal dimensions are limits of **ratios of logarithms** (level (0) of section 11). This is
> deliberate: for self-similar sets the mass and the covering number have the form $r^{d}\times$(a periodic function of
> $\log r$), and the ratio of logarithms damps this oscillation. The slope (derivative) does not damp it.

**Dimensions of a set $A$:**
- *Hausdorff.* $\mathcal H^{s}_\delta(A) = \inf\{\sum_i (\operatorname{diam}U_i)^{s} : A\subset\bigcup_i U_i,\
  \operatorname{diam}U_i\le\delta\}$, $\mathcal H^{s}(A) = \lim_{\delta\to0}\mathcal H^{s}_\delta(A)$;
  $\dim_H A = \inf\{s : \mathcal H^{s}(A) = 0\}$. Covers of any size and shape; the finest one.
- *Box-counting (Minkowski).* $N(\delta)$ is the minimal number of balls (cubes) of diameter $\delta$ covering $A$;
  $\dim_B A = \lim_{\delta\to0}\dfrac{\log N(\delta)}{\log(1/\delta)}$ (if the limit exists; otherwise upper and lower).
  Cantor: $N(3^{-k}) = 2^{k}$, hence $\log2/\log3$. For $\delta$ between powers of 3 the ratio $N(\delta)/\delta^{-d}$
  oscillates, but under the logarithm divided by $\log(1/\delta)$ this vanishes.

**Dimensions of a measure $\mu$ (closer to LID):**
- *Local (pointwise) dimension* is exactly the "numerical local dimension" of our paper:
  $$d_\mu(x) = \lim_{r\to0}\frac{\log m(r)}{\log r},\qquad m(r) = P_{X\sim\mu}(\|X-x\|\le r)$$
  (lower and upper via $\liminf$ and $\limsup$). For the Cantor measure $d_\mu(x) = \log2/\log3$ at $\mu$-almost every
  point. The Hausdorff dimension of a measure is the essential infimum of the lower local dimension (mass distribution
  principle, Frostman).
- *Correlation* (Grassberger–Procaccia; this is the one estimated from samples): $C(r) = P_{X,X'\sim\mu\ \text{indep.}}(\|X-X'\|\le r)
  = \mathbb E_{x\sim\mu}[m_x(r)]$, $D_2 = \lim_{r\to0}\log C(r)/\log r$.
- *Information* $D_1$ and the whole Rényi ladder $D_q$ (multifractal spectrum): the same with $\mathbb E_{x\sim\mu}[m_x(r)^{q-1}]$.
  For multifractals they differ; for the Cantor measure they all equal $\log2/\log3$.

**Link to our criterion.** The slope between the scales $\varepsilon$ and $\varepsilon_0$ is the average of the criterion
over $\log\varepsilon$ on this interval:
$$\frac{1}{\ln(\varepsilon_0/\varepsilon)}\int_{\ln\varepsilon}^{\ln\varepsilon_0} R(e^{t})\,dt
 = \frac{\ln\Phi_K(\varepsilon_0)-\ln\Phi_K(\varepsilon)}{\ln\varepsilon_0-\ln\varepsilon}\ \xrightarrow[\varepsilon\to0]{}\ d_\mu(x),$$
if the local dimension exists and $\Phi_K(\varepsilon)/m(\varepsilon)$ is bounded above and below (this is provided by the
doubling condition $m(2r)/m(r)\le C$ plus "the kernel sees the data" and the tails). That is, **fractal (local)
dimension = average of our criterion over the logarithm of the scale**; the criterion itself at a point may oscillate. On
the Cantor set: the average over a period is 0.631 = $\log2/\log3$, while $R(\varepsilon)$ itself wanders in
0.566 … 0.695 (section 11).

**Why LID theory (and we) take not level (0) but something stronger.**
- The definition of LID through the slope, $\lim r\,m'(r)/m(r)$ (Houle 2017), and the limit of our criterion require
  level (1); for self-similar fractals it fails.
- Our (A1) is level (2). By Marstrand's theorem, if the limit $m(r)/r^{s}$ exists, is positive and finite on a set of
  points of positive $\mu$-measure, then $s$ is an integer. Hence under (A1) there are no fractional dimensions almost
  everywhere at all; a fractional $d$ is possible only at isolated points (the vertex of an exact cone).
- Bottom line: the "fractal dimension" exists where our limit does not exist; they coincide where condition 1 holds, and
  then it is the ordinary dimension of a piece of a manifold (almost everywhere).

---

## 13. The author's proposal: a theorem for the criterion averaged over $\log\varepsilon$ (Cesàro-like)

> **The author's decision (2026-11-20): not adopted** — fractals are not needed for the paper. The section is kept for
> the record.

> Claude: the idea works and gives the most general statement of all: any kernel (ball, cube, anisotropic Gaussian,
> kinks), no tangent measures, fractals included, an explicit rate. The price is that the statement concerns the average
> over a window of scales, not the criterion at a single point; in practice the window width is bounded above by
> curvature and below by the model error.

**Averaged criterion.** A window of width $H$ in $\log\varepsilon$, with right end $\varepsilon$:
$$\bar R_H(\varepsilon) = \frac1H\int_{\ln\varepsilon-H}^{\ln\varepsilon} R(e^{t})\,dt
 = \frac{\ln\Phi_K(\varepsilon)-\ln\Phi_K(\varepsilon e^{-H})}{H}.$$
The second equality is exact (lemma 0); the right-hand side is defined also for kernels that have no derivative (ball).
This is the same secant slope as in the LIDL regression.

**Proposition (candidate).** Suppose that at the point $x$, for small $r\le r_0$,
$$c\,r^{d}\ \le\ m(r)\ \le\ C\,r^{d}\qquad(\text{local Ahlfors regularity}),$$
and the kernel $K\ge0$ is measurable, $K\ge\kappa>0$ on the ball $B(0,\delta)$ and $K(z)\le C_K(1+\|z\|)^{-\beta}$ with
$\beta>d$. Then there is a constant $A$ (depending on $c, C, r_0, \kappa, \delta, C_K, \beta, d$) such that for all small
$\varepsilon$ and all $H>0$
$$\bigl|\bar R_H(\varepsilon) - d\bigr|\ \le\ \frac{A}{H}.$$

*Proof (two bounds).* Lower: $\Phi_K(\varepsilon)\ge\kappa\,m(\delta\varepsilon)\ge\kappa c\,\delta^{d}\varepsilon^{d}$.
Upper: split the data into shells $\|x-X\|\in(2^{j-1}\varepsilon, 2^{j}\varepsilon]$; on shell $j$ the kernel is at most
$C_K2^{-(j-1)\beta}$, and the mass of the shell is at most $m(2^{j}\varepsilon)\le C'(2^{j}\varepsilon)^{d}$ (for $r>r_0$ we
use $m\le1\le(r/r_0)^{d}$). The sum $\sum_j 2^{-(j-1)\beta+jd}$ is finite for $\beta>d$, so
$\Phi_K(\varepsilon)\le C_1\varepsilon^{d}$. Altogether $\ln\Phi_K(\varepsilon) = d\ln\varepsilon + O(1)$ with a bounded
remainder $\le A = \ln(C_1/c_1)$, and the difference of two such expressions, divided by $H$, differs from $d$ by at most
$A/H$. $\square$

Without Ahlfors regularity, with only the existence of the local dimension $d_\mu(x)$ (level (0) of section 11) and the
doubling condition, the same argument gives convergence of the average from $\varepsilon$ to a fixed $\varepsilon_0$ to
$d_\mu(x)$, but without a rate (section 12).

**Overall picture: the narrower the window, the more is needed from the data.**

| Window width in $\log\varepsilon$ | What is needed from the data | From the kernel | Where proven |
|---|---|---|---|
| $H\to\infty$, error $\le A/H$ | $c\,r^{d}\le m(r)\le C\,r^{d}$ (fractals pass) | sees the data, tail $\beta>d$ | proposition above |
| $H$ fixed | $m(ar)/m(r)\to a^{d}$ (+ shape of the cloud for non-radial kernels) | + continuous where the data are | Fable 1.6(a), 1.12(a) |
| $H\to0$ (derivative) | the same + thin shells for jumps | + no jumps along rays, or thin shells | our theorem, Fable 1.8, 1.12 |

**Numbers** (`window_average.py`, Gaussian kernel, largest $|\bar R_H - d|$ over $\varepsilon$):

| $H$ | 0.25 | 1.00 | $\ln3=1.10$ | 2.00 | $2\pi=6.28$ | 8.00 |
|---|---|---|---|---|---|---|
| Cantor, $d=0.631$ (period $\ln3$) | 0.059 | 0.0063 | 0.0000 | 0.0061 | 0.0039 | 0.0069 |
| line from the paper's counterexample, $d=1$ (period $2\pi$) | 0.332 | 0.318 | 0.315 | 0.276 | 0.0000 | 0.062 |

The error is not monotone in $H$: it is zero when the window is an integer number of periods, and at most $A/H$
otherwise. In the paper's example the period in $\log\varepsilon$ is $2\pi$: for averaging to help, the window must
cover $e^{2\pi}\approx535$, i.e. 2.7 orders of magnitude of scale.

**What this gives for the paper (my assessment).**
- *Pro:* a single data condition in the form "the number of neighbors lies between $c\,r^{d}$ and $C\,r^{d}$",
  understandable without measure theory; any kernel; an explicit rate; a justification of estimators based on regression
  over scales (LIDL).
- *Con:* in the experiments we read Full at a single point $\lambda$ (selected on a held-out set or by Kneedle), so the
  pointwise theorem remains necessary. The proof is trivial; it cannot be presented as the main theorem, but it can as a
  proposition or a remark. The constant $A$, the oscillation amplitude, is not known in advance.
- *Link to the seed pilot:* the selected $\lambda$ jumps between seeds by 8–11 grid steps. Full averaged over a window in
  $\lambda$ can be computed on the curves already saved (no training) to check whether the spread across seeds decreases
  and at what cost in bias. This is a proposal, not launched.

---

## 14. Data condition 2 ("shape of the neighbor cloud"): formally, without tangent measures

**Neighbor cloud.** The neighbors of $x$ in the ball of radius $r$, stretched to the unit ball:
$$U_r = \frac{X-x}{r}\ \text{ conditional on } \|X-x\|\le r,\quad X\sim\mu;\qquad \rho_r = \|U_r\|\ (\text{distance}),\quad
\theta_r = U_r/\|U_r\|\ (\text{direction}).$$

| | Formula | In words |
|---|---|---|
| Condition 1 | $P(\rho_r\le a) = \dfrac{m(ar)}{m(r)}\to a^{d}$ for all $a\in(0,1)$ | the distance to a neighbor raised to the power $d$ is asymptotically uniform on $[0,1]$ |
| Condition 2 | $\mathrm{Law}(\theta_r\mid\rho_r\le a) - \mathrm{Law}(\theta_r)\to0$ (weakly) for all $a\in(0,1)$ | the direction to a neighbor is asymptotically independent of the distance to it |

**This is exactly Fable's (A1$'$).** Under doubling, every sequence $r_n\to0$ has a subsequence along which
$\mathrm{Law}(U_{r_n})$ converges; the limit is a tangent measure restricted to the unit ball and normalized. The measure
is $d$-homogeneous ($\nu(aA) = a^{d}\nu(A)$) $\iff$ in polar coordinates $\nu = d\,s^{d-1}ds\otimes\sigma(d\theta)$, i.e.
the radius raised to the power $d$ is uniform and independent of the direction. Conditions 1+2 state the same for all
small $r$ at once.

**Difference from the paper.** The paper's (A1): the law of $U_r$ converges to a **single** limit (and
$m(r)/r^{d}\to c$). Fable allows the directions to drift, but more slowly than on any fixed range of scales — just as
condition 1 allows a slowly varying factor $L(r)$. Fable's example 5: a spiral with $\theta(t) = 2\sqrt{\log(1/t)}$,
(A1$'$) holds, (A1) does not; the criterion of the anisotropic Gaussian converges, but $|R-1|$ is still 0.13 at scales
$10^{-128}\ldots10^{-64}$. No practical use.

**Why only non-radial kernels need it.** $\Phi_K(\varepsilon) = \mathbb E_{X\sim\mu}[K((x-X)/\varepsilon)]$. A radial
$K(z) = k(\|z\|)$ sees only the distance, so $\Phi_K$ depends only on $m$. A non-radial kernel also weighs the direction;
if the law of the direction of neighbors at distance $s$ depends on $s$, then as $\varepsilon$ changes the kernel "looks"
at a different set of directions, and an extra term is added to the slope.

**Fable's example B** (exact computation): $X = T(\cos\theta(T), \sin\theta(T))$, $T\sim\mathrm{Uniform}(0,1)$,
$\theta(t) = 1.2\sin(\log t)$, $x = 0$. Distance $=T$, so $m(r) = r$ exactly (condition 1 holds perfectly). The
direction is a function of the distance and swings by $\pm1.2$ rad ($\pm69^\circ$) with period $2\pi$ in the $\log$ of
the distance: condition 2 is violated.

| Kernel | Criterion on example B |
|---|---|
| isotropic Gaussian, radial Laplace, Student $\nu=3$, triangular, ball | 1.000000 (exactly) |
| product of logistics over coordinates | 0.968 … 1.033 |
| coordinate-wise Laplace | 0.969 … 1.046 |
| anisotropic Gaussian $\sigma = (1, 0.3)$ | 0.573 … 1.855 |
| uniform cube | 0.541 … 2.930 |

**For our paper.**
- Radial: diffusion (Gaussian), rectified flow with a Gaussian source, t-Flow, the whole $\beta\times\nu$ grid — for Full,
  condition 2 is not needed.
- Non-radial: logistic flow matching (product of logistics, `models/native_logistic.py`). Condition 2 is needed, but the
  sensitivity is weak: $\pm3\%$ under a swing of the direction by $\pm69^\circ$.
- Response sees the shape of the cloud for any kernel (not only a non-radial one): for example, at the end of a curve the
  isotropic Gaussian gives Full $\to1$, while Response $\to 1-2/\pi\approx0.36$ (the posterior law of the distance is
  half-normal).
- Holds on a C¹ manifold with continuous density, at a boundary, at a corner, on a union of pieces; it is violated only
  by curves that wiggle at all scales — exotica of the same kind as fractals.

### 14a. The same, more simply

**The question behind the condition:** in which direction from $x$ do the neighbors at distance about $s$ lie, and does
this change as $s$ decreases?

**Formula.** A sector of directions $A$ (for example, "$\pm15^\circ$ from the horizontal");
$p_A(r)$ = the fraction of neighbors in the ball of radius $r$ that lie in the sector $A$. Condition 2:
$$p_A(r/2) - p_A(r)\ \to\ 0\quad(r\to0)\quad\text{for every sector }A$$
(and with any fixed factor in place of 2). A line along the horizontal: $p_A(r) = 1$ for all $r$, so the condition
holds.

**Violation.** The curve of example B: the point at distance $t$ lies at the angle $1.2\sin(\log t)$ rad; $m(r) = r$
exactly.

| distance $t$ | $10^{-2}$ | $3\cdot10^{-3}$ | $10^{-3}$ | $3\cdot10^{-4}$ | $10^{-4}$ | $3\cdot10^{-5}$ |
|---|---|---|---|---|---|---|
| angle | $68^\circ$ | $31^\circ$ | $-40^\circ$ | $-67^\circ$ | $-15^\circ$ | $58^\circ$ |

| $r$ | 0.01 | 0.005 | 0.002 | 0.001 | 0.0005 |
|---|---|---|---|---|---|
| $p_A(r)$, $A = \pm15^\circ$ | 0.09 | 0.17 | 0.27 | 0.04 | 0.07 |

**Who notices.** The window of the isotropic Gaussian is round: it counts neighbors up to distance $\sim\varepsilon$ in
every direction, $\Phi\approx m(\varepsilon) = \varepsilon$, slope exactly 1. The window of the anisotropic Gaussian
$\sigma = (1, 0.3)$ is an ellipse: in the direction $\varphi$ it reaches out to $g(\varphi)\varepsilon$,
$g(\varphi) = (\cos^2\varphi + \sin^2\varphi/0.09)^{-1/2}$:
$g = 1,\ 0.53,\ 0.41,\ 0.32$ at $\varphi = 0^\circ, 30^\circ, 45^\circ, 68^\circ$. Hence
$\Phi(\varepsilon)\approx\varepsilon\cdot g(\text{angle of the curve at distance }\varepsilon)$,
$\log\Phi = \log\varepsilon + \log g(\ldots)$, and the slope $= 1 + \dfrac{d\log g(\ldots)}{d\log\varepsilon}$ oscillates:
exactly 0.573 … 1.855.
