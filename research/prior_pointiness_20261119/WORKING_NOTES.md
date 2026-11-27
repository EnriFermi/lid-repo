# Where the dependence of MAE on ν comes from (2026-11-22)

Working notes (board) of the prior-pointiness study, translated from Russian in full; only the board's instruction on
how to mark comment lines is omitted.

## Question

Models with $\nu\approx3$–5 have a smaller MAE of the LID estimate than the Gaussian model. A better-learned field does not explain this: by the loss these models are not learned better. We need to understand where the gain comes from.

## What was measured

The protocol reads the model trace $T_\theta(x,\lambda)$ at one value $\lambda^*$, selected on held-out points. We decompose the error at a point $x$ into two parts:
$$T_\theta-d=\underbrace{(T_\theta-T^\star)}_{\text{model error}}+\underbrace{(T^\star-d)}_{\text{bias of the estimator itself}}.$$
Here $T^\star(x,\lambda)=\operatorname{tr}\partial_y\mathbb E_{X\sim p(\cdot\mid Y=y)}[X]\big|_{y=x}$ is the exact trace for the model's noise, where $X\sim\mu$, $Y=X+\lambda Z$, $Z\sim K$. The second part does not depend on training: it is the error of the estimator even for a perfectly learned model.

Both parts were computed for all 525 models at their own $\lambda^*$, on 256 test points, signed and averaged over the points. Below, $a$ is the mean estimator bias, $\delta$ the mean model error, $m$ the model's MAE on the same points. The numbers below are means over three seeds, Full selection rule.

## 1. The exact estimate at $\lambda^*$ underestimates $d$

On all tasks except the spiral, $a<0$. The cause is the shape of the exact curve at small $\lambda$: at a data point
$$T^\star-d\approx\lambda^2s_d^2\,\Delta\log p(x),$$
and near density maxima $\Delta\log p<0$, so the curve approaches $d$ from below. The models cannot take $\lambda$ arbitrarily small: their curves deteriorate there. Therefore they select $\lambda^*\sim10^{-2}$–$10^{-1}$, where the shortfall is still noticeable.

The size of the shortfall is proportional to $s_d^2$, the variance of the slice of the kernel onto the data plane. For Student $s_d^2=(\nu-2)/(\nu+D-d-2)$: the heavier the tail, the smaller it is. In other words, the exact curve is shifted to the right by a factor $1/s_d$, and at the same $\lambda$ it is closer to $d$.

On sphere4 at $\beta=2$ this is seen directly. Models with $\nu=2.5$ select $\lambda^*=0.088$, and the shortfall there is 0.024. Gaussian ones select $\lambda^*\approx0.03$, and the shortfall is 0.158.

## 2. At $\beta=2$ the gain comes precisely from this, and $\nu=2.5$ loses because of the model

gaussian4, $\beta=2$:

| | ν=2.5 | 3 | 5 | 10 | 30 | ∞ |
|---|---|---|---|---|---|---|
| $a$ (estimator) | −0.014 | −0.023 | −0.005 | −0.060 | −0.106 | −0.137 |
| $\delta$ (model) | +0.090 | −0.014 | −0.027 | +0.032 | +0.031 | −0.003 |
| $m$ (MAE) | 0.159 | 0.149 | 0.107 | 0.130 | 0.186 | 0.249 |

From $\nu=\infty$ to $\nu=5$ the model error stays near zero, while the estimator shortfall drops from 0.137 to 0.005. The MAE drops from 0.249 to 0.107. On this task the gain comes from the estimator itself. Over all 7 tasks (geometric mean of the ratio to the Gaussian cell), from $\nu=\infty$ to $\nu=5$ $\langle\lvert T^\star-d\rvert\rangle$ drops 4-fold and $\langle\lvert T_\theta-T^\star\rvert\rangle$ 1.4-fold: the main contribution comes from the estimator, but the model at $\lambda^*$ is also more accurate.

At $\nu=2.5$ the shortfall is already small, but the model error grows: here +0.090, on sphere4 +0.176. This agrees with the score at $t^*$ being learned worse: the unlearned fraction is 1.68 times the Gaussian one. Hence the MAE minimum near $\nu=3$–5. A heavier tail reduces the estimator bias, while with too heavy a tail the model deteriorates.

## 3. At $\beta=8$ the sign of the model error decides

For $\beta=8$ the kernel slice is wide ($s_d^2>1$ for all $\nu$), so the estimator shortfall is large and almost independent of $\nu$. gaussian4:

| | ν=2.5 | 3 | 5 | 10 | 30 | ∞ |
|---|---|---|---|---|---|---|
| $a$ | −0.156 | −0.136 | −0.162 | −0.172 | −0.084 | −0.182 |
| $\delta$ | +0.127 | +0.100 | +0.112 | +0.016 | −0.107 | −0.208 |
| $m$ | 0.098 | 0.105 | 0.105 | 0.189 | 0.268 | 0.535 |

$\lambda^*$ is selected so that the model curve is closest to $d$.
- At $\nu\le5$ the model overestimates the trace. Then there is a $\lambda$ where the model's overestimate cancels the estimator's shortfall, and the MAE is about 0.10.
- At $\nu=\infty$ the model underestimates the trace, the errors add up, and no $\lambda$ of the grid brings the curve to $d$: MAE 0.535.

The same on sphere4. The good $\beta=8$ cells are good because of cancellation, not because of accuracy.

## 4. Consequences

The accuracy of the model trace alone does not predict the MAE. The ranks of the cells by trace error at $\lambda^*$ coincide with the ranks by MAE where the estimator is unbiased: on spaghetti $a\approx0$, Spearman correlation 0.98. Where the estimator bias changes sign, the ranks do not coincide: on the spiral −0.32.

The MAE minimum near $\nu=3$–5 is not related to a better-learned field. The unlearned fraction for the score at $t^*$ grows monotonically as the tail gets heavier: at $\beta=2$ from 1 for the Gaussian to 1.68 at $\nu=2.5$. For the velocity at $\nu\le3$ this fraction is not measurable: the error has infinite variance, and a single draw with $\lVert Z\rVert\approx230$ gives 2/3 of the whole sum.

## 5. Hypothesis: why the quality curve in $\nu$ is U-shaped

Observation. MAE of Response (protocol, 1000 points), ratio to the Gaussian cell, geometric mean over 7 tasks:

| | ν=2.5 | 3 | 5 | 10 | 30 | ∞ |
|---|---|---|---|---|---|---|
| β=2 | 0.78 | 0.63 | 0.58 | 0.68 | 0.82 | 1 |
| β=8 | 0.67 | 0.54 | 0.61 | 0.81 | 1.09 | 1.50 |

The hypothesis consists of four links.

1. Within a $\beta$ row, a heavier tail decreases $s_d$ and shifts the exact curve to the right by a factor $1/s_d$. This is proven (the expansion above and mixing over scales).
2. A trained model is reliable only at $\lambda$ not below some threshold, and this threshold hardly depends on $\nu$. This is an assumption. Indirect support: the models never select the edge of the grid and select $\lambda^*$ of the same order for all $\nu$.
3. Links 1 and 2 imply the right branch. The shift of the curve gives the selection of $\lambda$ a margin, which is spent in one of two ways:
   - a smaller estimator bias at the same $\lambda$: mostly so at $\beta=2$;
   - the same bias at a larger $\lambda$, where the model is more accurate: so at $\beta=8$, where heavy-tailed models select $\lambda^*$ 2–5 times larger (gaussian4 0.023 versus 0.0095, sphere4 0.036–0.056 versus 0.004–0.0095).

   In both cases the MAE drops as the tail gets heavier.
4. The left branch is the model itself. With too heavy a tail the field is learned worse, and the model error at any $\lambda$ grows faster than the estimator bias drops. The cause is not established. Candidate: rare huge $\lVert Z\rVert$ in the training inputs and targets give gradients with very large variance.

On top of these links acts the sign. $\lambda^*$ looks for the point where the model curve is closest to $d$, so a model error of the opposite sign cancels the estimator bias, and one of the same sign adds to it. At $\beta=8$ and light tails the model underestimates the trace in the same direction as the estimator, and this makes the right branch of $\beta=8$ steeper than that of $\beta=2$.

Two earlier hypotheses are discarded. "More training examples at a small effective scale" contradicts the comparison of the rows: at $\beta=8$, $\nu=5$ there are fewer such examples than for the Gaussian, yet the MAE is better. "The threshold of a finite fourth moment, $\nu=4$" contradicts the fact that $\nu=3$ is not worse than $\nu=5$.

## 6. What this experiment explains and what it does not

Explains. The decomposition of the error at $\lambda^*$ is measured, not assumed. Ratio to the Gaussian cell, geometric mean over 7 tasks:

| | | ν=2.5 | 3 | 5 | 10 | 30 | ∞ |
|---|---|---|---|---|---|---|---|
| β=2 | $\langle\lvert T^\star-d\rvert\rangle$ | 0.15 | 0.15 | 0.24 | 0.46 | 0.51 | 1 |
| β=2 | $\langle\lvert T_\theta-T^\star\rvert\rangle$ | 0.94 | 0.66 | 0.72 | 0.80 | 0.84 | 1 |
| β=8 | $\langle\lvert T^\star-d\rvert\rangle$ | 0.88 | 1.01 | 1.01 | 0.98 | 1.11 | 1.32 |
| β=8 | $\langle\lvert T_\theta-T^\star\rvert\rangle$ | 1.16 | 1.12 | 0.98 | 1.10 | 1.28 | 1.73 |

- At $\beta=2$ the estimator bias drops monotonically as the tail gets heavier. The model error is minimal at $\nu=3$ and grows at $\nu=2.5$. These are links 3 and 4.
- At $\beta=8$ the estimator bias is almost constant, the model error is U-shaped with its maximum at $\nu=\infty$, and $\lambda^*$ grows as the tail gets heavier. This is the second variant of link 3, plus the sign.

Does not explain.
- Link 2 is not tested. Why the model cannot use small $\lambda$ and what the threshold depends on, this experiment does not show. The relation "larger $\lambda^*$, smaller model error" holds on gaussian4 and sphere4 (Spearman over cells −0.52 and −0.60), but not on the other tasks (from −0.03 to +0.51).
- The cause of link 4: why the model is worse at $\nu=2.5$. The score loss at $t^*$ agrees with this (the unlearned fraction grows as the tail gets heavier), but there is no mechanism.
- Why the sign of the model error at $\beta=8$ depends on $\nu$.
- The decomposition is done only for Response: there is no exact Full for non-Gaussian noises.
- The model error is compared between cells at different $\lambda^*$.

Link 2 tested (`gent_grid_winner/model_error_beta2_by_nu.png`, $\beta=2$): the model error $\langle\lvert T_\theta-T^\star\rvert\rangle$ at a fixed small $\lambda$ (0.004–0.015) for $\nu=5$–30 is at the Gaussian level or below, and in the coordinate $\lambda s_d$ the error curves do not coincide: the model breaks down at one and the same $\lambda$, not at one $\lambda s_d$. The exact curves, on the contrary, coincide in the coordinate $\lambda s_d$ over almost the whole range (the Student slice is $t_{\nu+D-d}$, almost Gaussian). Hence at $\nu\ge5$ the shift of the exact curve by a factor $1/s_d$ comes for free. At $\nu\le3$ link 2 does not hold: $\nu=2.5$ at small $\lambda$ is worse than the Gaussian on 6 of 7 tasks (gaussian4 by a factor 1.7–3.5, sphere4 3.3–4.9, exp 1.8–3.8), and $\nu=3$ on sphere4 by a factor 1.7–2.3. This is the left branch.

Tables for all tasks: `gent_grid_winner/at_selected_table.json`, fields `trace_b_signed` ($a$), `trace_e_T_signed` ($\delta$), `trace_m256` ($m$).
