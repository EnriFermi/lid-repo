# Penalising a denoiser for a wrong Jacobian trace, from samples only (2026-11-21)

Status tags used below: **[D]** derived here, **[N]** verified numerically here (CPU scripts in this folder),
**[P]** taken from a paper (section 6), **[C]** conjecture / not tested.
No GPU was used. Nothing outside this folder was written.

Files: `toy.py` (exact-posterior toys), `check1_identities.py` (+`.log`, `.json`, `check1b_skew_big.*`),
`check2_train_toy.py` (+ `check2_*.log/json`, `check2_summary.py/.txt`, `check2_long_summary.txt`, `check2_eqwall_summary.txt`),
`check3_torchfunc_cost.py` (+`.log`, `.json`), `check3b_compile_workarounds.py` (+`.log`), `band_excess_vs_trace.py` (+`.txt`, `.json`).

## 0. Summary

1. The second-order Tweedie identity gives sample targets for the Jacobian with **no posterior needed**:
   with `zeta = (x - q(y))/lambda`, `E[zeta zeta^T | y] = dq/dy`. Regressing `J_theta v` on `zeta (zeta.v)` (vector form
   **V**) or `v^T J_theta v` on `(zeta.v)^2` (scalar form **S**), one random probe `v` per sample, with a stop-gradient
   on the `q_theta` inside `zeta`, has the true posterior mean as a fixed point together with the FM loss [D][N].
   These are exactly the "estimated" second-order DSM losses of Lu et al. 2022 [P]; nothing new has to be invented.
2. A Hutchinson estimate inside a square (`(v^T J v - ||zeta||^2)^2`) is **biased towards small Jacobians**: its
   minimiser along `J -> (1-a)J` sits at `a = 2||J||_F^2/(2||J||_F^2 + (tr J)^2)`, i.e. `a = 2/3` for `d = 1`
   [D]; measured 0.66 and 0.60 [N]. Removing the stop-gradient is also biased (measured shift 0.21 on a skewed toy) [N].
3. What the FM loss does and does not see [D][N]: for a perturbation of spatial frequency `k/lambda` the FM excess is
   `(rms trace error)^2/k^2`, while the per-probe losses see it with a `k`-independent weight. On the other hand a
   *coherent* leak of the normal noise (`eps` per normal direction: the model under-denoises) costs `(D-d) eps^2` in
   both FM and V and gives a trace error `(D-d) eps = sqrt((D-d) * excess)`. So **the right gauge of the FM loss is its
   excess over the Bayes floor, not the agreement between seeds**: `|mean on-shell trace error| <= sqrt(D * excess)`
   (Stein) [D].
4. Applying that gauge to the existing 5-seed measurements (`band_excess_vs_trace.txt`) [N, from stored numbers,
   floor approximated by the clean-point exact trace]: spaghetti, lambda 0.0039-0.01: normalised FM loss 7.09 vs floor
   1.00, excess 6.1, leak prediction 13.3, measured clean-point trace error +10.5..+12.6 in all five seeds. **That
   failure is plain under-fitting of the small-lambda band, equal in all seeds, fully visible in the FM loss** - the
   colleague's reparametrisation / log-uniform lambda is the right cure, a trace penalty is not needed for it.
   Elsewhere (spiral, exp, crescent, gaussian4) the trace errors are +-0.3..1.4 with seed-dependent sign while the
   excess is within the +-0.2 uncertainty of the floor: that is the regime a Jacobian loss is meant for.
5. Small CPU training comparison on a curve in R^12 (section 7.3) [N]. At an equal number of steps (10000, 2 seeds)
   the vector loss **V** lowered the clean-point trace MAE at every lambda but one (0.54 -> 0.49 at lambda = 0.02,
   0.18 -> 0.08 at 0.2, 0.12 -> 0.06 at 0.5) and improved the denoiser itself; **S** and the two-probe trace loss
   helped the trace similarly but S made the denoiser worse. **But an FM-only run given the same wall-clock (24000
   steps) was much better at lambda = 0.02 and 0.1 (0.13 and 0.045) and equal within the seed range elsewhere**: while the FM fit is still improving, more
   FM steps are the better use of compute. The uncentred loss U and inverse-variance weighting destroyed the fit.
   The **Response head** (plain regression on `||x - q_theta||^2/lambda^2`, no Jacobian, almost free) was far more
   accurate than the Jacobian trace wherever the posterior is unimodal: MAE 0.08 vs 0.54 (10000 steps) and 0.02 vs
   0.13 (24000 steps) at lambda = 0.02 - its error is second order in the denoiser error, the Jacobian's is first
   order (section 3.5). It lost only at the cross-over scale lambda = 0.2 (0.38 vs 0.18; 0.10 vs 0.07).
6. Every sample-based loss constrains the model at typical noisy points `y = x + lambda z`, which sit at distance
   `lambda sqrt(D-d)` from the manifold; the readout is taken at clean points (the centre of that shell), where
   `p_lambda` has essentially no mass. No unbiased sample target exists there (importance weights explode as
   `(s^4/(2s^2-1))^{D/2}`) [D]. Whether the model's trace error lives on the shell or only at its centre is the first
   thing to measure (experiment E0, no training).

Ranking (section 8): (1) Response head as an additional readout + the E0 diagnostic (free, do always);
(2) fit the small-lambda band properly first (the colleague's run) and judge it by excess over the floor;
(3) vector per-probe loss V by forward-mode JVP as the one Jacobian penalty worth a GPU test, only against an
equal-wall-clock FM baseline; (4) for image models (large d) trace-level losses (head + two-probe consistency)
instead of per-probe ones.

## 1. Setting and identities

`y = x + lambda z`, `z ~ N(0, I_D)`, `q(y) = E[x|y]`, `J(y) = dq/dy`, `C(y) = Cov[x|y]/lambda^2`.

- (T1) Tweedie: `q = y + lambda^2 grad log p_lambda(y)`, hence `E[z|y] = (y - q)/lambda`.
- (T2) second order: `J = C`, i.e. `E[zeta zeta^T | y] = J` with `zeta := (x - q(y))/lambda = -(z - E[z|y])`.
  Consequences for any fixed vector `v`:
  `E[(zeta.v)^2 | y] = v^T J v`,  `E[zeta (zeta.v) | y] = J v`,  `E[||zeta||^2 | y] = tr J = Response`.
- (T2') uncentred form: `E[(z.v)^2 | y] = v^T J v + (v.(y - q))^2/lambda^2`; summed over an orthonormal basis:
  `E[||z||^2 | y] = tr J + ||y - q||^2/lambda^2 = Full`.
- (S) Stein, conditional on `x`: for any smooth field `g`, `E_z[z . g(x + lambda z)] = lambda E_z[div g(x + lambda z)]`.

[N] `check1_identities.py` part (a): on three toys with a finite-atom prior (5 skewed atoms in R^2; circle in R^6;
a curve with curvature in 3 normal directions in R^8) the autograd Jacobian of the exact `q` and the posterior
moments agree to 2e-13 or better for T2 (matrix), both per-probe forms, the uncentred form and the trace.

Units: everything above is dimensionless (`J`, `zeta`), so the same formulas apply to the rectified-flow model
(`q = t y + (1-t) v_theta(t y, 999 t)`, `t = 1/(1+lambda)`) and to the reparametrised one (`q = y + F(y, ln lambda)`);
only the function that maps `y` to `q` changes. In the residual form `v^T J v = ||v||^2 + v.(dF/dy v)`.

## 2. What the FM loss sees of the trace

Normalised per-sample FM loss `l = ||q_theta(y) - x||^2/lambda^2`. Its population value is
`E tr C  +  E||q_theta - q||^2/lambda^2` = Bayes floor + excess.

(a) SURE form [D]. Using (S): `E l = E[ ||q_theta - y||^2/lambda^2 + 2 tr J_theta(y) - D ]`. So the FM loss does
contain the trace, but only its average over the noisy points, traded against `||q_theta - y||^2`.

(b) Stein bound [D]. `E_y tr(J_theta - J) = E[z.(q_theta - q)]/lambda`, hence by Cauchy-Schwarz
`|E_shell tr(J_theta - J)| <= sqrt(D * excess)`. To guarantee a trace error below 0.1 from the FM loss alone in
D = 30 one needs excess <= 3.3e-4 in normalised units, i.e. 1e-5 in the coordinate-mean loss units of
`loss_by_band.json`. The bound is attained by a uniform leak of the normal noise: `q_theta = q + eps * (normal part
of y - q)` gives excess `(D-d) eps^2` and trace error `(D-d) eps`.

(c) Frequency weighting [D][N]. A ripple `g(y) = a (lambda/k) sin(k u.y/lambda) u` has Jacobian `a cos(.) u u^T`
(rms trace error `a/sqrt 2`) and FM excess `a^2/(2k^2)`: measured 0.00125 for a = 0.3, k = 6 (floor 1.007), against
0.138 for S and 0.045 for V (`check1_identities.log`, family `ripple`). The FM loss is not statistically blind to it
(for a normal-direction ripple its per-sample gradient noise vanishes, because `x - q` has no normal component); it is
ill-conditioned: the curvature of the loss in that direction is `1/k^2` of the curvature for a smooth error.

(d) Existing runs [N on stored numbers] - `band_excess_vs_trace.py`. Normalised loss = `D * loss/(1+lambda)^2`;
floor approximated by the exact trace at the clean test points (the on-shell floor is not stored; the approximation is
off by up to +-0.2, visible as negative "excess" in some bands).

| task, lambda band | normalised FM loss (seed sd) | floor | excess | sqrt((D-d) excess) | clean trace error, 5 seeds |
|---|---|---|---|---|---|
| spaghetti 0.0039-0.01 | 7.09 (0.15) | 1.00 | +6.09 | 13.3 | +11.3 +10.5 +12.6 +10.9 +10.5 |
| spaghetti 0.01-0.03 | 1.95 (0.03) | 1.00 | +0.95 | 5.3 | +0.8 +0.9 +2.4 +0.8 +0.8 |
| spiral 0.0039-0.01 | 2.09 (0.01) | 1.79 | +0.30 | 3.0 | -0.5 +0.3 +0.8 +1.5 +0.1 |
| gaussian4 0.0039-0.01 | 5.01 (0.004) | 4.97 | +0.04 | 1.1 | -0.9 -0.5 -1.3 -1.4 -0.6 |
| crescent 0.0039-0.01 | 3.02 (0.001) | 2.97 | +0.05 | 1.2 | +0.4 -0.5 -0.5 -0.0 -0.7 |
| exp 0.01-0.03 | 1.82 (0.005) | 1.82 | +0.00 | 0.3 | -0.0 -0.1 -0.4 -0.4 +0.6 |

Reading: the large spaghetti error is a coherent under-fit, the same in every seed (which is why the seeds agree in
loss), and it is of the size the leak formula predicts from the FM excess. The remaining errors are smaller, change
sign between seeds, and are not resolved by the FM loss at the accuracy of this floor estimate. (The gaussian4 and
exp rows have errors at or above the leak formula with the measured excess; with a +-0.2 floor uncertainty this
neither proves nor excludes an error that lives only at the clean points - see (e).)

(e) Clean points are off the training distribution [D]. Typical `y` is at normal distance `lambda * chi_{D-d}`
from the manifold; for `D - d = 29`, `P(dist < 0.5 lambda sqrt(29)) = 1.3e-5`. The clean point is the centre of this
shell. All population losses of sections 3-4 weight the function by `p_lambda(y)`, so the value of `J_theta` at the
centre is fixed only by the smoothness of the network (the centre is inside the convex hull of the shell; the true
`q` is smooth across it on the scale `lambda`). An importance-weighted loss that samples `y = x + s lambda z`, `s < 1`,
and reweights to the `lambda`-posterior is the same population loss and has weight second moment
`(s^4/(2 s^2 - 1))^{D/2}` (infinite for `s^2 <= 1/2`; 21 for `s^2 = 0.7`, D = 30), so it cannot move mass to the centre.
[N] family `centre` in check 1: a perturbation with trace error +5.0 a at clean points (circle, D = 6) costs only
6.4e-4 in FM and 0.018 (S) / 0.006 (V) at a = 0.3, with on-shell rms trace error 0.24 a: all on-shell losses are
nearly blind to an error concentrated at the shell centre, and this gets exponentially worse with D - d.

## 3. Jacobian losses built from samples

Notation: `zeta_hat = (x - sg[q_theta(y)])/lambda` (sg = stop-gradient), `v` a probe independent of `(x, z)`,
`m_theta = v^T J_theta v` and `J_theta v` from one forward-mode JVP (or a finite difference, section 5).

### 3.1 V - vector per-probe (Frobenius) loss
`L_V = E || J_theta v - zeta_hat (zeta_hat . v) ||^2`,  `v ~ N(0, I_D)`.

- Target/minimiser [D]: `E_v ||A v||^2 = ||A||_F^2`, so `L_V = E ||J_theta - zeta_hat zeta_hat^T||_F^2`, a regression of
  the whole matrix on `zeta_hat zeta_hat^T`; pointwise minimiser `J_theta = E[zeta_hat zeta_hat^T | y]
  = C + delta delta^T/lambda^2`, `delta = q - q_theta`. At `q_theta = q` it is `C = J`. It constrains the **whole
  Jacobian** (symmetric part to `C`, antisymmetric part to 0).
- Consistency with FM [D]: with the stop-gradient, the update direction of `FM + mu L_V` vanishes at `q_theta = q`
  (the FM gradient vanishes, and `d/dtheta L_V = 2E[(J_theta v - E[target|y,v]) . d(J_theta v)] = 0`). It is a fixed
  point of the stop-gradient dynamics, not the minimiser of one scalar function. With an imperfect mean the target is
  inflated by `delta delta^T/lambda^2` - second order in the denoiser error, always positive (trace inflated by the
  local normalised FM excess).
- Without the stop-gradient it is biased [N]: along the family `q_a = q - a (q - mean)` the loss with self-consistent
  targets has its minimum at a = +0.21 (5 skewed atoms in R^4, 2e6 samples) and +0.014 (circle); the bias is a third
  posterior moment [D]. With frozen targets the minimum is at 0 within +-0.005 for all four families on the skewed toy (2e6 samples) and
  within noise (<= 2.5 standard errors, |a| <= 0.02) on the circle (1e5 samples).
- Variance [D][N]. Per-sample loss at the truth: mean ~ `d^2 + d`, i.e. O(d^2) noise for a signal `||J v||^2 ~ d`.
  For an error in a normal direction the gradient noise vanishes (the residual vector is tangential, the perturbation
  normal): samples needed to locate the minimiser within +-0.1 along the normal ripple: V 0.04, FM 0.006, S 175
  (circle); V 16, FM 345, S 267 (skewed atoms, 2e6 samples) (`check1*.log`, line "samples needed").
- Failure modes: for large `d` (images) the O(d^2) target noise dominates; needs the detached `q_theta`, so early in
  training the target is inflated (use a warm-up or the learned uncertainty weight of section 3.6).

### 3.2 S - scalar per-probe loss
`L_S = E ( v^T J_theta v - (zeta_hat . v)^2 )^2`.

- Minimiser [D]: for each `(y, v)` the conditional mean of the target is `v^T (C + delta delta^T/lambda^2) v`; with
  Gaussian (or uniform-on-sphere) probes equality of the quadratic forms for all `v` fixes the **symmetric part** of
  `J_theta`. With Rademacher probes only the off-diagonal entries and the trace are fixed (`v_i^2 = 1`); the trace is
  still right. Same stop-gradient/fixed-point statement as V. Lu et al. note that this loss upper-bounds the pure
  trace loss [P]: `E_v (v^T A v)^2 = (tr A)^2 + 2||A_sym||_F^2`.
- Sensitivity [D]: it contains `(tr(J_theta - C))^2` directly, so a coherent trace error (leak) is weighted `(D-d)`
  times more than in FM or V.
- Variance [N]: heavy tails (fourth power of Gaussians). Per-sample std at the truth 66 on the circle (mean 5.8)
  against 13.6 for V and 1.4 for FM. In training this noise damaged the denoiser at the smallest lambda (section 7.3).
- Inverse-variance weighting `1/(2 sg[m_theta]^2 + c)` is legitimate in principle (any weight that depends on
  `(y, v, lambda)` and detached model outputs but not on `x` keeps the fixed point [D]); in the toy training it was
  harmful (section 7.3) - with a wrong model the weights are wrong and reinforce the error. Not recommended.

### 3.3 U - uncentred proper loss (no stop-gradient)
`L_U = E ( v^T J_theta v + (v.(y - q_theta))^2/lambda^2 - (z.v)^2 )^2`.

- A genuine regression loss with a parameter-free target `(z.v)^2`; by (T2') its global minimiser over functions of
  `(y, v)` is attained by the true `q`, so `FM + mu L_U` is minimised by the true `q` [D]; [N] minimum at 0 +- 0.003
  along all families with 2e6 samples. This is the per-probe form of "regress Full on `||z||^2`".
- Problem [N]: the model term `(v.(y - q_theta))^2/lambda^2` is of order `D - d` per probe and must cancel against
  `(z.v)^2`; per-sample noise is the largest of all variants and the gradient pushes `q_theta` itself. In the toy
  training it wrecked the fit (trace 4.9 instead of 1 at lambda = 0.02, weight 0.1). Rejected unless used with a
  tiny weight; kept as the theoretical reference of a consistent penalty without stop-gradient.

### 3.4 Trace-only losses
- Naive `E ( v^T J_theta v - ||zeta_hat||^2 )^2` = `E (tr J_theta - ||zeta_hat||^2)^2 + 2 E||J_theta,sym||_F^2`
  (Gaussian probes): an accidental Frobenius penalty [D]. Minimiser along `(1-a) J`: `a = 2F/(2F + T^2)`,
  `F = ||J||_F^2`, `T = tr J` -> 2/3 at d = 1, `2/(d+2)` for a flat d-manifold. Measured 0.66 (circle), 0.60 (skewed
  atoms) [N]. Biased; for large d the bias `2/(d+2)` becomes small [D], for our d = 1..5 tasks it is not acceptable.
- Two probes: `L_T2 = E (v1^T J_theta v1 - ||zeta_hat||^2)(v2^T J_theta v2 - ||zeta_hat||^2)`, `v1, v2` independent.
  Unbiased estimate of `E(tr J_theta - ||zeta_hat||^2)^2`, minimiser `tr J_theta = tr C + ||delta||^2/lambda^2` [D];
  [N] minimum at 0 +- 0.01 along the shrink family, blind to the trace-free family as it should be. Constrains only
  the trace. Not positive, two JVPs. Relative noise of both factors is `sqrt(2/d)` (it concentrates for large d),
  whereas the per-probe target `(zeta.v)^2` has relative noise `sqrt 2` for every d [D]. So for image models
  (d in the hundreds) trace-level losses are the statistically efficient ones; for d = 1 there is no advantage.

### 3.5 Scalar heads (no Jacobian)
- Response head `r_phi(y, ln lambda)`, loss `(r_phi - ||zeta_hat||^2)^2`. Minimiser `tr C + ||delta||^2/lambda^2`
  [D]: unbiased for the true Response when the mean is right, inflated by the local FM excess otherwise - [N] in the
  toy the head's MAE at lambda = 0.02 is 0.59 and the on-shell normalised error of `q_theta` is 0.54.
  Target noise: variance ~`2d`, relative `sqrt(2/d)`. Cost: one extra output or a small extra MLP.
  **The head's error is second order in the denoiser error, the Jacobian trace's error is first order** [D]:
  under a leak `eps` per normal direction the Jacobian trace is off by `(D-d) eps`, the head by `(D-d) eps^2`
  (= the FM excess). [N] 10000-step toy runs, lambda = 0.02: on-shell excess 0.074, Jacobian trace MAE 0.54, head MAE
  0.08 (clean points); at 4000 steps: excess 0.54, Jacobian 1.68, head 0.59.
  This is the "noise-prediction-residual" regression of Bao et al. 2022 (NPR-DPM) summed over coordinates [P].
- Full head regressing `||z||^2`: minimiser `E[||z||^2|y] = Full(y)`. On the shell `Full ~ dist(y, M)^2/lambda^2 + d`
  is a steep bowl of height ~`D - d` whose bottom (the clean point, value d) is never sampled; reading it at clean
  points is an extrapolation of a function 30 times larger than the answer. Use the Response head plus the usual
  `||q - y||^2/lambda^2` term instead [D/C].
- Readout at clean points: the true Response is nearly constant across the shell for a nearly flat manifold (`C = P`
  independently of the normal offset), so the head has an easy extrapolation target, but it is still an extrapolation
  (section 2e). [N] in the toy the head's clean-point and on-shell errors were equal within 10% at lambda <= 0.05
  (0.59/0.58, 0.16/0.18) and 0.17 vs 0.25 at lambda = 0.1.
- Head/Jacobian consistency penalty: `(v1^T J v1 - sg r)(v2^T J v2 - sg r)` (two probes; one probe squared is the
  naive loss again). Value: the head averages the target noise over the dataset first, so the Jacobian is pulled
  towards a low-noise trace target. Risk: transfers the head's errors (cross-over scale) into the denoiser. [C],
  not tested. Even without the penalty the disagreement |head - trace| is a free per-point reliability flag.

### 3.6 Which lambdas, which weight
All losses are dimensionless and are O(d^2) or smaller at every lambda; at lambda above the data scale `J -> 0` and
they vanish by themselves. Apply at all lambdas of the readout grid, with a per-lambda learned log-variance
(`L/exp(u(ln lambda)) + u`, as in EDM2 and in `train_slfm.py`) on the penalty so that no weight has to be tuned and
noisy bands are down-weighted automatically [C]. A fixed weight needs care: in the toy `mu = 0.1` for S was already
enough to hurt the smallest lambda, `mu = 0.2` for V was harmless.

### 3.7 Things considered and not recommended
- Kernel pair loss [D]: for clean pairs `(x_i, x_j)` the weighted regression `sum_ij K_lambda(x_i - x_j) (f(x_j) -
  T(x_i, x_j))^2` has minimiser `E[T | y = x_j; lambda]` exactly, i.e. unbiased supervision **at clean points**. The
  number of useful pairs scales as `(lambda/L)^d`; it is a kNN-type estimator in disguise, dead at the small lambdas
  where the problem is, and for d > 3.
- Score Fokker-Planck regularisation (Lai et al. 2023 [P]) ties d/d lambda of the score to the gradient of its
  divergence: third-order derivatives, far more expensive than a JVP, and no sample target; not pursued.
- Jacobian-free Stein readout [D][N]: `mean_k z_k.(q_theta(x0 + lambda z_k) - x0)/lambda` equals the shell average of
  `tr J_theta` exactly for any smooth model (identity S), with variance ~`2d/K` when the model is good. It is a
  readout, not a loss: [N] in the toy it reproduces the model's own on-shell trace error (1.69 vs 1.71 at lambda =
  0.02) - it removes autograd/precision issues of the Jacobian but not model error. The exact shell-average
  Response is itself a legitimate LID readout but with a larger curvature bias than the clean one: on the toy curve
  exact clean / shell-average trace = 1.001/1.044 at lambda = 0.1 and 1.02/1.41 at 0.2 [N].

## 4. Trace estimators for the penalty

| estimator | passes | notes |
|---|---|---|
| forward-mode JVP, `torch.func.jvp` | primal + tangent in one pass; backward through both | exact; shares the primal with the FM loss |
| hand-written tangent propagation | same | plain tensor ops; for the D = 30 MLP 30 lines (Linear, SiLU, LayerNorm) |
| finite difference, one-sided `v.(q(y + h v) - q(y))/h`, `h = 0.1 lambda` | 1 extra forward + backward | O(h) error is odd in `v` |
| finite difference, central | 2 extra forward + backward | O(h^2) |
| double backward (`autograd.grad(create_graph=True)`) | forward, backward, backward-of-backward | exact |

[N] (`check3_torchfunc_cost.log`, torch 2.7.1, CPU):
- eager `torch.func.jvp` + backward works for the D = 30 MLP and for a small U-Net with Conv2d, GroupNorm, SiLU,
  nearest up-sampling, LayerNorm and `scaled_dot_product_attention`; JVP and double-backward penalties give the same
  parameter gradient (relative difference 7e-5, float32).
- `torch.compile` of a function containing `torch.func.jvp` (or `torch.autograd.forward_ad`) **fails** on
  `layer_norm` / `group_norm` in this install (Dynamo cannot run the node on functorch-wrapped fake tensors).
  Double backward cannot be compiled at all ("aot_autograd does not currently support double backward").
  What works: finite differences inside the compiled step; a hand-written tangent pass inside the compiled step
  (same value as `jvp` to 1e-7); `jvp` called around an already compiled network (runs, no speed gain).
- central finite differences (one-sided: 2-20 times larger error) in float32 with `h = 0.1 lambda` on the randomly initialised repo MLP in residual form: rms
  error of `v.(dF/dy v)` relative to JVP 6e-4 (lambda > 1e-2), 8e-4 (1e-3..1e-2), 8e-3 (1e-4..1e-3), 8e-2
  (1e-5..1e-4), value ~1.2. Below lambda = 1e-4 the perturbation `0.1 lambda v` is close to the float32 spacing of
  `y`; use JVP there or build `y` and `y + h v` in float64 as `train_slfm.py` already does for `y`.
- In the toy training, the one-sided FD penalty reproduced the JVP penalty within 2% in every metric.

## 5. Cost, in units of one FM training step (forward + backward)

Pass-count estimate: backward ~ 2 forwards, tangent pass ~ 1 forward, backward through primal + tangent ~ 2x backward.
Measured: CPU, 8 threads (GPUs busy) - ratios are indicative only. On the GPU the D = 30 MLP is kernel-launch bound
(seed_pilot/README: 351 tiny kernels per step), so there the cost follows the number of kernels, not the batch size.

| method | pass-count estimate | D = 30 MLP, 2.7M params, batch 4096 (measured, CPU) | U-Net 3x64x64 / 3x256x256 (estimate; small U-Net measured on CPU) | memory |
|---|---|---|---|---|
| FM only | 1.0 | 1.00 (188 ms) | 1.0 | 1x |
| Response head (free-standing 3x256 MLP; as an extra output: ~1.0) | 1.0-1.1 | 1.34 | 1.00-1.02 (a pooled feature + linear) | ~1x |
| V or S, forward-mode JVP, full batch | 2.0 | 2.9 (V) / 3.5 (S) eager `torch.func`; hand-written tangent, compiled: 2.5 and 1.3 in two runs (`check3b`; the CPU was shared, timings are noisy) | 2.0 (measured 3.95 eager) | 2x activations |
| S, one-sided finite difference | 2.0 | 2.2 eager | 2.0 (measured 2.15) | 2x |
| S, central finite difference | 3.0 | 3.8 eager, 3.1 compiled | 3.0 | 3x |
| V or S, double backward | 3-4 | 2.9 eager; not compilable | 3-4 (measured 2.8) | ~3x |
| T2 / head-consistency, two probes | 3.0 | not timed on this MLP (toy MLP: 4.3x, V: 2.4x, one-sided FD: 1.5x) | 3.0 | 3x |
| any of the above on a fraction f of the batch, every k-th step | 1 + (c-1) f/k | f = 0.25, JVP: 2.1 on CPU (two separate calls; CPU time is not proportional to batch) | 1.12-1.25 for f = 1/8-1/4 (compute-bound: scales with batch) | 1 + f |

For the image models: per-probe penalties need only one extra tangent (or one perturbed) pass whatever D is, so the
cost ratio does not grow with D; memory is the binding constraint, hence the sub-batch. Mixed precision: the tangent
at small lambda should be computed in fp32 (the `1/lambda` gain of the residual is exactly what bf16/TF32 loses) [C].
Forward-mode through CUDA flash-attention kernels and channels-last cuDNN was not tested here (CPU only).

## 6. Literature (only papers actually opened; what each proposes)

- Meng, Song, Li, Ermon 2021, "Estimating High Order Gradients of the Data Distribution by Denoising", NeurIPS 2021,
  https://arxiv.org/abs/2111.04726 . Second-order DSM ("D2SM"): a **separate output** `s2(x~; theta)` (low rank +
  diagonal) regressed so that `s2 + s1 s1^T + (I - z z^T)/sigma^2 -> 0`, trained jointly with DSM on a shared
  network; antithetic variance reduction at small sigma; they report the learned `s2` to be more accurate than
  autodiff of the first-order model (their Table 1). Relevance: T2 as a regression target; their model is a head for
  the matrix, not a penalty on the Jacobian of the denoiser.
- Lu et al. 2022, "Maximum Likelihood Training for Score-Based Diffusion ODEs by High-Order
  Denoising Score Matching", ICML 2022, https://arxiv.org/abs/2206.08265 . Second-order losses on the Jacobian of the
  **same** score network: `|| sigma^2 grad s_theta + I - l1 l1^T ||_F^2` and `| sigma^2 tr(grad s_theta) + d -
  ||l1||^2 |^2`, `l1 = sigma s_hat + eps` with `s_hat` the same network under stop-gradient; scalable versions with a
  random `v` and one forward-mode JVP: `|| sigma^2 (grad s_theta) v + v - (l1.v) l1 ||^2` and
  `| sigma^2 v^T (grad s_theta) v + ||v||^2 - (l1.v)^2 |^2` (their Appendix G); the latter is stated to upper-bound
  the trace loss. Since `J = I + sigma^2 grad s` and `l1 = -zeta_hat`, **these are exactly V and S above**. They add
  a third-order term and weight orders by powers of sigma. I could not read their Appendix I.4 (training cost).
- Bao, Li, Sun, Zhu, Zhang 2022, "Estimating the Optimal Covariance with Imperfect Mean in Diffusion Probabilistic
  Models", ICML 2022, https://arxiv.org/abs/2206.07309 . Two-stage: freeze the noise-prediction network and train a
  small head by plain regression on the squared noise (SN-DPM) or on the squared noise-prediction residual
  `(eps - eps_hat)^2` (NPR-DPM), per coordinate. The Response head of 3.5 is the coordinate sum of NPR.
- Peng et al. 2024, "Improving Diffusion Models for Inverse Problems Using Optimal Posterior Covariance",
  https://arxiv.org/abs/2402.02149 . Posterior covariance of `x0 | xt` for guidance: converted from learned reverse
  variances, or an isotropic Monte-Carlo estimate `E||x0 - D(xt)||^2/d` per noise level, or a learned diagonal
  covariance in a fixed orthonormal (DWT) basis by maximum likelihood. No denoiser Jacobian, no Jacobian loss.
  (Full author list not checked; I only read the HTML body.)
- Boys et al. 2023, "Tweedie Moment Projected Diffusions for Inverse
  Problems", https://arxiv.org/abs/2310.06721 . Uses `Cov[x0|xt] propto` Jacobian of the denoiser of a **pretrained**
  model at sampling time (diagonal / row-sum approximations by one VJP). No training loss. (Full author list not checked.)
- Pang, Xu, Li, Song, Ermon, Zhu 2020, "Efficient Learning of Generative Models via Finite-Difference Score Matching",
  NeurIPS 2020, https://arxiv.org/abs/2007.03317 . Directional derivatives in score-matching objectives replaced by
  finite differences of function evaluations; the basis for the FD variants of section 4.
- Soltanayev, Chun 2018, "Training deep learning based denoisers without ground truth data", NeurIPS 2018,
  https://arxiv.org/abs/1803.01314 . Trains denoisers with Monte-Carlo SURE (finite-difference divergence with one
  random probe); the SURE form of section 2a.
- Lai et al. 2023, "FP-Diffusion: Improving Score-based Diffusion Models by
  Enforcing the Underlying Score Fokker-Planck Equation", ICML 2023, https://proceedings.mlr.press/v202/lai23d.html .
  Regulariser from the score FPE residual. (Abstract only; full author list not checked.)
- Chao, Sun, Cheng, Lee 2023, "On Investigating the Conservative Property of Score-Based Generative Models", ICML
  2023, https://arxiv.org/abs/2209.12753 . Regularises the asymmetry of the score Jacobian (only the abstract was read).
- Kamkari, Ross, Hosseinzadeh, Cresswell, Loaiza-Ganem 2024, "A Geometric View of Data Complexity: Efficient Local
  Intrinsic Dimension Estimation with Diffusion Models" (FLIPD), NeurIPS 2024, https://arxiv.org/abs/2406.03537 ;
  Stanczuk et al. 2022/2024, "Diffusion Models Encode the Intrinsic Dimension of Data
  Manifolds", ICML 2024, https://arxiv.org/abs/2212.12611 (uses scores at noisy points near the manifold). Context
  only (abstracts read).
- Found by search, abstracts only: Manor, Michaeli 2024, "On the Posterior Distribution in Denoising: Application to
  Uncertainty Quantification", ICLR 2024, https://arxiv.org/abs/2309.13598 (higher posterior moments from derivatives
  of the denoiser, forward passes only); Rissanen, Heinonen, Solin 2024, "Free Hunch: Denoiser Covariance Estimation
  for Diffusion Models Without Extra Costs", ICLR 2025, https://arxiv.org/abs/2410.11149 (covariance without training
  or Jacobians).

None of these papers evaluates the Jacobian trace at clean points or reports the trace accuracy of the penalised
model against an exact posterior; that the penalty improves our readout is not established by the literature.

## 7. CPU sanity checks

### 7.1 Targets are conditionally unbiased - `check1_identities.py` (a)
See section 1: all identities hold to <= 2e-13 at fixed `y` (exact sums over atoms; autograd Jacobian).

### 7.2 Which combined loss the true q minimises - `check1_identities.py` (b), `check1b_skew_big.log`
Population losses by Monte Carlo with common random numbers along `q_a = q + a g` for four `g`:
`ripple` (normal high-frequency), `shrink` (`J -> (1-a) J`), `rotate` (trace-free off-diagonal ripple),
`centre` (error concentrated at the shell centre). Minimiser of the quadratic fit through a = +-0.03:

| loss | circle D=6, lambda 0.1, N = 1e5 (4 families) | skewed atoms D=4, lambda 0.7, N = 2e6 (4 families) |
|---|---|---|
| FM | 0.000, 0.000, 0.000, +0.001 | +0.002, 0.000, -0.001, +0.001 |
| S, frozen target (= stop-gradient) | -0.002, +0.002, +0.013, +0.018 | -0.002, -0.001, +0.001, +0.002 |
| V, frozen target | 0.000, -0.002, 0.000, +0.002 | -0.001, +0.004, 0.000, +0.001 |
| U (no stop-gradient) | 0.000, 0.000, +0.018, +0.017 | -0.001, 0.000, -0.003, 0.000 |
| two-probe trace, frozen | -0.004, +0.010, n/a, +0.008 | -0.004, +0.005, n/a, +0.001 |
| naive Hutchinson square, frozen | +0.002, **+0.665**, +0.006, -0.008 | -0.001, **+0.603**, +0.001, **-0.043** |
| S, self-consistent target (no stop-gradient) | -0.002, +0.014, -0.003, +0.047 | +0.001, **+0.211**, -0.002, +0.024 |
| V, self-consistent target | +0.002, +0.009, -0.001, +0.013 | +0.001, **+0.206**, 0.000, +0.027 |

(order: ripple, shrink, rotate, centre; all slopes of the first five rows are within 2.5 standard errors of zero;
bold entries are 20-140 standard errors away; n/a = the loss is flat along a trace-free family.)
Loss of the true q against a perturbed q with a wrong Jacobian and similar MSE (ripple, a = 0.3, trace rms error
0.21): FM 1.0068 -> 1.0081; S 5.84 -> 5.98; V 2.014 -> 2.059.

### 7.3 Small training comparison - `check2_train_toy.py`, `check2_summary.txt`
Closed curve with d = 1 and curvature in three normal directions, embedded in R^12; exact posterior from 16384
atoms; `q = y + lambda N(y, ln lambda)`, 3x256 SiLU MLP, lambda log-uniform on [0.02, 1], fresh data, batch 1024,
4000 Adam steps, 3 seeds, 512 clean test points. Mean over seeds (min-max).

Clean-point trace MAE against the exact posterior (exact trace 1.000, 1.000, 1.001, 1.020, 1.168):

| variant (weight) | lambda 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | ms/step |
|---|---|---|---|---|---|---|
| FM only | 1.68 (1.62-1.71) | 0.094 | 0.124 | 0.256 (0.24-0.28) | 0.177 (0.15-0.20) | 20 |
| + V (0.2) | 1.69 (1.66-1.74) | 0.096 | 0.111 | 0.185 (0.15-0.22) | 0.131 (0.09-0.19) | 42 |
| + S (0.1), JVP | 2.00 (1.84-2.07) | 0.281 | 0.124 | 0.156 (0.12-0.18) | 0.145 (0.10-0.18) | 42 |
| + S (0.1), one-sided FD | 2.00 (1.85-2.08) | 0.285 | 0.124 | 0.155 (0.11-0.19) | 0.143 (0.10-0.19) | 30 |
| + S inverse-variance weighted (1.0) | 3.40 | 2.28 | 1.57 | 1.08 | 0.082 | 44 |
| + U (0.1) | 3.91 | 2.75 | 2.64 | 1.70 | 0.625 | 42 |
| + naive Hutchinson square (0.1) | 1.55 (1.49-1.64) | 0.158 | 0.098 | 0.132 (0.11-0.15) | 0.126 (0.12-0.13) | 44 |

On-shell normalised error of the denoiser `E||q_theta - q||^2/lambda^2`:

| variant | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 |
|---|---|---|---|---|---|
| FM only | 0.54 | 0.143 | 0.146 | 0.133 | 0.042 |
| + V | 0.56 | 0.137 | 0.129 | 0.108 | 0.027 |
| + S | 1.02 | 0.340 | 0.295 | 0.171 | 0.040 |
| + naive | 0.67 | 0.228 | 0.212 | 0.160 | 0.035 |

Response head (trained on the FM-only model's residuals; MAE against the exact trace, clean points):
0.59, 0.16, 0.17, 0.70, 0.14 - against the Jacobian trace's 1.68, 0.094, 0.124, 0.256, 0.177.

Reading, with the limits of a 3-seed toy:
- At lambda = 0.02 the toy model is under-fitted (on-shell excess 0.54; leak formula sqrt(11 x 0.54) = 2.4, measured
  trace error 1.7), the same regime as spaghetti in section 2d. No penalty fixed it at equal steps; the model's
  on-shell and clean-point trace errors are equal (1.71 vs 1.68), so here the error is not a shell-centre artefact.
- V is the only penalty that never hurt and it improved both the trace (lambda >= 0.2) and `q` itself (lambda >= 0.1).
- S improves lambda >= 0.2 and hurts lambda <= 0.05. The naive loss looks good in this toy only because the model's
  trace is too large everywhere and the naive loss shrinks Jacobians; its bias is established in 7.2.
- The head beats the Jacobian where the posterior is unimodal and the model is under-fitted, and loses at the
  cross-over scale where the target is heavy-tailed (lambda = 0.2: the strands of the curve are a few lambda apart).

Longer runs (`check2_long_summary.txt`, `check2_eqwall_summary.txt`): 10000 steps, 2 seeds, and an FM-only run with
24000 steps (the wall-clock of the V run). Clean-point trace MAE, mean (min-max):

| variant | lambda 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | ms/step |
|---|---|---|---|---|---|---|
| FM only, 10000 steps | 0.535 (0.51-0.56) | 0.051 | 0.120 (0.09-0.15) | 0.176 (0.08-0.28) | 0.116 (0.10-0.13) | 15 |
| + V (0.2), 10000 | 0.485 (0.47-0.50) | 0.053 | 0.083 (0.08-0.09) | 0.076 (0.07-0.08) | 0.063 (0.04-0.08) | 36 |
| + S (0.1), 10000 | 0.431 (0.42-0.44) | 0.064 | 0.081 | 0.122 (0.11-0.13) | 0.083 | 36 |
| + two-probe trace T2 (0.1), 10000 | 0.378 (0.35-0.41) | 0.062 | 0.095 | 0.132 (0.12-0.14) | 0.078 | 66 |
| FM only, 24000 steps | 0.128 (0.12-0.14) | 0.057 | 0.045 (0.03-0.06) | 0.068 | 0.067 | 18 |

On-shell normalised denoiser error: FM 0.074, 0.021, 0.045, 0.044, 0.011; V 0.065, 0.017, 0.033, 0.030, 0.007;
S 0.109, 0.028, 0.051, 0.048, 0.010; T2 0.076, 0.024, 0.049, 0.045, 0.012; FM 24000 steps 0.013, 0.005, 0.016, 0.015,
0.004.
Response head MAE at clean points: FM-10000 model 0.078, 0.045, 0.071, 0.383, 0.048; FM-24000 model 0.019, 0.014,
0.030, 0.098, 0.025 (Jacobian trace of the same models: first and last rows of the table).

Reading of the longer runs:
- Once the fit is better the penalties do what they should at equal steps: V lowers the trace error at four of the
  five lambdas (and narrows the two-seed range at lambda = 0.2 from 0.08-0.28 to 0.07-0.08) and lowers the denoiser
  error everywhere; the trace-direct losses (S, T2) move the smallest lambda most (they contain `(tr error)^2`), S
  at the price of a worse denoiser.
- At equal wall-clock the FM-only run is clearly better at lambda = 0.02 and 0.1 and about equal to V elsewhere. The toy never reached an FM plateau, so it cannot
  say what a penalty adds when more FM steps no longer help - that is the question for the GPU experiment E1.
- The leak formula holds again: FM-10000 at lambda = 0.02 has excess 0.074, sqrt(11 x 0.074) = 0.90, trace error 0.54.
- The head tracks the excess (0.078 vs 0.074; 0.019 vs 0.013), i.e. it is second-order accurate; the Jacobian trace
  is first-order (0.54; 0.13).


## 8. Recommendation and experiment plan (spiral, exact trace on the grid 7.7e-6..0.81)

Ranked:
1. **Response head as a second readout, and the E0 diagnostic.** Free. Under an under-fit the head is off by the FM
   excess, the Jacobian trace by `sqrt((D-d) excess)`; in the toy it was 3-7 times more accurate at lambda = 0.02.
   Read LID as `head + ||q - y||^2/lambda^2`; keep the Jacobian readout next to it and treat their disagreement as
   an error flag. Known weakness: the cross-over scale (multi-modal posterior), where the Jacobian was better.
2. **Get the fit in the small-lambda band down to the floor first** (colleague's reparametrised run), and judge runs
   by the excess over the exact floor per lambda band, not by agreement between seeds.
3. **V (vector per-probe, stop-gradient, forward-mode JVP; = Lu et al. second-order DSM, Frobenius form)**, weight by
   a learned per-lambda log-variance, only if E0 shows trace errors that the excess does not explain, and only
   against an equal-wall-clock FM baseline. It is the one Jacobian penalty that never hurt the denoiser in the toy.
4. **Trace-level consistency (two-probe trace vs detached head, or T2)** - for image models (large d); in the d = 1
   toy T2 gave the largest trace gain at the smallest lambda but at 4.3x the step cost.
Not recommended: S with a fixed weight (hurts the denoiser), U, inverse-variance weights, the naive Hutchinson
square, removing the stop-gradient.

Plan (each step is small; none needs hyper-parameter grids):
- **E0 - diagnostic, no training.** For the 5 existing RF seeds and the colleague's reparametrised model on spiral:
  (i) exact reference at noisy points `y = x_test + lambda z` (same `quad_curve`, 2-4 draws of z per point and
  lambda); (ii) model trace error on the shell vs at clean points; (iii) on-shell excess `E||q_theta - q||^2/lambda^2`
  per lambda (exact `q` from the same quadrature) and the leak prediction `sqrt((D-d) excess)`; (iv) Stein readout.
  Outcomes: (a) excess large where the trace is wrong (as for spaghetti) -> under-fit, improve the fit, a penalty is
  not the tool; (b) excess small, trace wrong on the shell too -> the regime for V (go to E1); (c) trace right on
  the shell, wrong at clean points -> shell-centre extrapolation: no on-shell loss can fix it; test the shell-average
  Response readout (its exact bias is computable from the same reference) instead of a penalty.
- **E1 - V penalty (only in outcome (b)).** Reparametrised recipe, 5 seeds with V vs 5 baseline seeds at equal
  steps **and** 5 baseline seeds at equal wall-clock (in the toy the equal-wall-clock baseline won). Confirms: median trace MSE vs exact over lambda <= 1e-2 falls by >= 2x **and** the
  seed-to-seed ratio (2-5x now) shrinks, with the on-shell excess not worse. Refutes: the V validation loss falls
  (the Jacobian is being fitted on the shell) but the clean-point trace error does not -> case (c) above; or the V
  loss does not fall below the FM-only model's V loss -> optimisation/capacity, not supervision, is the limit.
- **E2 - Response head.** It can be trained post hoc on frozen checkpoints (forward passes of the denoiser only, as in
  Bao et al.'s second stage), so the 5 existing seeds and the colleague's model can be tested without retraining. Compare head vs Jacobian trace vs exact, at clean
  points and on the shell, per lambda. Confirms usefulness if the head's MAE is below the Jacobian's in the bands
  where the Jacobian is worst and |head - trace| predicts the per-point error (rank correlation). Refutes if the
  head is uniformly worse (then keep it only as a monitor).
- **E3 (only if E1 is positive)**: S by finite differences inside the compiled step as the cheap variant; T2 /
  head-consistency for the image-scale plan.

## 9. Open risks

- The shell-centre problem (2e) is structural for any clean-point readout of any denoiser; if E0 lands in case (c)
  none of the losses here addresses the measured error.
- The toy evidence is thin (2-3 seeds, d = 1, D = 12, a different parametrisation; smallest lambda 0.02, far above
  the 7.7e-6 of the spiral grid) and at equal wall-clock FM-only was as good or better; a benefit of V on a
  model whose FM loss has plateaued is a conjecture.
- The head's good small-lambda result relies on the Response being nearly constant across the noise shell; at the
  cross-over scale it was worse than the Jacobian, and it has not been tried for d > 1.
- With an imperfect mean all stop-gradient targets are inflated by the local FM excess (`+ ||q - q_theta||^2 /
  lambda^2` in the trace): the penalty can pull the trace up where the model is under-fitted.
- Forward-mode inside `torch.compile` is broken for LayerNorm/GroupNorm in torch 2.7.1 here; the hand-written tangent
  or FD are needed for the compiled recipe; FD loses accuracy below lambda ~ 1e-4 in float32.
- Per-probe target noise is O(d^2); nothing here was tested for d > 1 in training or for D > 12 in training.
- The floor used in section 2d is the clean-point exact trace, not the on-shell one (error up to +-0.2).
