# Sign of the small-λ trace error: β = 8, ν = ∞ under, heavy tails over

Question. Trained rectified-flow models with β = 8, ν = ∞ noise give a Jacobian trace T_model below the exact T* at
λ = 0.0039–0.015; heavier-tailed models give it above. Why?

Notation. Normalised units. y = query, q(y, λ) = t y + (1 − t) v(t y, 999 t), t = 1/(1 + λ), v = velocity core (the
Response uses only this head; the kernel-score core has its own weights). Response T = tr ∂q/∂y at a clean test point
y = x. Each task's data lie in a coordinate subspace S ("span", dimension 2–20); the other k = 30 − dim S coordinates
("off-span", k = 10–28) are exactly 0 for every data point. Z ~ K = the model's kernel, ρ = |Z_off|.

Short answer. The sign is decided in the off-span block, where the exact Jacobian is 0 for every kernel. The training
loss pins this block only on the shell of training inputs |y_off| = λρ; the clean point lies inside the shell, so its
value is an extrapolation. For a thin shell the network learns the radial slope of the off-span field too flat, and the
extrapolation to the centre then over-removes the off-span offset: a negative trace error. β = 8, ν = ∞ has the
thinnest shell of the grid. Medium shells (the Gaussian) extrapolate with the opposite bias, and heavy tails add a
positive error already on the shell. In a CPU retraining where only the law of the noise radius changes, the radius
law alone reproduces the ≈ 0.5 gap between β8 ν∞ and the Gaussian; the score core, through the shared gradient clip,
lowers both by ≈ 0.35, which makes β8 ν∞ negative as in the grid.

## 1. Where the error sits (measured, test b)

`jac_blocks.py`: full 30 × 30 Jacobian by autograd at the 256 trace points, λ = first 4 grid values, all 24 sources ×
3 seeds × 7 tasks (gate: trace = stored `common_response` to 1.1e-4). T_span = Σ_{i∈S} J_ii, T_off = Σ_{i∉S} J_ii.

Proven: E[X_i | Y = y] = 0 for i ∉ S at every y, λ and every kernel, so the exact off-span block is 0 and T* sits in
the span block. On flat tasks (gaussian4, crescent, uniform) the span block is the tangent block.

Measured (`blocks.png`; mean over seeds, points, 4 λ). gaussian4, β = 8, ν = 2.5 … ∞:

| | 2.5 | 3 | 5 | 10 | 30 | ∞ |
|---|---|---|---|---|---|---|
| T_off (exact 0) | +0.36 | +0.06 | +0.01 | −0.11 | −0.18 | −0.36 |
| T_span − T* | +0.02 | +0.02 | +0.05 | +0.06 | +0.02 | −0.03 |

The span block is within 0.06 of T* for all 24 sources on gaussian4. β = 8, ν = ∞ has T_off < 0 on every task with
k ≥ 24 off-span directions (crescent −0.33, exp −0.32, sphere4 −0.51, spiral −0.32) and T_off > 0 on the two tasks
with k = 10 (uniform +0.25, spaghetti +0.27). The ordering by kernel holds at each of the 4 λ separately (gaussian4
β8 ν∞ vs Gaussian: −0.31/−0.65/−0.17/−0.31 vs +0.41/+0.08/+0.08/+0.09). On curved tasks the span block adds a
positive error that grows with tail weight (sphere4 +0.66 at β8 ν2.5, +0.03 at β8 ν∞); it never produces the negative
sign.

## 2. What the loss pins (proven)

In the off-span coordinates the velocity target is deterministic, v*_off(u, t) = −u_off/(1 − t), the same linear map
for every kernel. With q_off = (1 − t)(v_off + Z_off), the off-span part of the loss is
E_{t ~ U(0.001, 1), X ~ μ, Z ~ K} [ |q_off(X + λZ, λ)|² ] (1 + λ)²/λ². It penalizes the off-span displacement of the
denoiser only at |y_off| = λρ, and P_{Z ~ K}(ρ < ε) = O(ε^k) as ε → 0: the clean point y_off = 0 is never visited.
The kernel enters this regression only through the input distribution (for the off-span target, through the law of ρ;
a radial kernel is fully described by the law of |Z|). ψ and the tangent posterior do not appear.

## 3. Mechanism A: thin shell → flat radial slope → over-removal at the centre

### 3a. Interpolation identity (derived; measured)
Write the learned field along a normal ray y = x + λ r e as q_off = λ h(r) e (radially symmetric part). Then
T_off(r) = h′(r) + (k − 1) h(r)/r, and on the shell r = R0 the diagonal elements are c_rad = h′(R0) (radial) and
c_ang = h(R0)/R0 (each angular one). If h is an odd cubic between 0 and R0 (h = a r + b r³),

  T_off(0) − T_off(R0) = −((k + 2)/2) (c_rad − c_ang)(R0).

The angular element is fixed by the values of q on the shell, which every direction samples. The radial element needs
the spread of ρ. A radial slope that is too flat (c_rad > c_ang) makes the clean point negative, amplified by
(k + 2)/2 = 13.5 for gaussian4.

Test (`ray_probe.py`, `ray_analysis.py`, gaussian4, 10 kernels × 3 seeds × 4 λ, 64 points × 4 directions, R0 = median
ρ): predicted vs measured T_off(0) − T_off(R0): Pearson 0.85, slope 1.14, same sign in 104/120 cases
(`ray_scatter.png`). Profiles in `ray_profiles.png`: β8 ν∞ goes from +0.14 on the shell to −0.36 at the centre; the
Gaussian from +0.02 to +0.16.

### 3b. Why the radial slope is too flat for a thin shell (derived under a ridge model; hypothesis about the network)
Coordinates a = log r (input radius), b = log λ (condition). Training inputs lie on the band a − b = log ρ, of width
σ = sd_{Z ~ K}(log ρ), long in b. The target log-speed of the off-span velocity is exactly a − b (constant along the
band). Fit a local linear model κ_a a + κ_b b with a ridge penalty μ(κ_a² + κ_b²). With b independent of ρ and
Var(b) ≫ σ², the normal equations give

  ε_r = κ_a = σ²/(σ² + 2μ),   ε_t = κ_b = −σ²/(σ² + 2μ)   (exact: +1 and −1/(1 + λ) ≈ −0.99).

Both elasticities shrink by the same factor; the shrinkage grows as 1/σ². Then c_rad − c_ang ≈ 1 − ε_r ≈ 2μ/σ² > 0 and
T_off(0) − T_off(R0) ≈ −(k + 2)μ/σ². Prediction: negative inward term, strongest for the thinnest shell; no
dependence on ψ or on the tangent posterior.

Shell widths σ (k = 25): β8 ν∞ 0.092, β4 ν∞ 0.112, β8 ν30 0.114, β3 ν∞ 0.124, Gaussian 0.145, β8 ν10 0.165,
β8 ν5 0.248, β2 ν5 0.379, β8 ν2.5 0.431, β2 ν2.5 0.566 (`kernel_facts.json`). With k = 10 every kernel has σ ≥ 0.21.

### 3c. Tests
- Measured elasticities on the shell (gaussian4): β8 ν∞ ε_r = 0.971/0.976/0.970, ε_t = −0.946/−0.938/−0.944 (exact
  −0.99): both shrunk, as 3b says. Mean ε_r by kernel and T_off(0): β8 ν∞ 0.972 / −0.36; β4 ν∞ 0.992 / −0.03;
  β8 ν30 0.994 / −0.17; β8 ν10 0.994 / −0.11; β3 ν∞ 0.995 / +0.04; β8 ν5 0.999 / +0.01; β2 ν5 1.001 / +0.05;
  Gaussian 1.002 / +0.16; β8 ν2.5 1.006 / +0.36; β2 ν2.5 1.013 / +0.73. Spearman(ε_r, T_off(0)) = 0.95 over the 10
  kernels, 0.82 over the 30 models.
- Other tasks (`ray_probe_task.py`, 32 points × 4 directions, 3 seeds). crescent (k = 27): β8 ν∞ ε_r =
  0.977/0.974/0.972, T_off(0) = −0.24/−0.50/−0.38 with T_off(R0) = +0.05/+0.08/+0.20; Gaussian ε_r = 1.000–1.002,
  T_off(0) = −0.16/+0.08/+0.18. uniform (k = 10, σ = 0.21 for β8 ν∞): β8 ν∞ ε_r = 1.026/1.017/1.018 > 1 and
  T_off(0) = +0.29/+0.26/+0.17; Gaussian ε_r = 1.016/1.019/1.034, T_off(0) = +0.15/+0.23/+0.30. In 10 off-span
  directions no shell is thin and the lever is (k + 2)/2 = 6: no negative block, as predicted.
- Grid map (test a, `signed_map.png`): cells with a negative 3-seed mean are β8 ν∞ on 5 tasks, β8 ν30 on 3,
  β8 ν10 on 2, and β = 3–4 with ν ≥ 30 on crescent, i.e. only kernels with σ ≤ 0.165;
  Spearman between σ and the signed error over the 24 kernels: sphere4 0.97, exp 0.86, crescent 0.78, gaussian4 0.57,
  spiral 0.48; uniform −0.73 (k = 10: no thin shells, sign positive everywhere).
- Controlled retraining (`toy_train.py`, `toy_summary.py`, `toy_profiles.png`; measured). Same backbone and
  velocity target on gaussian4 data; velocity core only (no score head); t ~ U(0.95, 1), 6000 steps, batch 1024,
  2–3 seeds; the only difference between runs is the law of the noise radius |Z|. T_off at the 256 clean points,
  4 λ: log-normal radius σ = 0.078: −0.17/−0.41; β8 ν∞ (σ = 0.092): −0.09/+0.20/+0.36; log-normal σ = 0.134:
  +0.41/+0.42; Gaussian (σ = 0.144): +0.56/+0.59/+0.72; log-normal σ = 0.306: −0.01/+0.03. The displacement m(r)
  inside the shell (seed means) is negative for σ ≤ 0.09, positive for σ ≈ 0.13–0.14, ≈ 0 for σ = 0.31 (the gap is
  filled). So the radius law alone, without ψ, the score head or any other feature of β, moves the clean-point block by
  ≈ 0.46 between β8 ν∞ and the Gaussian (grid: 0.52). Without the score core the toy's level is higher than the grid's,
  so β8 ν∞ itself is negative only in 1 of 3 seeds; the thinner log-normal shell is negative in both. With the score
  core (section 5) β8 ν∞ is negative in both seeds (mean −0.20) and the Gaussian positive (+0.30).

## 4. Positive terms (measured; origin open)
B1, medium shells. The Gaussian has ε_r ≈ 1.00 on the shell yet T_off rises inward from +0.02 to +0.16 (grid), and in
the toy m(r) > 0 inside the shell for σ ≈ 0.13–0.14: the learned off-span speed is suppressed near the centre (under-
removal), the opposite extrapolation bias to A. It vanishes when the gap closes (log-normal σ = 0.31). The cubic model
of 3a under-predicts this term (+0.04 predicted vs +0.15 measured for the Gaussian). It depends on the optimisation:
adding the score core with its shared gradient clip lowers the toy Gaussian from +0.62 to +0.30 (section 5).

B2, heavy tails. The off-span block at the median shell radius, T_off(R0): +0.54 (β2 ν2.5), +0.27 (β8 ν2.5), +0.14 (β8 ν∞), 0.01–0.08
for the others. For ν = 2.5 the denoiser leaves an outward off-span displacement m(r) = e·q/λ ≈ +0.03 (β8) and
+0.06 (β2), roughly constant over r = 2–8, i.e. it under-removes the off-span offset on its own training inputs. A
constant outward residual δ gives ε_r = r/(r − δ) > 1 and a positive inward term too, which matches the heavy-tail
rows of 3c. Hypothesis, untested: harder regression with heavy-tailed targets (most draws at ρ ≈ 2.5, rare draws up to
ρ ~ 100).

The sign is the balance: B1, B2 ≥ 0; A < 0 only for thin shells. β = 2 never reaches σ < 0.145, so its error at
fixed small λ stays flat in ν for ν ≥ 5; β = 8 crosses from σ = 0.25 (ν = 5) to 0.09 (ν = ∞), so its error depends on ν.

## 5. Discarded mechanisms
- Smoothing in y (derived). Convolving the exact field with a small kernel in y leaves the off-span block 0, both in
  denoiser coordinates (q_off ≡ 0) and in network coordinates (v*_off is linear in u). It changes only the span block,
  by averaging the tangent Jacobian over nearby |y_off|, which for β = 8 replaces s_d² by the smaller w²(ρ) and gives an
  over-estimate. Wrong block and wrong sign; measured span-block error ≤ 0.06.
- Tangent posterior shape (s_d; clean-point vs training-input along-plane width; the Student formula). It acts in the
  span block, at order λ²|Δ log p| |s_d² − w²|. Its sign is opposite: a model trained at typical inputs sees an
  along-plane width w² ≈ 0.97 < s_5² = 3.36 (β8 ν∞), so it would under-shoot the deficit T* − d and over-estimate.
  Measured span-block error on gaussian4 ≤ 0.06. Discarded.
- "A finite network blurs the field over neighbouring λ, i.e. a scale mixture of kernels, so s_d shrinks and the trace
  rises." Wrong as stated (derived): a fixed-weight average over λ′ of posterior means is not the posterior mean under
  the mixture kernel, whose weights π(λ′ | y) ∝ w(λ′) p_{λ′}(y) depend on y (at a clean point p_{λ′}(y) ∝ λ′^{−k}), so
  the mixing lemma does not apply. At fixed y the blur of exact denoisers keeps the off-span block exactly 0. A blur
  matters only at fixed network input u = t y, where it is the across-band smoothing of 3b, and there it predicts the
  negative sign for thin shells, not a positive sign for all kernels.
- Shape of the score target ψ ∝ |z|⁶ z as the cause of the sign. The Response never calls the score core; the only
  coupling is the shared gradient-norm clip over both cores. Toy with the score core and the shared clip: β8 ν∞
  −0.35/−0.05 (mean −0.20), Gaussian +0.19/+0.40 (mean +0.30); velocity only (3 seeds): means +0.16 and +0.62. The
  score core lowers both kernels by the same ≈ 0.35 and leaves the β8 ν∞ − Gaussian gap at ≈ 0.5 (measured). So ψ sets
  the level, not the kernel ordering; with it the toy is close to the grid (−0.36, +0.16). The clip is active on 93% of
  steps with the velocity core alone (median gradient norm 1.65) and on 99.5–100% with both cores (2.6–3.2); how this
  lowers the level is not resolved.
- "Light-tailed inputs never come near the manifold." Correct but not the control variable: P_{Z ~ K}(ρ < med/2) ≤ 4e-5 for
  β = 8, ν ≥ 5, whose signs differ. What matters is the width of the shell (σ), not its distance from the manifold.

## 6. Open
- At equal σ, β = 8 is more negative than β ≤ 4 (β8 ν10, σ = 0.165: −0.11; Gaussian, σ = 0.145: +0.16). Shell width
  alone does not order all 24 kernels (Spearman 0.65 on gaussian4).
- Origin of B1 (inner under-removal at medium shell width) and B2 (positive in-sample off-span residual for ν ≤ 3).
  The toy's wide log-normal radius (σ = 0.31) shows no B2, which suggests B2 comes from heavy tails, not width.
- The positive span-block error on curved tasks (sphere4, exp, spiral), which grows with tail weight.
- The ridge model of 3b is a description, not a derivation of the network's bias; its μ is not predicted.
- How the score core lowers the velocity core's off-span block by ≈ 0.35 through the shared clip (toy, 2 seeds).

## Files
`signed_map.py` → `signed_map.{json,png}` (test a); `jaclib.py` (CPU loader, Jacobian); `jac_blocks.py` →
`jac_blocks.json`, `plot_blocks.py` → `blocks.png` (test b); `kernel_facts.py` → `kernel_facts.json`;
`ray_probe.py` → `ray_probe.{npz,json}`, `ray_analysis.py` → `ray_profiles.png`, `ray_scatter.png`,
`ray_analysis.json`, `ray_probe_task.py` → `ray_probe_{uniform,crescent}.json` (test c); `toy_train.py` → `toy/*.json`,
`toy_summary.py` → `toy_summary.json`, `toy_profiles.png`.
All CPU; models and exact references read from `../gent_grid_winner/`.
