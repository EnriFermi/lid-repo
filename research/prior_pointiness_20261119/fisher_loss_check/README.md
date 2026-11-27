# Fisher–Stein loss check: predicted vs measured best noise law (β, ν)

Tested loss (coordinator's derivation): L(K) = Σ_λ w(λ) [bias²(K, λ) + c² D² I(K) exc(λ)], D = 30,
bias²(K, λ) = mean_x (T*_Gauss(x, λ s_d(K)) − d)², I(K) = per-coordinate Fisher information of the unit-variance kernel,
exc(λ) = E|q_θ − q|²/(D λ²).
Scope: main variant only. The coordinator stopped the rest after the c fit (exc (i), weights B/C, joint (β, ν) and the figure were not done).

## Random variables
- x: uniform on the 256 trace points of a task (true LID d).
- λ_k: the 13 protocol λ ≤ 1.
- Draws for exc: X uniform on the 256 held-out points, t = 0.001 + 0.999 U with U ~ Uniform(0, 1), Z ~ the cell's own kernel, λ = (1 − t)/t; 16 draws per point.
- exc_norm per draw = t² (|v_θ − v*|² − V)/30, where V is the Monte Carlo variance of v* (V = 0 for the quadrature tasks).

## Gates
- (a) Passed. s_d² and I by quadrature (kernel_consts.py) equal the Student closed forms and the reference values to 3 digits for β = 2 and 8.
- (c) Passed. The per-draw recompute reproduces velocity.exc of loss_normalized_table.json; max relative difference 4e-16 over the 504 smooth models.
- (b) Collapse T*_K(x, λ) ≈ T*_Gauss(x, λ s_d), λ ≤ 1 (collapse_check.py, collapse_check.json). Measured:
  - β = 2 holds for λ ≥ 0.036. It fails at small λ on the spiral with ν ≤ 10: exact bias² is 0.49–0.75, the collapse gives ~0. It also fails on uniform: bias² off by up to 35%, mean T off by up to 0.34.
  - β = 8 holds only approximately. Max relative error of bias² over λ ≤ 1 is 0.15–0.48 on 6 tasks. On λ ≥ 0.1 the collapse underestimates bias² by 15–45% (spiral, sphere4, gaussian4). Spaghetti with ν ≥ 5 fails at λ = 0.81 (ν = ∞: 0.94 vs 0.054).
  - Max |Δ mean T| for β = 8 is up to 0.35 on sphere4 and up to 0.86 on spaghetti.
  - At λ_A (below), replacing the collapse by the exact grid bias changes the β = 8 grid argmin only for the spiral (10 → 5; measured best is 3). Spearman changes for the spiral (−0.89 → −0.77) and spaghetti (−0.09 → −0.37). All other argmins stay the same (exactbias_at_lamA.json).

## c fit (measured): no relation
- Regression of log mean_x |T_θ − T*| on log D sqrt(I exc(λ_k)). One point per (task, cell, seed, λ_k ≤ 1); exc in the protocol λ bin, at least 20 draws per bin; n = 5040.
- Pearson r (log) = 0.026, Spearman 0.009.
- Free slope 0.016; the bound implies slope 1.
- Residual sd 1.05 in log units, a factor of about 2.9.
- c = 0.227.
- Within-task Pearson r: −0.21 (crescent) … +0.40 (spaghetti); |r| < 0.05 on the other 5 tasks.
- Consequence (derived): the model term c² D² I exc in L is not supported by data. The bound concerns E over noisy Y of the signed difference tr(J_θ − J); the readout is |T_θ − T*| at the clean x.

## Main table: exc (ii), weight (A), bias by collapse
- exc (ii): exc pooled over 3 seeds in λ ∈ [λ_A/2.4, 2.4 λ_A]; log exc interpolated linearly in 1/ν.
- Weight (A): λ_A = median λ* of the Gaussian cell (rule full).
- ν* = argmin over ν ∈ [2.5, ∞] (continuous).
- Grid columns: argmin over the 6 ν of the grid, prediction / measurement (mean trace_m256 over 3 seeds at λ*).
- ρ = Spearman between L and measured MAE over the 6 ν.

| task (d) | λ_A | measured best (β, ν), MAE | ν*(β=2) | ν*(β=8) | grid β=2 pred/meas | grid β=8 pred/meas | ρ β=2 | ρ β=8 |
|---|---|---|---|---|---|---|---|---|
| spiral (1) | 0.52 | (3, 5), 0.168 | ∞ | 6.9 | ∞ / 3 | 10 / 3 | −0.26 | −0.89 |
| uniform (20) | 0.015 | (4, ∞), 0.075 | 3.9 | 16.9 | ∞ / 5 | 30 / 3 | 0.66 | −0.43 |
| exp (2) | 0.036 | (2, 10), 0.220 | 4.6 | 4.6 | 5 / 10 | 5 / 5 | 0.49 | 0.54 |
| crescent (3) | 0.056 | (4, 3), 0.077 | 6.1 | 4.4 | 5 / 5 | 5 / 3 | 0.77 | 0.43 |
| gaussian4 (5) | 0.0095 | (8, 2.5), 0.098 | 14.3 | 3.7 | 10 / 5 | 5 / 2.5 | 0.26 | 0.66 |
| spaghetti (1) | 0.52 | (3, 3), 0.049 | ∞ | 9.6 | ∞ / 5 | 10 / 3 | −0.31 | −0.09 |
| sphere4 (5) | 0.036 | (4, 3), 0.086 | 10.2 | 3.3 | 10 / 5 | 3 / 5 | −0.09 | 0.94 |

Uniform, β = 2: L is nearly flat over the grid (0.295–0.337), so the continuous minimum (3.9) and the grid argmin (∞) differ.

Matches of grid argmin (measured):
- β = 2: only crescent.
- β = 8: only exp.
- Near-miss: gaussian4, β = 8 (predicted 5, measured 2.5; MAE 0.105 vs 0.098).
- Mean ρ over the 7 tasks: 0.22 for β = 2, 0.17 for β = 8.

Mechanism (derived from the numbers in results.json):
- At λ_A ≤ 0.06 the Gaussian-cell bias² is small: gaussian4 0.011, sphere4 0.12, spaghetti 0.0006 (λ_A = 0.52).
- L(ν) is therefore dominated by c² D² I exc, which grows toward heavy tails. This pushes ν* up, while the measured MAE is lowest at ν ∈ {3, 5} in 6 of 7 tasks for β = 2 (exception: exp, ν = 10) and in 6 of 7 for β = 8 (exception: gaussian4, ν = 2.5).

## Files
- kernel_consts.py: s_d, I by radial quadrature, plus the closed forms.
- collect.py: per-draw exc_norm and the per-λ model error e_T. Writes collect.pkl, about 45 MB, which was deleted; rerun to regenerate (13 s).
- main_A_ii.py: c fit and the main table, written to results_interim_A_ii.json.
- collapse_check.py: gate (b), written to collapse_check.json.
- exactbias_at_lamA.json: exact grid bias at λ_A and the resulting argmin and Spearman.
- results.json: everything above in one file.

Run: `CUDA_VISIBLE_DEVICES=0 /home/coder/project/lid-repo/.venv/bin/python -B collect.py && ... main_A_ii.py && ... collapse_check.py`.
