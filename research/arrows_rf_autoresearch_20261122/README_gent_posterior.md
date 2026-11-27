# Analytic part for each noise law of the β×ν grid (2026-11-22, second part)

## Why

In the stopped grid, all cells had one and the same fixed analytic part of the network: the posterior mean of the
per-pixel prior under Gaussian noise (common.py, Head with precond='pixel'). For the 23 generalized-t cells and the ball
this is not the posterior. The pixel occupancy probability was computed from Gaussian likelihoods. Pixels were treated as
independent in the noise, although t-noise has one random radius for all 3072 coordinates. The score head received
E[Z | y], whereas its target is E[ψ(Z) | y], ψ = −∇log k. Therefore the cells were not compared on equal terms. Here the
analytic part is replaced by the posterior under the same per-pixel prior, but for the noise law of the respective cell,
and checked by gates G0–G5.

## What is computed

Readout coordinates: u = y/t = X + λZ, λ = (1−t)/t. Prior π(x) = Π_i [(1−p_i) δ(z0_i) + p_i N(μ_i, σ_i²)], estimated on
the fit images. The noise Z is radial, density ∝ k(|z|²), unit coordinate variance; ψ(z) = κ(|z|²)·z,
κ(r²) = −2 d log k/d r² (for the Gaussian κ ≡ 1). The exact posterior p(x | u) ∝ π(x)·k(Q(x)/λ²), Q(x) = |u − x|²: all
pixels are coupled through a single number Q.

The tilted measure π_τ(x) ∝ π(x)·exp(−τQ(x)/(2λ²)) is the same per-pixel formula with noise variance v = λ²/τ instead of
λ². The posterior density of Q equals p_Q(q)·k(q/λ²), where p_Q is the distribution of Q under the prior. At D = 3072 it
is narrow. Its mode (Laplace's method in Q, then equivalence of ensembles for a single pixel) gives the rule: τ* solves
τ = κ(E_{X ~ π_τ}[Q(X)]/λ²); for the ball, where k = 1{r² ≤ D+2}, E_{X ~ π_τ}[Q(X)] = λ²(D+2), τ* ≥ 0. Then:

- m = E[X | u] ≈ E_{X ~ π_τ*}[X], per pixel in closed form;
- E[Z | u] = (u − m)/λ, an identity for any noise law;
- E[ψ(Z) | u] ≈ τ*·(u − m)/λ (κ at the posterior radius);
- gate (G3) g_i = P_τ*(occ_i | u_i) + (1 − P_τ*(occ_i | u_i))·v*/(1 + v*), v* = λ²/τ*, where
  P_τ*(occ_i | u_i) = sigmoid(log(p_i/(1−p_i)) + ½log(v*/(σ_i²+v*)) + (u_i−z0_i)²/(2v*) − (u_i−μ_i)²/(2(σ_i²+v*))).

Heads: v = m − (u − m)/λ + g·F_v(y/s, t), s = τ*(u − m)/λ + t·τ*·g·F_s(y/s, t), s = √(t² + (1−t)²). For the Gaussian
τ* = 1, and everything coincides with the old formula. The error of the rule is O(1/n_eff), where n_eff is the number of
pixels with a non-degenerate posterior. τ* is found from 20 grid points log τ ∈ [−12, 16] and 6 Newton steps with a
bracket safeguard. The last step is taken from a detached point, so the derivative in u is the exact implicit derivative
−F_u/F_η.

## Gates

Notation: X is an image (a real val image or a sample from the pixel prior), Z ~ the noise law of the cell (unit
coordinate variance), u = X + λZ. Error of the formula for m:
eps_m = E_{X, Z}|m_formula(u) − m_exact(u)|² / E_{X, Z}|m_exact(u) − X|² (fraction of the Bayes error); for the score
likewise with ψ(Z) in place of X. m_exact is importance sampling under the pixel prior (for Student, cross-checked
against exact quadrature over the scale S ~ InvGamma(ν/2, (ν−2)/2)).

**G0 (g0.json).** Cell β = 2, ν = ∞, 1000 val images, 9 loss times + 1000 random t: max |difference| = 0 for v, s and
gate, both in the shipped branch and when the Gaussian is run through the general solver (τ* − 1 = 0 exactly). The
threshold was ≤ 1e-6.

**G2 (g2_full3072.json, g2_scan.json).** D = 3072, all 23 generalized-t sources and the ball, λ ∈ {0.01, 0.11, 0.43, 1,
2.33, 9, 99}, 8 real images and 8 prior samples each:

- smooth laws: eps_m ≤ 6.0e-5, eps_s ≤ 6.5e-5, median 2.5e-5 at an intrinsic Monte Carlo noise of 2.5e-5: the error is
  indistinguishable from zero; old Gaussian formula: at finite ν eps_m 2e-5–11, eps_s 0.03–5·10³; at ν = ∞, β = 3–8
  eps_m 2e-5–1.5e-3, eps_s 2e-4–18;
- ball: eps_m ≤ 3.5e-4 at noise 3e-4; Gaussian formula 1.6e-4–8.2e-3.

The error decreases with D (pixels are subsets of real images, 9 cells, median / maximum of eps_m over cells and λ):

| D | 8 | 32 | 128 | 512 | 3072 |
|---|---|---|---|---|---|
| median | 4.4e-3 | 1.4e-3 | 1.3e-4 | 3.7e-5 | 2.5e-5 |
| maximum | 2.0 | 2.2e-2 | 7.7e-4 | 1.0e-4 | 6.0e-5 |
| MC noise | 1.1e-5 | 1.3e-5 | 1.3e-5 | 2.5e-5 | 2.5e-5 |

Example b2_n2.5, λ = 0.43: 3.5e-2 → 1.2e-2 → 3.6e-4 → 4.5e-5 → 2.5e-5. Roughly 1/D up to D = 512; beyond that it hits
the MC noise.

**G1 (g1.json).** Held-out loss of the analytic part alone (F = 0), val[:2000], 9 times and t ~ U[0.001, 1]:

| cell | L_v old → new | L_s old → new | worst L_s bin |
|---|---|---|---|
| b2_n2.5 | 1.626 → 0.493 | 3.735 → 0.600 | −80% |
| b2_n10 | 0.773 → 0.703 | 0.338 → 0.142 | −49% |
| b3_n3 | 0.997 → 0.604 | 1.342 → 0.285 | −74% |
| b4_n5 | 0.825 → 0.690 | 0.433 → 0.157 | −55% |
| b8_n30 | 0.725 → 0.724 | 0.129 → 0.114 | −8% |
| b3_ninf | 0.722 → 0.721 | 0.1118 → 0.1120 | +0.5% (t = 0.2) |
| b4_ninf | 0.722 → 0.720 | 0.1120 → 0.1124 | +1.0% (t = 0.2) |
| b8_ninf | 0.722 → 0.718 | 0.1131 → 0.1142 | +3.6% (t = 0.2) |
| ball | 0.722 → 0.713 | — | — |

L_v is not worse in any cell at any t. L_s is worse only at ν = ∞, β ∈ {3, 4, 8}, t = 0.2–0.9. The cause is the pixel
prior itself on real images (diag_score_b8_ninf.json, 48 images): the exact IS posterior gives the same L_s as the new
formula (difference ≤ 1e-5); τ* differs from the true κ(|Z|²) by 3–6% (RMS), while κ(|Z|²) itself at ν = ∞ is spread by
only ~4%, so κ = 1 happens to be closer. An oracle with the true radius is better than both formulas. User's decision:
accept.

**G3.** Gate: the formula in the section above, i.e. the occupancy probability and the factor v*/(1+v*) of the same
tilted posterior. For the Gaussian (v* = λ²) it is the previous gate.

**G4 (g4.json, smoke_gauss_check.json, runs_smoke_v2/).** JVP through the solver versus a central finite difference
(float64, 6 cells × 3 λ): relative error ≤ 1.2e-5. On a free H100: training 53.3 steps/s (b8_ninf) versus 53.5–53.9 for
the Gaussian, ball 104.9; compilation and graph capture 21 s (b8_ninf), 83 s (ball), 10–12 s (Gaussian); readout of
1.392 M JVP rows + loss + 64 samples: 152 s versus 115 s for the old part (on the test part without compilation 12.0 k
rows/s versus 14.2 k). CUDA graph works.

**G5 (g5.json, g5_response.png, g5_samples.png).** Seed 0, winner recipe, 27 400 steps. The control without the analytic
part and the remaining cells were stopped in favour of grid v2.

| model | L_v | L_s | λ* | MAE Full | MAE Response | best MAE Response (λ) | empty samples | L1 of arrow count |
|---|---|---|---|---|---|---|---|---|
| b2_n2.5, corrected | 0.117 | 0.135 | 999 | 21.1 | 5.85 | 5.85 (999) | 0.6% | 0.06 |
| b2_n2.5, current (grid_runs) | 0.503 | 0.544 | 108 | 2.49 | 3.60 | 2.25 (69) | 0.2% | 0.03 |
| b8_ninf, corrected | 0.163 | 0.019 | 999 | 15.2 | 15.2 | 15.2 (999) | 0% | 0.05 |

The loss of the corrected model is 4 times lower, but the readout at a clean point is worse. For b2_n2.5 the Response of
the corrected model does not follow 6k at any λ: at small λ about 124 / 240 / 353 / 449 for k = 1..4 (≈ the number of
occupied pixel channels), at λ = 11.7 it is 16 / 31 / 53 / 78, at λ = 999 it is 17.9 for every k (the MAE 5.85 is a
coincidence). For b8_ninf, Response passes through zero and goes down to −300 at λ ≈ 2; the protocol's best answer is
"Response ≈ 0". In the coordinate λ·s_d the curves of different k do not coincide.

Hypothesis (not tested): at a clean point the posterior noise radius is small, the effective noise of the analytic part
is of order λ·s_d (s_d = 0.0128 at ν = 2.5), the analytic part hardly sees any noise, and the network does not correct
this, because such points almost never occur in training. The λ grid ends at 999, which is λ·s_d = 12.8 at ν = 2.5.

> **Correction (2026-11-23).** This hypothesis was later developed into the attribution of the readout failure to
> λ-conditioning (`sigma_cond/NOTE_lambda_vs_sigma_conditioning.md`). Later experiments did not support that
> attribution; see the correction block in that note. Current interpretation (hypothesis, single-seed results): the
> corrected per-noise analytic part, not the conditioning variable, causes the failure.

## Files

- gent_posterior.py: noise families, moments of the tilted measure, τ* solver, analytic();
- model_gp.py: two-head model with the corrected part (precond 'pixel_gent'), training CLI;
- test_posterior.py: G0 and G2 (exact IS and GSM references); g1_losses.py: G1; diag_score_ninf.py: b8_ninf diagnostics;
- g4_check.py: G4 (JVP versus finite difference); g5_eval.py, g5_report.py: G5; g5_queue.sh, g5_worker.sh, g5_finish.sh:
  G5 queues;
- grid_v2.py, launch_grid_v2.sh, recipe_grid_v2.json, budget_v2.json: grid v2 (launched 05:13:36 UTC, tmux arrowsgrid,
  grid_runs_v2/, logs/grid_v2.log; 24 300 steps, estimated end ~18:30 UTC);
- smoke_gauss_check.py / .json, smoke_gauss_repeat.py / .json, runs_smoke_v2/, logs/smoke_grid_v2.log: smoke test of
  grid v2;
- logs/buggy_solver/: results before the fix of the Newton safeguard step (kept for the record).
