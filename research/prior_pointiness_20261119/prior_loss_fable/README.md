# Loss for the noise-law parameters φ = (β, ν) that targets the LID readout

Status: candidate criterion, derived and checked on synthetic tasks; not yet tested on trained image models.

2026-11-22. Labels: [P] proven, [D] derived to leading order, [H] heuristic, [M] measured (section 6).

## 0. Notation

- X ~ μ on a d-dim support A ⊂ R^D, Z ~ k_φ (radial, unit coordinate variance), Y = X + λZ.
- q(y, λ) = E_{X ~ p(·|Y=y)}[X], J = ∂q/∂y, ψ = −∇ log k_φ, U = (Y − X)/λ.
- Clean point: y = x ∈ A. T = tr J (Response). σ = λ s_d(φ).
- μ_i: eigenvalues of J (with multiplicity). P: orthogonal projector on T_xA.
- θ: network; J_θ its Jacobian. Everything below is evaluated at clean points unless stated.

## 1. Two constraints on any φ-loss

1.1 [P] A functional of J_θ at clean points has no direct φ-derivative: its input (x, λ) contains no noise draw. φ acts only through θ(φ).
Consequence: a per-step φ-gradient needs a model of θ(φ). Two options:
- M1. φ-conditioned network. Each training sample draws φ_b = ω + τ·ξ, ξ ~ N(0, I_2) (in (log β, log(ν − 2)) coordinates), noise Z ~ k_{φ_b}, and the network receives φ_b as an extra condition. θ is trained by FM + L_J only. ω is trained by ∇_ω E_{ξ ~ N(0,I_2)} E_{x ~ μ}[F(J_θ(x, λ; ω + τξ))], θ under stop-gradient. τ fixed and small (the network must fit a 2-parameter family of noise laws only near ω). [H] the conditioned network approximates the best response θ*(φ) near ω.
- M2. One-step hypergradient: ∇_φ F(θ − η ∇_θ L_train(θ, φ)), noise radius reparametrised (R = (ν G_1/G_2)^{1/β}, G_1 ~ Gamma(D/β), G_2 ~ Gamma(ν/β), implicit Gamma gradients). Cost ≈ 3–4 training steps per φ-step; greedy bias. Not recommended.

1.2 [D] Readouts at training inputs do not gain from the prior. Student, flat A, constant density: tr J(y) = d at every y (integration by parts on the slice k(√(|u_∥|² + |y_⊥|²/λ²))). With a varying density the posterior width at y is σ²(y_⊥) = ((ν − 2)λ² + |y_⊥|²)/(ν + D − d − 2), and E_{Z ~ k_φ}[σ²(λ Z_⊥)] = λ² for every ν. So a shell-averaged readout E_{Z ~ k_φ}[tr J(x + λZ)] has, at leading order, the Gaussian bias at level λ, not at λ s_d.
Consequence: the s_d² gain of a heavy tail exists only at |y_⊥| ≪ λ√(D − d), where training inputs have no mass. A φ-loss that targets the clean-point readout must probe the model at clean points (agrees with F3).

1.3 [D] The exact part of any faithful loss is monotone in s_d at fixed λ (the exact bias is, F2). Under the collapse T*_K(λ) = T*_G(λ s_d) the minimum over λ ∈ (0, ∞) of an exact clean-point functional does not depend on φ. So with a d-free λ rule of the form "argmin over λ", φ enters only through (i) the model's clean-point error and (ii) the lower edge of the λ range. No built-in drift to ν → 2 remains except (ii).

## 2. Spectral structure at a clean point

2.1 [P] Flat A, constant density, any radial k: J* = P for every λ. (U ∈ A; J = E_{U}[κ(|U|) U Uᵀ] with ψ(u) = κ(|u|)u; trace = d by integration by parts on A; isotropy.)
2.2 [P] Flat A, any density: J* = P J* P at a clean point (q ∈ A; ∂q/∂y_⊥ = 0 by the reflection y_⊥ → −y_⊥).
2.3 [D] J* = P + σ² H + o(σ²), H = ∇²_A log p(x), tr H = Δ_A log p (slice theorem). Checked for β ∈ {2, 4, 8}, ν ∈ {3, 5, 10, ∞}: toy_spectral.py, eigenvalues match to 1–2 % at σ² ≤ 0.01.
2.4 Model: write the spectrum of J_θ as d eigenvalues 1 + ε_i and D − d eigenvalues ε'_j (assumption S: all |ε_i|, |ε'_j| ≤ r < 1/2). ε contains the exact part σ² η_i (η_i eigenvalues of H) and the model error.

## 3. Spectral readout and its bound

h(m) = 3m² − 2m³ (h(0) = 0, h(1) = 1, h'(0) = h'(1) = 0).

- Readout: S = tr h(J_θ) = 3 tr J_θ² − 2 tr J_θ³.
- Defect: Δ = ‖J_θ − J_θ²‖_F², relative defect ρ = Δ/‖J_θ‖_F².

3.1 [P] tr J_θ − d = Σ_i ε_i + Σ_j ε'_j.
3.2 [P] S − d = −3 Σ_i ε_i² + 3 Σ_j ε'_j² − 2 Σ_i ε_i³ − 2 Σ_j ε'_j³. First-order errors cancel.
3.3 [P] Under S: |S − d| ≤ c_r Δ, c_r = (3 + 2r)/(1 − r)² (c_{1/4} = 6.2). Proof: Schur, Σ_i |μ_i(1 − μ_i)|² ≤ ‖J − J²‖_F², and |μ(1 − μ)| ≥ (1 − r)|ε|.
3.4 [P] Under S: |tr J_θ − d| ≤ √D · Δ^{1/2}/(1 − r). Loose by up to √D; S is the readout the defect controls.
3.5 [D] Exact, flat A: S* − d = −3σ⁴‖H‖_F² + O(σ⁶), Δ* = σ⁴‖H‖_F² + O(σ⁶), versus T* − d = σ² tr H. Checked: toy_spectral.py (ν = 3, λ = 0.2: S* − d = −9.56e-5, predicted −9.70e-5; T* − d = −6.9e-3).
3.6 Why ρ and not Δ: J → 0 as λ → ∞ gives Δ → 0 (rank-0 projector). ρ → 1 there. Near a rank-d projector ρ ≈ (Σ ε² + Σ ε'²)/d.

## 4. Candidate losses

### A. Idempotency defect (recommended)

- Definition: F_A(φ) = min_{λ ∈ Λ} E_{x ~ μ}[ρ_θ(x, λ; φ)], Λ = {λ ≤ λ_max}, λ_max = 1 in units of the data RMS.
- λ rule (d-free): λ̂ = the argmin. Readout: S(x, λ̂).
- Relation to the LID error: 3.3, E_{x ~ μ}|S − d| ≤ c_r E_{x ~ μ}[Δ] under S [P]. Exact part 3.5 [D].
- Non-degeneracy: 1.3. At an exact θ the minimum sits at the lower edge of Λ, value ∝ (λ_min s_d)⁴. For a trained θ the minimum sits at the model's reliability floor, value ≈ exact part at (λ_floor(φ) s_d(φ)) + model part. An interior optimum in ν exists iff λ_floor or the model part grows as ν → 2; that is the measured mechanism of the U-shape, and F_A measures it directly. If the model were exact, ν → 2 would be the true optimum.
- Per step: clean sub-batch, one probe v ~ N(0, I_D), three JVPs: a = J_θ v, b = J_θ a, c = J_θ b. Then tr J ≈ v·a, tr J² ≈ v·b, tr J³ ≈ v·c, Δ ≈ ‖a − b‖², ‖J‖_F² ≈ ‖a‖². With M1 the ω-gradient is one backward pass through the three JVPs with respect to the φ-condition. Estimate: + 6 forward-equivalents and one backward on the sub-batch.
- Failure modes:
  - false projector: J_θ idempotent with rank ≠ d gives ρ = 0, S = wrong integer (candidate: Arrows, Response ≈ occupied pixel count);
  - assumption S fails where an eigenvalue sits near 1/2 (curvature at λ ~ reach, boundaries, multi-scale supports: spiral, exp);
  - ratio of two Hutchinson estimates is biased at one probe; average numerator and denominator over the sub-batch before dividing;
  - θ must not receive the gradient of ρ (otherwise ρ stops being a probe).

### B. Plateau slope

- Definition: F_B(φ) = min_{λ ∈ Λ} E_{x ~ μ}[(∂ log T_θ/∂ log λ)²]. λ̂ = argmin. Readout T(x, λ̂), or Richardson R = T − ½ ∂T/∂ log λ.
- Relation: T* − d = aσ² + o(σ²) gives ½ ∂T*/∂ log λ = T* − d + o(λ²) [D]. So ¼(∂T/∂ log λ)² is the squared exact bias; R has bias o(λ²).
- Model part: sees ∂e/∂ log λ only, e = T_θ − T*. A λ-flat model error is invisible [P].
- Non-degeneracy: as A.
- Per step: one probe, JVP at λ and at λe^δ (shared v). Cheaper than A.
- Failure modes: flat wrong plateaus; ∂/∂ log λ amplifies the model noise across λ.

### C. Cross-law consistency (needs M1)

- Definition: F_C(φ) = E_{x ~ μ} E_{φ' ~ π_ω}[(S_θ(x, λ̂(φ); φ) − S_θ(x, λ̂(φ'); φ'))²].
- Relation: all noise laws estimate the same d; the disagreement lower-bounds the sum of the two errors [P]; errors common to all laws are invisible. Measured sign flip of the β = 8 model error with ν is the kind of error it sees.
- Non-degeneracy: symmetric in (φ, φ'); the minimiser is the law closest to the consensus, not the most accurate one [H]. Use as an auxiliary term only.
- Not checked numerically.

### D. Not a φ-loss: readout inside the training shell

Read tr J_θ at y = x + λρ_0 e, e uniform on the sphere of radius √D, ρ_0 = a low quantile of the radial law of k_φ. In-distribution by construction; exact bias at scale σ²(ρ_0) = λ²(ν − 2 + (D − d)ρ_0²)/(ν + D − d − 2) [D, Student]. Between the clean readout (ρ_0 = 0) and the shell average (1.2). Candidate fix for the Arrows clean-query break. Not checked.

## 5. Proposed training scheme (A + M1)

Per step:
1. φ_b = ω + τξ_b per sample; Z_b ~ k_{φ_b}; FM + L_J loss for θ with condition (t, φ_b).
2. Clean sub-batch x_c, λ_c log-uniform in Λ, φ_c = ω + τξ_c; three JVPs; ρ̄(λ-bin) by running means of numerator and denominator.
3. ω ← ω − η_ω ∇_ω [ρ̄ at the current argmin bin], θ under stop-gradient.
At the end: φ = ω, λ̂ = argmin bin, readout S.
Untested. Open: τ, the bias of the conditioned best response, the cost of fitting a noise-law family.

## 6. Numerical check (no training)

Scripts: jac_stats.py (full 30 × 30 J_θ at clean points, all 504 models of the 24 smooth cells), check.py, toy_spectral.py. Outputs: jac_stats/, check_k13.{txt,json} (Λ = 13 scales λ ≤ 0.81), check_k29.{txt,json} (all 29 scales).

Random variables: x uniform on the 256 trace points; λ_k protocol scale; seed ∈ {0, 1, 2}. Curves over λ_k are means over x. mae_X(λ) = E_x|X(x, λ) − d|, X ∈ {T, S}. e_T(λ) = E_x|T_θ − T*|. "Table" = at_selected_table.json, rule lam1: protocol Full MAE on 1000 test points at the label-selected λ*. Cell value = mean over the 3 seeds.

Gate: tr J from jac_stats vs test_scale_curves common_response[:256], max relative difference 3e-5 (504 models).

6.1 [M] Readout. Geometric mean over 72 models of E_x|·− d|:

| task (d) | T at label-selected λ* | S at λ* | S at d-free λ̂_A | T at d-free λ̂_A |
|---|---|---|---|---|
| uniform (20) | 0.112 | 0.014 | 0.010 | 0.101 |
| crescent (3) | 0.126 | 0.037 | 0.013 | 0.138 |
| gaussian4 (5) | 0.157 | 0.026 | 0.017 | 0.156 |
| spaghetti (1) | 0.072 | 0.025 | 0.019 | 0.106 |
| sphere4 (5) | 0.178 | 0.063 | 0.050 | 0.184 |
| exp (2) | 0.261 | 0.244 | 0.391 | 0.376 |
| spiral (1) | 0.562 | 0.632 | 1.011 | 0.944 |

On the first five tasks #{μ_i : Re μ_i > 1/2} = d at every point at λ̂_A. Spiral: the count is 2 at λ̂_A (the exact T* is ≈ 1.8 there; the label-selected λ* uses the crossing at λ ≈ 0.5–0.8). Exp: the count is off on ≈ 40 % of points. λ̂_A is the same with Λ = all 29 scales.

6.2 [M] ρ vs errors, pooled over (task, cell, seed, λ_k ≤ 0.81), n = 6552, log–log Pearson: with mae_S 0.72, with mae_T 0.62, with e_T 0.36 (Stein–Fisher term of F3: 0.03). Within-task Spearman with mae_S: 0.92–1.00 on uniform, crescent, gaussian4, spaghetti, sphere4; 0.01 exp; −0.65 spiral.

6.3 [M] F_A over the 24 cells (Λ: λ ≤ 0.81).

| task | Spearman(F_A, mae_S at λ̂_A) | Spearman(F_A, table Full MAE) | argmin F_A | best cell by mae_S(λ̂_A); ratio, rank of argmin F_A | best cell by table; ratio, rank |
|---|---|---|---|---|---|
| uniform | 0.93 | 0.60 | b3_n5 | b8_n5; 1.03, 4 | b4_n5; 1.01, 2 |
| crescent | 0.97 | 0.75 | b8_n5 | b8_n5; 1.00, 1 | b4_n3; 1.11, 7 |
| gaussian4 | 0.97 | 0.68 | b4_n5 | b4_n5; 1.00, 1 | b8_n5; 1.36, 3 |
| spaghetti | 0.99 | 0.29 | b2_n10 | b2_n10; 1.00, 1 | b3_n3; 1.45, 15 |
| sphere4 | 0.81 | 0.82 | b4_n5 | b8_n5; 1.07, 2 | b3_n5; 1.11, 3 |
| exp | 0.01 | 0.48 | b2_n10 | b2_n3; 1.22, 20 | b2_n3; 1.24, 7 |
| spiral | 0.80 | −0.39 | b2_n5 | b3_n5; 1.00, 4 | b2_ninf; 1.92, 24 |

Ratio = target(argmin F_A)/target(best cell). Median cell: 1.2–3.3 (mae_S), 1.3–1.9 (table).

6.4 [M] Shape in ν. In all 28 (task, β) rows the minimum of F_A over ν is interior: ν = 5 in 22 rows, ν = 10 in 6. In 26 rows F_A is monotone on both sides of the minimum. Range over cells 1.8–9.5×; seed sd/mean (median over cells) 4–18 %. Example gaussian4, β = 2, F_A × 10³ for ν = 2.5, 3, 5, 10, 30, ∞: 3.36, 2.26, 1.10, 1.33, 1.49, 1.70. β = 2 row, ν chosen by F_A / by the table: uniform 5/5, crescent 5/5, gaussian4 5/5, sphere4 10/5, spaghetti 10/5, exp 10/3, spiral 5/∞.

6.5 [M] F_B: Spearman with the table 0.32–0.83 (spiral −0.50); argmin rank 1 on exp and spaghetti, 3–15 elsewhere; its own readouts (T or R at λ̂_B) are worse than T at λ* on every task. Richardson R does not help on the model curves.

6.6 Reading.
- The plain-trace error at the working λ is first order in eigenvalue errors; S removes it on 5 of 7 tasks without d (3.6–11× lower MAE than T at the label-selected λ).
- F_A ranks noise laws for the S readout (Spearman ≥ 0.8 on 6 tasks) and has an interior minimum in ν on all tasks. It ranks the label-selected protocol MAE only moderately.
- Not shown: that gradient training of ω (M1) reaches this minimum; that single-probe Hutchinson estimates of ρ and S are accurate enough; behaviour at D = 3072.
- Fails on supports that are not one clean plateau at small λ (spiral, exp).
