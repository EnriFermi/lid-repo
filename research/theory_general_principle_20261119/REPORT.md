# What the density-slope criterion actually needs

> **How to read.** This is an agent's report (Fable 5.2, maximum reasoning level), saved verbatim by the main session:
> agents are forbidden to create report files themselves. After the first version the author demanded "a single principle,
> not a gluing via OR", and the agent rebuilt `theorem.tex` around one theorem `thm:unified`. Its text (in Russian in the original)
> is inserted at the beginning of section 2.4. The rest of the text is the first version: the former "theorem 2" (smooth part + indicators)
> is now a corollary of the unified theorem. **The item letters of theorem 1 here are the old ones:** in this text (d) is Gaussian noise,
> (e) is uniform; in `theorem.tex` (`thm:gauge`) now (b) is one condition, (c) is Gaussian, (d) is uniform.
> The main session reran `ex3b`, `ex4`, `ex9`: the numbers matched.

Date: 2026-11-19. Status: theoretical work-up and numerical checks. The manuscript was not changed.
English statements and proofs for insertion into the paper: `theorem.tex` in the folder `notes/theory_general_principle_20261119/`.
All numbers were obtained by the scripts `ex*.py` from this folder (exact quadratures on CPU, no model training).

---

## 0. In brief

**Question.** Our main theorem requires a smooth (C¹) noise kernel. For the uniform ball the method is already proven (Leung, Hosseinzadeh, Loaiza-Ganem, 2025), but the ball does not fall under our theorem. Hence the principle underlying the theorem is not the most general one. What is the general one?

**Answer in five points.**

1. **Exact identity (no conditions on the smoothness of the kernel).** The quantity we read is the exponent with which the "kernel-weighted number of neighbors" of the point x grows:
   `Φ_K(ε) = E_{X∼μ}[ K((x − X)/ε) ] = ε^D · ρ_ε(x)`, and `R_dens(ε) = ε·Φ_K'(ε)/Φ_K(ε)`.
   For the ball `Φ_K(ε) = μ(B(x, ε))`, i.e. simply the fraction of the data in the ball of radius ε.

2. **The mechanism is the same for smooth kernels and for the ball.** It is Euler's identity: for an object homogeneous of degree d with respect to dilations, the logarithmic derivative in scale equals d. The derivative in scale acts along rays from the point x. It can be taken on the kernel or on the data.
   - On the kernel (our proof): a smooth kernel is needed; from the data only weak convergence is needed.
   - On the data (the proof of Leung et al. for the ball): the kernel needs no smoothness; the data need a density continuous at the point, on a smooth manifold.
   
   The ball has no "other mechanism": one derivative shared by the two, and it is carried by whichever of the two factors is smooth.

3. **New theorems (fully proven, section 2.4).**
   - *Theorem 1.* If the kernel depends only on one "generalized norm" (gauge) g (ball, cube, ellipsoid, Gaussian with any covariance, Laplace, Student, triangular kernel), then from the data only the one-dimensional function `m_g(r) = P_{X∼μ}(g(x − X) ≤ r)`, the "number of neighbors in a g-ball", is needed.
     - For kernels without jumps it suffices that `m_g` be *regularly varying* of index d (`m_g(a·r)/m_g(r) → a^d`).
     - **For Gaussian noise this condition is necessary and sufficient** (via Karamata's Tauberian theorem). In particular, the exact FLIPD limit exists and equals d if and only if the ball mass `μ(B(x, r))` is regularly varying of index d.
     - For kernels with a jump (ball, cube) a stronger *thin-shell condition* is needed: the mass of the shell between radii r and r·(1+h) equals `d·h·m_g(r)` to first order, uniformly. For the uniform kernel this condition is necessary and sufficient.
   - *Theorem 2.* For an arbitrary kernel of the form "a part continuous along rays (kinks allowed) plus a sum of indicators of sets (jumps)", three conditions suffice. The first is (A1′): all tangent measures at the point x are homogeneous of degree d. This is weaker than our (A1): it allows a slowly varying factor and a slow drift of the shape. The second is the usual control of tails. The third is the thin-shell condition, only for the jumps. Our theorem (the part about the density) and the whole class K, including local non-additive channels, are obtained as a special case.
   - *Theorem 3.* (A1′) is necessary: the criterion converges to d for all smooth compactly supported kernels if and only if (A1′) holds.
   - *Lemma 4 and corollary 5.* On a C¹ manifold with a density continuous at the point x (and also at a boundary point, at a corner, at an intersection point of finitely many pieces of the same dimension), the thin-shell condition holds for any bounded convex body containing the origin in its interior. This covers and strengthens the theorem of Leung et al. for the ball: they have a smooth manifold and a ball, here C¹ and any convex body.

4. **The generalization "(A1) + kernel jump ⇒ convergence" is false.**
   - Counterexample 1: data on a line with bounded density `1 + ½·cos(1/t)` (discontinuous only at the query point). (A1) holds with a flat tangent measure. The Gaussian, Laplace, logistic criteria converge to 1, while the criterion for the ball oscillates forever between 0.5 and 1.5.
   - Counterexample 2: a differentiable but not C¹ curve with constant density with respect to arc length. The ball criterion oscillates in [0.822, 1.163].

5. **For the Response and the correction** the decomposition `R_dens = Response + correction` holds for any kernel: it is the continuity equation of the noising path. When the kernel has a jump, the Response is determined only by the data on the jump surface. For the ball at an interior point Response → d (proven under additional regularity). At the boundary of a segment Response → 1/2 and correction → 1/2; for the Gaussian 1 − 2/π and 2/π.

**What is proven and what is not.** Proven: theorems 1, 2, 3, lemma 4, corollaries 5, 6, proposition 7. The necessity in theorem 1 for the Gaussian relies on the classical Karamata Tauberian theorem (cited, not re-proven). Not proven:
- the case of kernels with an unbounded radial derivative at the edge of the support;
- thin shells for jump sets to which rays are tangent;
- the limit of the Jacobian of the posterior mean for kernels with a jump on curved data.

Details in section 5.

**Discrepancy with the journal.** Facts (a), (b), (c) from the entries of 2026-11-01 and 2026-11-08 are confirmed, (b) is strengthened. But two ranges in the entry of 2026-11-01 are understated: for the anisotropic Gaussian (σ₂ = 0.3) the criterion oscillates in [0.573, 1.855], not 0.58–1.34; for the product of logistics in [0.968, 1.033], not 0.987–1.008. Checked by two independent methods (section 7).

---

## 1. Notation

- `μ` — the law (probability measure) of the data in `R^D`; `X` — a random point with law `μ`. `D` — the dimension of the space.
- `x` — the query point, lies in the support of `μ`. `d ≥ 0` — the number the criterion must output.
- `B(x, r)` — the closed ball. `m(r) = μ(B(x, r)) = P_{X∼μ}(|X − x| ≤ r)` — the **ball mass**: the fraction of the data at distance at most r from x. For a sample of n points, `n·m(r)` is the expected number of neighbors of x within radius r.
- Noise: `Y_ε = X + ε·Z`, `Z` is independent of `X` and has density `K`; `ε > 0` is the noise scale. `ρ_ε(y)` is the density of `Y_ε`.
- **Density-slope criterion:** `R_dens(ε) = D + ε·∂/∂ε log ρ_ε(x)`.
- **Kernel-weighted mass:** `Φ_K(ε) = E_{X∼μ}[K((x − X)/ε)]`. For a normalized kernel `Φ_K(ε) = ε^D·ρ_ε(x)`.
- **Secant criterion** with step h ≠ 0 in the logarithm of the scale: `R_dens(ε; h) = D + [log ρ_{ε·e^h}(x) − log ρ_ε(x)]/h`. This is the slope of the straight line through two points of the graph "log ρ versus log ε". The usual criterion is the limit as h → 0.
- **Radial derivative of the kernel:** `ΛK(z) = −z·∇K(z)`, i.e. `−d/da K(a·z)` at `a = 1`. For a fixed data point u: `ε·∂/∂ε K((x − u)/ε) = ΛK((x − u)/ε)`.
- **Magnified measure normalized by the ball:** `ν̄_ε(A) = μ(x + ε·A)/m(ε)`. These are the data under magnification by the factor 1/ε around x; the mass of the unit ball equals 1. In the paper the normalization is different: `ε^{−d}`. Reflected measure: `ν̌(A) = ν(−A)`.
- A measure `ν` is **homogeneous of degree d** if `ν(a·A) = a^d·ν(A)` for a > 0.
- **Tangent measures** at x: all limits of `ν̄_ε` along subsequences ε → 0 (convergence on continuous functions with bounded support).
- **Generalized norm** (in `theorem.tex`: gauge): a continuous `g: R^D → [0, ∞)` with `g(a·z) = a·g(z)` for a > 0 and `g(z) > 0` for z ≠ 0. Examples: the Euclidean norm; `max_i |z_i|` (the "ball" is a cube); `√(zᵀΣ⁻¹z)` (the "ball" is an ellipsoid); the Minkowski functional of a bounded convex body with the origin in its interior (not necessarily symmetric). `m_g(r) = P_{X∼μ}(g(x − X) ≤ r)`.
- A function `f` is **regularly varying of index d** at zero (`f ∈ RV_d`) if `f(a·r)/f(r) → a^d` as r → 0 for each a > 0. Examples: `r^d`; `r^d·log(1/r)`; `r^d/log(1/r)`. Non-example: `r·(1 + ¼·sin(log r))`.
- **Thin-shell condition** for g with index d: `[m_g(r·e^h) − m_g(r)] / (h·m_g(r)) → d` as `(r, h) → (0, 0)` jointly. In words: the shell between "radii" r and r·(1+h) contains the fraction `d·h` of the mass of the g-ball, to first order in h and uniformly in small r. If `m_g` is differentiable, this is the same as `r·m_g'(r)/m_g(r) → d`.
- "The criterion converges to d" in the theorems means: `lim_{h₀→0} limsup_{ε→0} sup_{0<|h|≤h₀} |R_dens(ε; h) − d| = 0`. This implies `R_dens(ε) → d` over all ε where the derivative exists, and convergence of the secant criterion for any fixed h. For smooth kernels this is exactly the statement of our theorem.

An example to fix the meaning. The data are uniform on a line in the plane (D = 2, d = 1), with linear density p; the kernel is the uniform disc of radius 1. Then `m(r) = 2·p·r`, `ρ_ε(x) = m(ε)/(π·ε²) = 2p/(π·ε)`, `R_dens = 2 − 1 = 1`.

---

## 2. Question 1. What is needed from the distribution at the deep level

### 2.1. Where exactly our proof breaks for the uniform ball

Our proof for additive noise (`app:tangent-proof`, `app:transfer`) consists of three steps.

**Step A. Exact formula.** We differentiate the convolution in ε under the integral sign, at a fixed data point u: `ε·∂/∂ε [ε^{−D} K((x − u)/ε)] = ε^{−D}·[−D·K(z) − z·∇K(z)]`, `z = (x − u)/ε`. Hence `eq:exact-blowup-density`: `R_dens(ε) = ∫ (−z·∇K) dν̌_ε / ∫ K dν̌_ε`. The interchange is justified by the dominating function from the definition of the class K.

**Step B. Passage to the limit.** Both integrands are continuous and bounded by the weight `W_K`; the magnified measures converge weakly (A1), the tails are small (A2).

**Step C. Euler's identity** (`lem:euler`): for a measure homogeneous of degree d, `∫ (−z·∇K) dν = d·∫ K dν`.

For the ball `K = c·1{|z| < 1}`:

- **Step A breaks.** For fixed u the function `ε ↦ 1{|x − u| < ε}` has zero derivative everywhere except at ε = |x − u|, where there is no derivative. The pointwise "gradient" of the kernel is zero almost everywhere, and the formula would give numerator 0, i.e. `R_dens = 0`. This is false. The true derivative of `Φ_K(ε) = μ(B(x, ε))` is accumulated entirely on the points u on the sphere |x − u| = ε, exactly where there is no pointwise derivative. There is no dominating function: the difference quotient equals `(1/h)·1{ε ≤ |x − u| < ε·e^h}`. In the sense of distributions (generalized functions), `−z·∇K` for the ball is not a function but a surface measure on the unit sphere.
- **Step B breaks irreparably.** The numerator turns into the "mass of the magnified measure on the unit sphere per unit thickness". This quantity is not continuous with respect to weak convergence: weak convergence says nothing about the mass of infinitely thin shells. No condition on the kernel can fix this; an additional condition on the data beyond (A1) is needed. Section 2.6 shows that without it the claim is false.
- **Step C does not break.** For a homogeneous measure `ν(B(0, r)) = c·r^d`, the derivative in log r equals `d·c·r^d`. Euler's identity on the limit measure holds for any kernel of bounded variation along rays (jumps allowed). Check for the disc, d = 2: area `π·r²`, circumference `2π·r`, `r·(2π·r)/(π·r²) = 2`.

The weight `W_K` with `|∇K|` and condition (A3) make no sense for the ball, but this is a consequence, not the cause.

### 2.2. How Leung et al. get around this

Their proof for the ball (appendix A.2; I read the source TeX from arXiv):

1. `ρ_ε(x) = c_D·ε^{−D}·μ(B(x, ε))`, so `R_dens(ε) = r·m'(r)/m(r)` at r = ε. The kernel is not differentiated at all. The derivative in scale falls on the data: it is the derivative of the mass of a growing region.
2. In a chart of the manifold the ball mass equals `∫_{V_δ} p·√g dy`, where `V_δ` is the set of chart points at distance less than `e^δ` from x. The derivative in δ is the mass of a thin shell divided by its thickness.
3. **What controls the boundary term:** the density p with respect to volume on the manifold is **continuous at the point x**. Therefore the mass of a thin shell is squeezed between `(p(x) − η)` and `(p(x) + η)` multiplied by the *volume* of the shell. The problem is reduced to the derivative of the volume of the region `V_δ`.
4. **What replaces ∇K:** the Leibniz rule for an integral over a moving region and Stokes' theorem. The derivative of the volume equals the flux of the boundary velocity field `∇G/|∇G|²` (G is the logarithm of the distance to x in the chart) through the boundary, and the flux equals the integral of the divergence over `V_δ`. At the point x the divergence equals d: to first order the field coincides with the radial field `y`, and `div y = d`.

That is, they have the same Euler identity, in "divergence" form and on the data side: the surface of a small ball in a d-dimensional manifold, multiplied by the radius, equals d volumes. The price: (i) a density with respect to d-dimensional volume, continuous at x; (ii) a smooth manifold. They use second derivatives of the chart; below it is shown that C¹ suffices.

Two remarks on their text.
- The existence of the derivative `∂/∂δ` when the density is continuous at only one point is not discussed by them. Strictly, their estimate squeezes the upper and lower derivatives. The formulation via a joint limit removes this issue.
- In the conclusion they conjecture that the result generalizes (under suitable regularity) to noises with a decomposition of the form `K^{(D)}_ε = const·ε^{d−D}·K^{(d)}_ε`. Such a decomposition holds for any scale family of kernels, so the conjecture is effectively "for any noise". Answer: for regular data yes (corollary 5), in general no (section 2.6).

### 2.3. The general principle

**Principle 1. The criterion is the local slope, on a log-log scale, of the weighted number of neighbors.** `log ρ_ε(x) = −D·log ε + log Φ_K(ε)`, so `R_dens(ε) = d log Φ_K / d log ε`. Holds for any kernel.

**Principle 2. Three levels of "power-law behavior" are strictly distinct.**

| Level | What is required | What it suffices for |
|---|---|---|
| 0. Numerical dimension | `log m(r)/log r → d` | nothing: the paper's counterexample |
| 1. Secant slope | `Φ_K(a·ε)/Φ_K(ε) → a^d` (regular variation) | the secant criterion at any fixed step; kernel smoothness is not needed, the ball also works |
| 2. Tangent slope | the same plus the right to pass from the secant to the tangent | the criterion from the paper |

Level 1 follows from the invariance of the magnified picture under further magnification (homogeneity of the tangent measures); from the kernel only continuity almost everywhere is needed. For practice: LIDL estimates the slope by regression over several scales, i.e. with a secant criterion; it does not need level 2.

**Principle 3. The passage from level 1 to level 2 requires one derivative along the direction of dilation, and it can be distributed between the kernel and the data.**
- The kernel is absolutely continuous along rays (C¹, Lipschitz, with kinks): the kernel carries the derivative; from the data weak convergence suffices. This is our theorem.
- A kernel with a jump across rays (ball, cube): the data carry the derivative. What is needed is regularity of the radial distribution of the data at scales much smaller than ε near the jump surface: the thin-shell condition. This is the theorem of Leung et al.
- Intermediate cases: the more singular the radial derivative of the kernel, the more is required from the data (example 3 of section 2.6).

**Principle 4. What exactly the kernel sees.** A radial kernel sees only the ball masses `m(r)`. A kernel of a gauge g sees only `m_g(r)`. An arbitrary kernel sees the whole magnified measure. Hence the different conditions on the data for different kernels. Hence also the spiral example: `m(r) = r` exactly, so radial kernels give 1, while non-radial ones oscillate.

**Radial monotone kernels are mixtures of balls.** `k(s) = ∫ 1{s < τ} (−dk)(τ)`, so the criterion of such a kernel is a weighted average of ball criteria over radii:
`R^K(ε) = ∫ S(ε·τ) w_ε(dτ)`, where `S(r) = r·m'(r)/m(r)`, with weight `w_ε(dτ) ∝ m(ε·τ)·(−dk)(τ)`.
The ball is the "atom"; the other kernels average it.
- Check (`ex9`, data from the paper's counterexample, ε = 10⁻³): direct computation of the Gaussian criterion 1.232531, weighted average of ball criteria 1.232531; the ball criterion itself at radius ε equals 1.330.
- For the Gaussian and d-dimensional data the weight is the chi distribution with d + 2 degrees of freedom: the Gaussian criterion at noise level ε probes radii around `ε·√(d+1)`.
- Median and 5–95% quantiles of τ: d = 1: 1.54 (0.59–2.80); d = 10: 3.37 (2.29–4.59); d = 100: 10.07 (8.93–11.25). The window narrows as `d^{−1/2}`: in high dimension the Gaussian averages almost as little as the ball.

### 2.4. New statements and proofs

Correspondence with `theorem.tex`: theorem 1 = `thm:gauge`; theorem 2 = `thm:general-kernel`; theorem 3 = `thm:necessity`; lemma 4 = `prop:polar`; corollary 5 = `cor:uniform`; corollary 6 = `cor:channel`; proposition 7 = `prop:uniform-response`.

#### Unified theorem (one condition for all kernels; in `theorem.tex` the label is `thm:unified`)

Let (A1′) hold at the point x with index d. Let the kernel K ≥ 0 be locally bounded and
- (V1) continuous almost everywhere with respect to each reflected tangent measure (the kernel is continuous where the data lie);
- (V2) tails: `lim_{R→∞} limsup_{ε→0} ∫_{|z|>R} K dν̌̄_ε = 0`;
- (V3) the kernel sees the data: `liminf_{ε→0} Φ_K(ε)/m(ε) > 0`.

Denote `A_ε(h) = [Φ_K(ε·e^h) − Φ_K(ε)]/(h·m(ε))`. This is the difference quotient of the weighted number of neighbors in the logarithm of the scale. It can be written in two ways: as the integral of the difference quotient of the kernel `[K(e^{−h}z) − K(z)]/h` over the magnified data, or as the integral of the kernel over the difference quotient of the dilated data. Dilating the kernel is the same as contracting the data.

- (a) `Φ_K` is regularly varying of index d, and the secant criterion `R_dens(ε; h)` converges to d for any fixed h ≠ 0. Kernel smoothness is not used; the uniform ball is included on a par with the Gaussian.
- (b) The criterion converges to d if and only if
  `lim_{h₀→0} limsup_{ε→0} sup_{0<|h|,|h'|≤h₀} |A_ε(h) − A_ε(h')| = 0`,
  i.e. when the limits "differentiation step h → 0" and "noise ε → 0" can be interchanged.

Proof. Let `C_ε = Φ_K(ε)/m(ε)`; by (V2), (V3) and the doubling condition, `c ≤ C_ε ≤ C` for small ε.

(a) Take ε_n → 0 and a subsequence with `ν̄_{ε_n} → ν`. By (V1), (V2) `C_{ε_n} → ∫K dν̌ ≥ c`. By the lemma on (A1′) `ν̄_{ε_n·e^h} → ν` and `m(ε_n·e^h)/m(ε_n) → e^{dh}`. Hence `Φ_K(ε_n·e^h)/Φ_K(ε_n) → e^{dh}`. Every sequence has such a subsequence.

(b) By definition `Φ_K(ε·e^h)/Φ_K(ε) = 1 + h·A_ε(h)/C_ε`, so `R_dens(ε; h) = (1/h)·log(1 + h·A_ε(h)/C_ε)`. By (a), for fixed h: `A_ε(h)/C_ε → (e^{dh} − 1)/h`.
- If the condition holds, then for small h₀ and all 0 < |h| ≤ h₀: `|A_ε(h)/C_ε − d| ≤ |A_ε(h) − A_ε(h₀)|/c + |A_ε(h₀)/C_ε − (e^{dh₀} − 1)/h₀| + |(e^{dh₀} − 1)/h₀ − d|`. All three terms are small, whence `R_dens(ε; h) = d + o(1) + O(h₀)`.
- Conversely, from the convergence of the criterion, `A_ε(h)/C_ε = (e^{h·R_dens(ε;h)} − 1)/h = d + o(1) + O(h₀)` uniformly in h. ∎

How condition (b) is checked. These are not cases of the theorem but ways of checking it; the condition is linear in K.
- The kernel is absolutely continuous along rays with an almost everywhere continuous radial derivative: the condition holds for any data with (A1′). The kernel carries the derivative.
- The kernel is uniform on a set E: the condition is exactly the thin-shell condition around the boundary of E. The data carry the derivative. On a C¹ manifold with a density continuous at the point, it holds for any convex body with the origin in its interior (lemma 4).
- The former theorem 2 ("smooth part + sum of indicators") is now a corollary of these two checks and linearity.

A formula showing that the ball is not an exception but the simplest case: `Φ_K(ε) = ∫₀^∞ μ(x − ε·{K > c}) dc`. Any kernel is a family of sets (its level sets); for the uniform kernel they all coincide.

#### Lemma 0 (exact identity)

For any kernel K ≥ 0, ε > 0, h ≠ 0: `R_dens(ε; h) = [log Φ_K(ε·e^h) − log Φ_K(ε)]/h`, and `R_dens(ε) = ε·Φ_K'(ε)/Φ_K(ε)` wherever the derivative exists. Proof: `ρ_ε(x) = const·ε^{−D}·Φ_K(ε)`.

#### Two elementary estimates

Let m be nondecreasing, `m ≤ 1`, `m ∈ RV_d`. Then:
- (i) the convergence `m(a·r)/m(r) → a^d` is uniform in a on intervals `[a₁, a₂] ⊂ (0, ∞)`;
- (ii) for any δ > 0 there are `C_δ`, `r_δ` with `m(a·r) ≤ C_δ·a^{d+δ}·m(r)` for a ≥ 1, r ≤ r_δ.

Proof of (ii): choose `r_δ` such that `m(2r) ≤ 2^{d+δ}·m(r)` for r ≤ r_δ. Iterating, `m(a·r) ≤ (2a)^{d+δ}·m(r)` for `a·r ≤ r_δ`. For `a·r > r_δ` the same estimate with `a' = r_δ/r` gives `m(r) ≥ (2r_δ/r)^{−d−δ}·m(r_δ)`, whence `m(a·r) ≤ 1 ≤ (2a)^{d+δ}·m(r)/m(r_δ)`.

#### Theorem 1 (the kernel depends on one gauge)

Let g be a gauge, `K(z) = k(g(z)) ≥ 0`, `k = k_a + k_j` bounded, where
- (i) `k_a` is continuous on `[0, ∞)` and absolutely continuous on intervals in `(0, ∞)`; `λ_a(t) = −t·k_a'(t)` is bounded and continuous outside a closed set of zero length (kinks allowed), `λ_a(t) → 0` as t → 0; `|k_a(t)| + |λ_a(t)| ≤ C·(1 + t)^{−β}`, `β > d`;
- (ii) `k_j` is right-continuous, of bounded variation, and zero outside a bounded interval (any steps).

Set `C_k = d·∫₀^∞ k(t)·t^{d−1} dt` for d > 0, `C_k = k(0)` for d = 0; let `C_k > 0`. Then:
- (a) if `m_g ∈ RV_d`, then `Φ_K(ε) = m_g(ε)·(C_k + o(1))`, and the secant criterion converges to d for any fixed h ≠ 0;
- (b) if `m_g ∈ RV_d` and there are no jumps (`k_j = 0`), the criterion converges to d;
- (c) if the thin-shell condition with index d holds for g, the criterion converges to d for any `k_j` from (ii);
- (d) **Gaussian noise, equivalence:** for `K(z) ∝ exp(−½·zᵀΣ⁻¹z)`, `g(z) = |Σ^{−1/2}z|`: `R_dens(ε) → d` if and only if `m_g ∈ RV_d`. For the isotropic Gaussian: if and only if `μ(B(x, r))` is regularly varying of index d;
- (e) **uniform noise, equivalence:** for `K = 1{g < 1}` the criterion converges to d if and only if the thin-shell condition holds.

**Proof.**

*Step 1: the rescaled law of the "radius".* Let `M_ε` be the measure on `[0, ∞)` with `M_ε([0, t]) = m_g(ε·t)/m_g(ε)`. Then `∫ f(g(x − u)/ε) μ(du) = m_g(ε)·∫ f dM_ε`. If `m_g ∈ RV_d`, then `M_ε([0, t]) → t^d`, hence `M_ε → M₀`, where `M₀(dt) = d·t^{d−1} dt` for d > 0 and `M₀ = δ₀` for d = 0. Therefore `∫ f dM_ε → ∫ f dM₀` for bounded f with bounded support whose set of discontinuities has zero `M₀`-measure. Tails: by estimate (ii) with `δ < β − d`, over dyadic shells, for R ≥ 1 and ε ≤ r_δ
`∫_{(R,∞)} (1 + t)^{−β} M_ε(dt) ≤ Σ_{j≥0} (2^j·R)^{−β}·M_ε([0, 2^{j+1}·R]) ≤ C_δ·2^{d+δ}·R^{d+δ−β}·Σ_j 2^{j(d+δ−β)} → 0` as R → ∞ uniformly in ε. Hence the convergence also holds for `f = k_a`, `f = λ_a`.

*Step 2: the absolutely continuous part.* Let `Φ_a = Φ_{k_a∘g}`, `Ψ_a(ε) = ∫ λ_a(g(x − u)/ε) μ(du)`. By step 1: `Φ_a(ε)/m_g(ε) → C_a := ∫ k_a dM₀`, `Ψ_a(ε)/m_g(ε) → ∫ λ_a dM₀`. For d > 0, integrating by parts:
`∫ λ_a dM₀ = d·∫₀^∞ (−t·k_a'(t))·t^{d−1} dt = d·[−k_a(t)·t^d]₀^∞ + d·d·∫₀^∞ k_a(t)·t^{d−1} dt = d·C_a`
(the boundary terms vanish: `k_a` is bounded, `k_a(t) = O(t^{−β})`, β > d). This is the one-dimensional Euler identity. For d = 0: `∫ λ_a dM₀ = λ_a(0+) = 0`.
Further, for r > 0: `k_a(r·e^{−h}/ε) − k_a(r/ε) = ∫₀^h λ_a(r·e^{−s}/ε) ds`; for r = 0 both sides are zero. Integrating over `μ` (Fubini; λ_a is bounded): `Φ_a(ε·e^h) − Φ_a(ε) = ∫₀^h Ψ_a(ε·e^s) ds`. Since `Ψ_a(ε·e^s) = m_g(ε·e^s)·(d·C_a + o(1))` and `m_g(ε·e^s)/m_g(ε) → e^{ds}` uniformly in |s| ≤ 1:
`[Φ_a(ε·e^h) − Φ_a(ε)]/h = m_g(ε)·[d·C_a + O(h) + o(1)]`,
where `|O(h)| ≤ const·|h|`, and `o(1) → 0` as ε → 0 uniformly in 0 < |h| ≤ 1.

*Step 3: the jump part.* Let `κ = −dk_j` be a finite signed measure on `(0, τ*]`, `k_j(t) = κ((t, ∞))`. Then
`Φ_j(ε) := Φ_{k_j∘g}(ε) = ∫ κ((g(x − u)/ε, ∞)) μ(du) = ∫ m_g°(ε·τ) κ(dτ)`, `m_g°(r) = P_{X∼μ}(g(x − X) < r)`.
This is the formula "the kernel is a mixture of g-balls". If `m_g ∈ RV_d`, then `m_g°(ε·τ)/m_g(ε) → τ^d` and is bounded for τ ≤ τ*, therefore `Φ_j(ε)/m_g(ε) → C_j := ∫ τ^d κ(dτ) = d·∫₀^∞ k_j(t)·t^{d−1} dt`. Under the thin-shell condition `m_g` is continuous near zero, `m_g° = m_g`, and `m_g(ε·τ·e^h) − m_g(ε·τ) = h·m_g(ε·τ)·(d + θ)`, `sup_{τ≤τ*} |θ| → 0` as (ε, h) → (0, 0). Integrating against κ with `m_g(ε·τ) ≤ C·m_g(ε)`:
`[Φ_j(ε·e^h) − Φ_j(ε)]/h = d·Φ_j(ε) + m_g(ε)·o(1)`.

*Step 4: conclusions.* (a): `Φ_K/m_g → C_a + C_j = C_k > 0` and `m_g ∈ RV_d`. (b), (c): add steps 2 and 3 and divide by `Φ_K(ε) = m_g(ε)·(C_k + o(1))`:
`[Φ_K(ε·e^h) − Φ_K(ε)]/(h·Φ_K(ε)) = d + O(h) + o(1)`, `R_dens(ε; h) = (1/h)·log(1 + h·[d + O(h) + o(1)]) = d + O(h) + o(1)`.
(e): lemma 0 with `Φ_K = m_g°`.

*Step 5: necessity for the Gaussian.* Let `M(q) = m_g(√q)` be the distribution function on `[0, ∞)`, with Laplace–Stieltjes transform `ω(s) = ∫ e^{−s·q} dM(q) = E_{X∼μ}[exp(−s·g(x − X)²)]`. Then `Φ_K(ε) = ω(1/(2ε²))`, `R_dens(ε) = −2s·ω'(s)/ω(s)` at `s = 1/(2ε²)`. If `R_dens(ε) → d`, then `−s·ω'(s)/ω(s) → d/2`; integrating over `[s, a·s]`: `ω(a·s)/ω(s) → a^{−d/2}` as s → ∞. Karamata's Tauberian theorem for Laplace–Stieltjes transforms of measures (Feller, vol. 2, ch. XIII, §5, Theorems 1 and 3; Bingham–Goldie–Teugels, Theorem 1.7.1) gives `M(t·q)/M(t) → q^{d/2}` as t → 0, i.e. `m_g ∈ RV_d`. Sufficiency is item (b) with `k_a(t) = exp(−t²/2)`. ∎

**Numerical example for (d).** `m(r) ≈ r/log(1/r)` is regularly varying of index 1, although `m(r)/r → 0`. The Gaussian criterion converges to 1 at the rate `1/log(1/ε)`: 1.205 at ε = 10⁻², 1.053 at 10⁻⁸, 1.0068 at 10⁻⁶⁴ (`ex5`).

**Remark (regular variation is not necessary for every radial kernel).** Item (d) uses the fact that the Mellin transform of the Gaussian profile has no zeros. For the measure from the paper's counterexample, `m(r) = (4/5)·r·[1 + ¼(cos log r + sin log r)]` is not regularly varying, but `e^π·m(r) + m(e^π·r) = (8/5)·e^π·r`. Therefore the two-step radial kernel `K = e^π·1{|z| < 1} + 1{|z| < e^π}` gives `R_dens ≡ 1` for `ε < e^{−π}`, although the criterion of every single ball and of every Gaussian oscillates. For a fixed kernel the exact criterion is lemma 0; conditions on the ball mass alone are necessary only under a Wiener-type condition on the kernel.

#### Definition (A1′) and lemma

**(A1′)** holds at x with index d if
- (1) `limsup_{r→0} m(2r)/m(r) < ∞` (doubling the radius increases the number of neighbors by at most a bounded factor);
- (2) every tangent measure is homogeneous of degree d.

Condition (1) ensures the existence of limits along subsequences. Our (A1) implies (A1′). Convergence of `ν̄_ε` to any limit also implies (A1′): homogeneity of the limit is obtained automatically, by the same argument as in the paper after `eq:blowup`, with `m(ε)` instead of `ε^d`.

**Lemma.** Under (A1′): `m ∈ RV_d`; every tangent measure ν satisfies `ν(B(0, r)) = r^d`; and `ν̄_{a·ε} − ν̄_ε → 0` for each a > 0. In words: the magnified picture, normalized to unit mass in the unit ball, in the limit stops changing under a further magnification by a fixed factor. It need not converge to a single limit.

Proof. Let `ν̄_{ε_n} → ν`. Since `ν̄_ε(B(0,1)) = 1` and the mass of the open unit ball is at most 1, we get `ν(B(0,1)) ≥ 1 ≥ ν({|z| < 1})`. For d > 0 homogeneity makes `r ↦ ν(B(0, r))` continuous, spheres have zero ν-measure, and `ν(B(0,1)) = 1`. For d = 0 homogeneity gives `ν = c·δ₀`, and c = 1. Hence `m(a·ε_n)/m(ε_n) = ν̄_{ε_n}(B(0, a)) → a^d`; every sequence has such a subsequence, therefore `m ∈ RV_d`. For continuous φ with bounded support: `∫ φ dν̄_{a·ε} = [m(ε)/m(a·ε)]·∫ φ(z/a) ν̄_ε(dz)`, and `∫ φ(z/a) ν(dz) = a^d·∫ φ dν`; hence `ν̄_{a·ε_n} → ν`. ∎

**Remark on "floating dimension".** If one keeps only doubling and the property `ν̄_{a·ε} − ν̄_ε → 0`, every tangent measure is homogeneous, but the degree may depend on the subsequence. Example: `ε·m'(ε)/m(ε) = 3/2 + ½·sin(log log(1/ε))`. Then, by the same argument, for all smooth kernels `R_dens(ε) − log₂[m(2ε)/m(ε)] → 0`: all kernels show one and the same "current dimension", which has no limit. (A1′) is the case of a single degree.

#### Theorem 2 (general kernels: kinks and jumps)

Let (A1′) hold at x with exponent d. Let `K = K_a + Σ_{i=1}^n c_i·1_{E_i} ≥ 0`, `c_i` real, and
- **(K1)** `K_a` is locally bounded and absolutely continuous along each ray: for z ≠ 0 the function `s ↦ K_a(e^{−s}·z)` is absolutely continuous on compact intervals, with derivative `ΛK_a(e^{−s}·z)` for almost all s, where `ΛK_a` is locally bounded, `ΛK_a(0) = 0` (for a smooth kernel `ΛK_a = −z·∇K_a`). `K_a` and `ΛK_a` are continuous almost everywhere with respect to every reflected tangent measure;
- **(K2)** tails: `lim_{R→∞} limsup_{ε→0} ∫_{|z|>R} (|K_a| + |ΛK_a|) dν̌̄_ε = 0`;
- **(K3)** each `E_i` is bounded, and `M_i(ε) = μ(x − ε·E_i)` satisfies the thin-shell condition: `{[M_i(ε·e^h) − M_i(ε)]/h − d·M_i(ε)} / m(ε) → 0` as (ε, h) → (0, 0);
- **(K4)** the kernel sees the data: `liminf_{ε→0} Φ_K(ε)/m(ε) > 0`.

Then the additive-noise criterion with kernel K converges to d; in particular `R_dens(ε) → d` over all ε at which the derivative exists.

If one assumes only (A1′), (K4), local boundedness of K, continuity of K almost everywhere with respect to the tangent measures, and (K2) for `|K|`, then the secant criterion converges to d for every fixed h ≠ 0. Neither differentiability nor thin shells are needed for this.

**Proof.** Let `Φ_a = Φ_{K_a}`, `Ψ_a(ε) = ∫ ΛK_a((x − u)/ε) μ(du) = m(ε)·∫ ΛK_a dν̌̄_ε`.

*Step 1: Euler identity on a homogeneous measure.* Let ν be a tangent measure. From (K2) and local boundedness, `∫ (|K_a| + |ΛK_a|) dν̌ < ∞`. For h > 0 homogeneity gives `∫ K_a(e^{−h}·z) ν̌(dz) = e^{dh}·∫ K_a dν̌`. By (K1) and Fubini
`∫ [K_a(e^{−h}·z) − K_a(z)] ν̌(dz) = ∫₀^h ∫ ΛK_a(e^{−s}·z) ν̌(dz) ds = ∫₀^h e^{ds} ds · ∫ ΛK_a dν̌`.
Comparing: `∫ ΛK_a dν̌ = d·∫ K_a dν̌`. Smoothness of the kernel is not used, only absolute continuity along rays.

*Step 2: passing to the limit.* We claim: `[Ψ_a(ε) − d·Φ_a(ε)]/m(ε) → 0`. Otherwise there are η > 0 and ε_n → 0 with `|∫ (ΛK_a − d·K_a) dν̌̄_{ε_n}| ≥ η`. Pass to a subsequence with `ν̄_{ε_n} → ν`. Truncate at radius R with a continuous cutoff: the integral of a bounded function with bounded support that is continuous ν̌-almost everywhere converges; the tails are small by (K2). The integral tends to `∫ (ΛK_a − d·K_a) dν̌ = 0`: a contradiction. Likewise `Φ_a/m` and `Ψ_a/m` are bounded for small ε.

*Step 3: finite differences.* For u ≠ x: `K_a((x − u)/(ε·e^h)) − K_a((x − u)/ε) = ∫₀^h ΛK_a((x − u)/(ε·e^s)) ds`; for u = x both sides are zero. By Fubini `Φ_a(ε·e^h) − Φ_a(ε) = ∫₀^h Ψ_a(ε·e^s) ds`. By Step 2 and `m(ε·e^s) ≤ C·m(ε)` for |s| ≤ 1: `Ψ_a(ε·e^s) = d·Φ_a(ε·e^s) + m(ε)·o(1)`, `|Φ_a(ε·e^s) − Φ_a(ε)| ≤ C·|s|·m(ε)`. Therefore `[Φ_a(ε·e^h) − Φ_a(ε)]/h = d·Φ_a(ε) + m(ε)·[O(h) + o(1)]`.

*Step 4.* `Φ_K = Φ_a + Σ c_i·M_i`. Adding (K3): `[Φ_K(ε·e^h) − Φ_K(ε)]/h = d·Φ_K(ε) + m(ε)·[O(h) + o(1)]`. Divide by `Φ_K(ε) ≥ c·m(ε)` (by (K4)) and take logarithms, as in Theorem 1.

*The secant statement.* Let ε_n → 0, and take a subsequence with `ν̄_{ε_n} → ν`. By the lemma `ν̄_{ε_n·e^h} → ν`, `m(ε_n·e^h)/m(ε_n) → e^{dh}`. Then `Φ_K(ε_n·e^h)/Φ_K(ε_n) = [m(ε_n·e^h)/m(ε_n)]·[∫ K dν̌̄_{ε_n·e^h} / ∫ K dν̌̄_{ε_n}] → e^{dh}`: both integrals tend to `∫ K dν̌ > 0`. ∎

**What Theorem 2 contains.**
1. *The part of our main theorem concerning the density.* If K is C¹ and (A2) holds, take n = 0: (K1) holds with `ΛK = −z·∇K`; (K2) follows from `eq:UI`, since `K + |z·∇K| ≤ W_K`; (K4) is `∫ K dν̌_x > 0`. Of the four terms of the weight `W_K`, two are needed; the other two serve the reconstruction.
2. *Kinks.* Laplace (`e^{−|z|}`, `e^{−Σ|z_i|}`), triangular, Epanechnikov, and any Lipschitz kernel whose radial derivative is discontinuous only on a set of zero tangent measure (for d > 0 any sphere centered at zero is such a set) satisfy (K1). Nothing additional is needed from the data.
3. *Jumps.* For `K = 1_E` condition (K3) is equivalent to the conclusion: it cannot be weakened.
4. *Jump along a cone.* A jump across a cone `{a·z: a > 0, z ∈ Γ}` (for example, a kernel equal to zero on a half-space) is not a jump along rays and is covered by (K1) if the cone has zero tangent measure. If the cone contains tangent directions, the conclusion may fail (Section 2.6, Example 6).

#### Corollary 6 (local non-additive channels, the whole class K)

Let `Q_ε(y | u)` be a transition density with known physical scale ε, `Φ^Q(ε) = ε^D·ρ^Q_ε(x)`. Suppose there are a kernel K as in Theorem 2 (or in Theorem 1 with its data condition), a positive function w and a function Δ with `Φ^Q = w·(Φ_K + Δ)`, and, as (ε, h) → (0, 0):
`[log w(ε·e^h) − log w(ε)]/h → 0`, `Δ(ε)/m(ε) → 0`, `[Δ(ε·e^h) − Δ(ε)]/(h·m(ε)) → 0`.
Then the criterion for the channel Q converges to d.

In words: it suffices that the "weighted number of neighbors" of the channel differ from the additive model by an amount that is small together with its derivative in log ε. The condition contains no kernel gradient, so it is meaningful also for channels with a jump (uniform noise on a torus, along an arc).

If `Q_ε` belongs to the paper's class K and (A1) holds, the conditions hold with `w = 1`, `K = K_x`, `Δ(ε) = ε^d·∫ e⁽⁰⁾_ε dν̌_{x,ε}`, `ε·Δ'(ε) = ε^d·∫ e⁽ˢ⁾_ε dν̌_{x,ε}`; both quantities are `o(ε^d) = o(m(ε))` by the definition of class K.

#### Theorem 3 (necessity for the smooth class)

For d ≥ 0 the following are equivalent:
- (i) for every C¹ kernel K ≥ 0 with bounded support and `K(0) > 0` the criterion converges: `R_dens(ε) → d`;
- (ii) (A1′) holds at x with exponent d.

**Proof.** (ii) ⇒ (i): Theorem 2 with n = 0; `K ≥ c > 0` on `B(0, δ)` gives `Φ_K(ε) ≥ c·m(δ·ε) ≥ c'·m(ε)` by doubling.
(i) ⇒ (ii).
- *Doubling.* Take a smooth `K₀` with `1_{B(0,1)} ≤ K₀ ≤ 1_{B(0,2)}`. Then `m(ε) ≤ Φ_{K₀}(ε) ≤ m(2ε)`, and (i) gives `Φ_{K₀}(a·ε)/Φ_{K₀}(ε) → a^d`. Hence `m(2ε)/m(ε) ≤ Φ_{K₀}(2ε)/Φ_{K₀}(ε/2) → 4^d`.
- *Homogeneity.* Let `ν̄_{ε_n} → ν`. Doubling gives `ν(B(0, δ)) > 0` for all δ, hence `∫ K dν̌ > 0` for admissible K. By the paper's exact formula `R_dens(ε_n) → ∫ ΛK dν̌ / ∫ K dν̌`. By (i) this equals d: `∫ (ΛK − d·K) dν̌ = 0` for admissible K, and by linearity for all smooth compactly supported K (`K = (K + M·χ) − M·χ` with an admissible `χ ≥ 1` on the support of K, `M > sup|K|`). For a smooth compactly supported f let `G(a) = ∫ f(z/a) ν̌(dz)`. Since `a·∂/∂a f(z/a) = (Λf)(z/a) = Λ[f(·/a)](z)`, we get `a·G'(a) = d·G(a)`, i.e., `G(a) = a^d·G(1)`: homogeneity of degree d. ∎

#### Lemma 4 (when the thin-shell condition holds: a C¹ polar chart)

**Definition.** A measure μ has at x a *C¹ polar chart of dimension d > 0* if near x it is obtained as follows: the measure `f(t, ω)·t^{d−1} dt σ₀(dω)` on `(0, r₀] × Ω` (t is the "radius", ω is the "direction" from a space Ω with finite measure σ₀) is pushed forward by the map `u(t, ω) = x + t·(ω̂(ω) + ζ(t, ω))`. Here `ω̂(ω)` is a unit vector (the limiting direction), and the correction ζ is small together with its radial derivative: `sup_ω |ζ(t, ω)| → 0` and `sup_ω t·|∂_t ζ(t, ω)| → 0` as t → 0. The density f is bounded, `f(t, ω) → f₀(ω)` uniformly in ω, `∫ f₀ dσ₀ > 0`.

In words: near x the data look like a slightly curved cone with apex x, and the curvature vanishes towards the apex in the C¹ sense.

Examples:
1. an interior point of a C¹ manifold of dimension d with a density q with respect to d-dimensional volume that is continuous and positive at x. In the graph chart `F(v) = x + U·v + η(v)` take `v = t·ω`: `ζ = η(t·ω)/t`, `f = q(F(t·ω))·J_F(t·ω)`, `f₀ = q(x)`. Differentiability of q is not needed;
2. a boundary point or a corner (Ω a half-sphere or a spherical polytope);
3. a finite union of such pieces of the same dimension through x (crossing curves, intersecting sheets), with different densities on the pieces;
4. an exact cone with an arbitrary angular measure, including a singular one.

**Lemma 4.** If there is a C¹ polar chart of dimension d at x:
- (a) (A1) holds: `ε^{−d}·(magnified measure) → ν_x`, the image of the measure `f₀(ω)·t^{d−1} dt σ₀(dω)` under `(t, ω) ↦ t·ω̂(ω)`;
- (b) for every Lipschitz gauge g the thin-shell condition holds with exponent d, and `m_g(r)/r^d → (1/d)·∫ f₀(ω)·g(−ω̂(ω))^{−d} σ₀(dω) > 0`. Consequently, (K3) holds for `E = {g < 1}`.

**Proof.** (a) Let φ be continuous with support in `B(0, R)`, `ε·R < r₀/2`. Substituting `t = ε·s`:
`ε^{−d}·∫ φ((v − x)/ε) μ(dv) = ∫_Ω ∫₀^{r₀/ε} φ(s·(ω̂ + ζ(ε·s, ω)))·f(ε·s, ω)·s^{d−1} ds σ₀(dω)`.
Since `|ω̂ + ζ| ≥ 1/2`, the integrand vanishes for s > 2R, is bounded and converges pointwise to `φ(s·ω̂)·f₀(ω)·s^{d−1}`. Dominated convergence.

(b) Let L be the Lipschitz constant of g, `0 < g₋ ≤ g ≤ g₊` on the unit sphere. Denote `γ(t, ω) = g(−ω̂ − ζ(t, ω))`, `γ₀(ω) = g(−ω̂(ω))`, `τ(t, ω) = t·γ(t, ω) = g(x − u(t, ω))` (the "g-distance" from x to a chart point). Let `a(t)` be the sum of the two suprema from the definition over radii at most t. Then `|γ − γ₀| ≤ L·a(t)`, `t·|∂_t γ| ≤ L·a(t)` almost everywhere, hence
`|∂_t τ(t, ω) − γ₀(ω)| ≤ 2L·a(t)` for almost all t. (∗)
Choose `r₁` with `2L·a(r₁) ≤ g₋/4`. Then `τ(·, ω)` is strictly increasing on `(0, r₁]`; let `s(·, ω)` be its inverse. For small r' the set `{g(x − v) < r'}` lies in the chart domain and corresponds to `{t < s(r', ω)}`:
`m_g°(r') = ∫_Ω ∫₀^{s(r', ω)} f(t, ω)·t^{d−1} dt σ₀(dω)`.
Integrating (∗) from 0 to `s(r')` and from `s(r)` to `s(r·e^h)` (0 < h ≤ 1):
`s(r', ω) = (r'/γ₀)·(1 + θ₁)`, `s(r·e^h, ω) − s(r, ω) = (r·(e^h − 1)/γ₀)·(1 + θ₂)`, `|θ₁|, |θ₂| ≤ (4L/g₋)·a`.
On `[s(r, ω), s(r·e^h, ω)]`: `t^{d−1} = (r/γ₀)^{d−1}·(1 + θ₃)`, `|θ₃| ≤ C·(a + h)`; `f = f₀ + θ₄`, `|θ₄| ≤ b` (b is the deviation of f from f₀ at small radii). Hence
`m_g°(r·e^h) − m_g°(r) = r^d·(e^h − 1)·[I_g + O(a + b + h)]`, `m_g°(r) = (r^d/d)·[I_g + O(a + b)]`,
`I_g = ∫ f₀·γ₀^{−d} dσ₀ ≥ g₊^{−d}·∫ f₀ dσ₀ > 0`. In particular `m_g°` is continuous, `m_g = m_g°`, and the ratio in the thin-shell condition equals `d·[(e^h − 1)/h]·[I_g + O(a + b + h)]/[I_g + O(a + b)] → d`. The case h < 0: exchange r and `r·e^h`. ∎

The gist in one line: along each ray of the chart the "g-distance" to x grows with a derivative tending to the constant `γ₀(ω)`. Therefore a thin shell in g-distance is a thin shell in t of almost constant relative thickness, and its mass is computed explicitly. Lipschitz continuity of g is needed so that a small transverse displacement due to curvature gives a small change in g.

#### Corollary 5 (uniform noise; generalization of the theorem of Leung et al.)

Let μ have a C¹ polar chart of dimension d at x (in particular, near x the data lie on a C¹ manifold with a density continuous and positive at x); away from x the measure is arbitrary. Let E be a bounded set of the form `{g < 1}` with Lipschitz g: a ball, a cube, an ellipsoid, any bounded convex body with zero in its interior, not necessarily centered. Then for noise uniform on E the criterion converges to d. The same holds for `K = k∘g` from Theorem 1 and for K from Theorem 2 with such `E_i`.

Proof: Lemma 4 and Theorem 1(c). For a Euclidean ball and a smooth manifold this is Theorem 2 and Corollary 2 of Leung et al.; here C¹ suffices, and boundary points, corners, finite unions and non-spherical noise are covered.

### 2.5. Check on the examples from the task

In all tables x = 0; `R_dens` is computed by exact quadrature over the data (for smooth kernels as the ratio of two integrals; for kernels with a jump as the central difference of `log Φ_K` in `log ε` with Richardson extrapolation). Target: the value d.

**Table 1. Regular data: `R_dens(ε)` for different kernels.** Data 1: the curve `Rot(0.4 rad)·(T, T²)`, `T ∈ (−1, 1)`, density ∝ `1 + 0.6·T` (D = 2, d = 1). Data 2: a cap of the unit sphere, density ∝ `1 + 0.5·v₁ + 0.3·v₂` with respect to area, rotated by a generic rotation (D = 3, d = 2). Script `ex1`.

| Kernel | type | Data 1, ε = 0.1 | ε = 0.01 | ε = 10⁻³ | ε = 10⁻⁵ | Data 2, ε = 0.1 | ε = 0.01 | ε = 10⁻³ |
|---|---|---|---|---|---|---|---|---|
| Gaussian | smooth | 0.9739 | 0.99970 | 0.999997 | 1.000000 | 2.000000 | 2.000000 | 2.000000 |
| Anisotropic Gaussian | smooth | 1.0428 | 1.00056 | 1.000006 | 1.000000 | 2.00233 | 2.000023 | 2.000000 |
| Radial Laplace | kink at zero | 0.9594 | 0.99940 | 0.999994 | 1.000000 | 1.99725 | 2.000000 | 2.000000 |
| Coordinatewise Laplace | kinks on the axes | 0.9913 | 1.00006 | 1.000001 | 1.000000 | 2.00045 | 2.000010 | 2.000001 |
| Coordinatewise logistic | smooth | 0.9372 | 0.99929 | 0.999993 | 1.000000 | 1.98950 | 1.999938 | 1.999999 |
| Radial Student, ν = 1 | heavy tail | 0.9628 | 0.99898 | 0.999983 | 1.000000 | 1.98243 | 1.999823 | 1.999998 |
| Epanechnikov | kink at the edge | 0.9941 | 0.99994 | 0.999999 | 1.000000 | 2.000000 | 2.000000 | 2.000000 |
| Uniform ball | jump | 0.9903 | 0.99990 | 0.999999 | 1.000000 | 2.000000 | 2.000000 | 2.000000 |
| Uniform cube | jump | 1.0147 | 1.00014 | 1.000001 | 1.000000 | 2.00698 | 2.000069 | 2.000001 |
| Ball with shifted center, 0 inside | jump | 0.9444 | 0.99661 | 0.999688 | 0.999997 | 1.95886 | 1.995914 | 1.999592 |
| Ball with shifted center, 0 outside | jump | 0.8271 | 0.99950 | 1.000150 | 1.000002 | 1.96788 | 2.002333 | 2.000279 |

Remarks.
- For data 2 radial kernels give exactly 2: on the sphere the mass of a ball of radius r (in chordal distance) with this density is exactly proportional to r².
- Shifted centers for data 1: `c = (0.5, 0.2)` and `c = (1.5, 0.3)`.
- In all rows the criterion converges to d, as predicted by Theorems 1, 2 and Corollary 5.
- The "0 outside" case is covered by Theorem 2 (condition (K3) is stated for any bounded set), but (K3) itself has been checked for it only numerically (Section 5, item 2).

**Table 2. A corner (not a manifold).** Data: two curved branches from x at an angle of 1.1 rad, weights 0.6 and 0.4 (D = 2, d = 1). The tangent measure is two rays: homogeneous, but neither flat nor symmetric. Script `ex1b`.

| Kernel | ε = 0.1 | ε = 10⁻³ | ε = 10⁻⁵ |
|---|---|---|---|
| Gaussian | 1.0182 | 1.00040 | 1.000004 |
| Coordinatewise logistic | 0.9936 | 1.00059 | 1.000006 |
| Coordinatewise Laplace | 0.9525 | 0.99905 | 0.999990 |
| Uniform ball | 1.0173 | 1.00025 | 1.000002 |
| Uniform cube | 1.0400 | 1.00039 | 1.000004 |
| Ball with shifted center (0.5, 0.2) | 1.0017 | 1.00003 | 1.000000 |

**Table 3. Two oscillating examples: the smallest and the largest value of `R_dens(ε)` over three periods in log ε (ε ≤ 10⁻³).** Script `ex2_ex3`.
Example A (the paper's counterexample): `X = (T, 0)`, the density of T is `(4/5)·(1 + ½·cos(log t))`.
Example B (the spiral from the task): `X = T·(cos θ(T), sin θ(T))`, `T ∼ Uniform(0, 1)`, `θ(t) = 1.2·sin(log t)`.

| Kernel | Example A: min – max | Example B: min – max |
|---|---|---|
| Isotropic Gaussian | 0.667 – 1.333 | 1.000000 – 1.000000 |
| Radial Laplace | 0.730 – 1.270 | 1.000000 – 1.000000 |
| Radial Student, ν = 3 | 0.695 – 1.305 | 1.000000 – 1.000000 |
| Triangular (kink) | 0.667 – 1.333 | 1.000000 – 1.000000 |
| Uniform ball (jump) | 0.622 – 1.378 | 1 – 1 (exact) |
| Ball, secant criterion, scales ε and e·ε | 0.640 – 1.360 | 1 – 1 (exact) |
| Anisotropic Gaussian, σ = (1, 0.3) | not computed | 0.573 – 1.855 |
| Coordinatewise logistic | 0.683 – 1.317 | 0.968 – 1.033 |
| Coordinatewise Laplace | not computed | 0.969 – 1.046 |
| Uniform cube (jump) | not computed | 0.541 – 2.930 |

For Example B with the isotropic Gaussian: Response (the trace of the covariance of the posterior law of `Z = (x − X)/ε` given `Y_ε = x`) oscillates in 0.413 – 0.562, the correction (the squared norm of the posterior mean of Z) in 0.438 – 0.587, the sum equals 1.000000.

**How the new statements explain each row.**
- *Ball, Gaussian, Laplace on regular data:* Lemma 4 gives (A1) and thin shells; Theorems 1 and 2 give d.
- *Kernel with a shifted jump:* if 0 is inside the body, this is `{g < 1}` for a non-symmetric Lipschitz g, and Corollary 5 applies. If 0 is outside, Theorem 2 with a check of (K3).
- *Example A:* `m(2r)/m(r)` oscillates in [1.548, 2.584], the ball mass is not regularly varying. By Theorem 1(d) the Gaussian criterion cannot converge: this is a proven divergence, not merely "the theorem does not apply". The secant criterion oscillates too: already level 1 is violated.
- *Example B:* `m(r) = r` exactly. By Theorem 1 all radial kernels, including the ball, give 1; the tangent measure is not needed for this. For the anisotropic Gaussian the mass of ellipses is needed; it is not regularly varying, and by Theorem 1(d) there is no limit. For non-radial kernels of general form (A1′) is needed; it is violated: the tangent measures are log-periodic curves, they are not homogeneous. Response and correction oscillate even for the isotropic Gaussian: their split depends on the direction of the posterior mean, i.e., on the shape of the magnified measure.

### 2.6. Counterexamples: what cannot be weakened

**Example 1. (A1) holds, the tangent measure is flat, yet the ball criterion does not converge.** Data: `X = (T, 0)`, the density of T is `c·(1 + ½·cos(1/t))` on (0, 1). The support is a straight line segment, the density is bounded above and below, but has no limit at the query point.
- The magnified measures converge to `c·(length on the ray)`: the oscillations average out under magnification (Riemann–Lebesgue lemma). (A1) holds, d = 1; `m(r) = c·r·(1 + O(r))`.
- By Theorem 1(b) the Gaussian, Laplace, logistic and triangular criteria converge to 1. On a line any symmetric kernel acts as a function of the distance.
- The ball criterion equals `r·p(r)/m(r) = (1 + ½·cos(1/r))·(1 + O(r))`: it oscillates between 0.5 and 1.5. Numerically on `r ∈ [10⁻⁴, 10⁻²]`: min 0.5000, max 1.5000 (`ex4`).

Conclusion: in the theorem of Leung et al. for the ball, the condition "the density is continuous at x" cannot be replaced by "the density is bounded and bounded away from zero", and (A1) is not sufficient for the ball.

**Example 2. Smooth density, but the curve is not C¹.** The curve `u(t) = (t, t²·sin(1/t))`, the measure is arc length. The curve is differentiable everywhere, but the tangent vector has no limit at zero; the arc-length element oscillates between 1 and √2. The magnified measures converge to `1.2160·(length on the line)`.
- The ball criterion oscillates in [0.8224, 1.1630]; prediction `[1/1.2160, √2/1.2160]`.
- Gaussian criterion: 0.999988 at ε = 10⁻², 0.9999999 at ε = 3·10⁻⁴ (`ex4b`).

Conclusion: in Corollary 5, C¹ smoothness cannot be replaced by differentiability.

**Example 3. Hierarchy: the smoother the kernel along rays, the faster the convergence.** Data: `X = (T, 0)`, the density of T is `c·(1 + ½·cos((log t)²))`. The oscillation frequency on the logarithmic scale grows; (A1) holds with a flat tangent. Table: the largest `|R_dens(ε) − 1|` in the window `log ε ∈ [log ε₀ − ½, log ε₀ + ½]` (`ex4`).

| Kernel | ε₀ = 10⁻² | 10⁻⁴ | 10⁻⁸ | 10⁻¹⁶ |
|---|---|---|---|---|
| Gaussian (smooth) | 2.4·10⁻² | 9.5·10⁻⁵ | 1.9·10⁻¹⁰ | < 10⁻¹¹ |
| Radial Laplace (smooth for r > 0) | 3.2·10⁻³ | 1.7·10⁻⁷ | < 10⁻¹¹ | < 10⁻¹¹ |
| Triangular (kink) | 0.113 | 0.056 | 0.028 | 0.014 |
| Trapezoid, edge width 0.1 | 0.481 | 0.444 | 0.285 | 0.057 |
| Trapezoid, edge width 0.03 | 0.495 | 0.493 | 0.475 | 0.408 |
| Uniform ball (jump) | 0.497 | 0.499 | 0.500 | 0.498 |
| Ball, secant criterion (ε and e·ε) | 0.107 | 0.054 | 0.025 | 0.014 |

Smooth kernels converge exponentially fast, kernels with a kink roughly as `1/log(1/ε)`, the ball does not converge. The secant criterion of the ball converges, as promised by the secant part of Theorem 2.

**Example 4. A slowly varying factor: (A1) is violated, the criterion converges.** Density `1/log(1/t)` on the line. Values at ε = 10⁻², 10⁻⁴, 10⁻⁸, 10⁻¹⁶, 10⁻³², 10⁻⁶⁴ (`ex5`):

| Quantity | 10⁻² | 10⁻⁴ | 10⁻⁸ | 10⁻¹⁶ | 10⁻³² | 10⁻⁶⁴ |
|---|---|---|---|---|---|---|
| `m(ε)/ε` | 0.183 | 0.099 | 0.052 | 0.026 | 0.013 | 0.0067 |
| Gaussian criterion | 1.205 | 1.104 | 1.053 | 1.027 | 1.013 | 1.0068 |
| Ball criterion | 1.187 | 1.099 | 1.052 | 1.026 | 1.013 | 1.0067 |
| Prediction `1 + 1/log(1/ε)` | 1.217 | 1.109 | 1.054 | 1.027 | 1.014 | 1.0068 |

`m(ε)/ε` tends to zero: there is no limit in (A1) with d = 1. The criteria do converge, but logarithmically slowly.

**Example 5. A slow drift of shape: the magnified measures have no limit, the criterion converges.** A spiral with `θ(t) = 2·√(log(1/t))`: the direction of the curve turns ever more slowly, but for infinitely long. All tangent measures are rays (homogeneous of degree 1): (A1′) holds, (A1) does not. For the anisotropic Gaussian σ = (1, 0.3), over windows in ε from `[10⁻⁴, 10⁻²]` to `[10⁻¹²⁸, 10⁻⁶⁴]`:
- the largest `|R_dens − 1|`: 0.31, 0.62, 0.40, 0.29, 0.18, 0.13; it decreases together with the turning rate `1/√(log(1/ε))`;
- the remainder after a first-order correction for the drift: 0.20, 0.25, 0.13, 0.08, 0.04, 0.02;
- the factor `Φ_K(ε)/ε` has no limit (from 0.38 to 1.01 at seven checkpoints).

Such convergence is of no practical use; the example only shows that uniqueness of the tangent measure is not necessary.

**Example 6. A kernel discontinuous along the tangent directions.** `K(z) = 1{z₁ > 0}·exp(−|z|²/2)`, data on the C¹ curve `(½·t²·sin(log|t|), t)`. The tangent line lies in the discontinuity hyperplane of the kernel. (A1) holds and the tangent measure is flat, but the fraction of the data visible to the kernel oscillates, and the criterion varies from 0.014 to 2.86 (`ex6`, f). The condition "K is continuous almost everywhere with respect to the tangent measure" is violated.

**Example 7. Regular variation of the ball mass is not sufficient for a non-radial kernel.** This is Example B: `m(r) = r`, the anisotropic Gaussian oscillates in [0.573, 1.855].

### 2.7. What changes for Response and correction with a non-smooth kernel (secondary)

**1. The decomposition itself does not depend on the smoothness of the kernel.** As ε grows, the point `Y_ε = X + ε·Z` moves with velocity `Z = (Y_ε − X)/ε`. Therefore the densities satisfy the continuity equation
`ε·∂ρ_ε/∂ε + div_y((y − b_ε(y))·ρ_ε(y)) = 0`,
where `b_ε(y) = E_{X∼law of X given Y_ε = y}[X]` is the posterior mean. It holds in the sense of distributions for any noise law with finite `E_{Z∼K}|Z|`. Where `ρ_ε` and `b_ε` are smooth, expanding the divergence gives exactly `R_dens = tr J b_ε + (b_ε − y)·∇ log ρ_ε`, i.e., Response plus correction (`prop:stein`). What changes is not the identity but the existence of pointwise derivatives in y and the formulas for them.

**2. Kernels with kinks (Lipschitz: Laplace, triangular).** The formulas of the paper remain valid with the kernel gradient defined almost everywhere. Condition (A3) requires that the data not lie on the kink set shifted to the observation point.
- The problematic case: coordinatewise Laplace and data in a coordinate hyperplane through x (one coordinate is constant over all data). The density `ρ_ε(y)` has a kink along this hyperplane exactly at the query point; the normal component of the score at x is undefined (one-sided values `±1/ε`).
- The Jacobian trace and the correction are nevertheless meaningful: the normal component of the displacement `b_ε(x) − x` is zero.
- Sketch of the argument (not written up as a theorem): with a flat tangent measure the correction equals `−(M_ε/C_ε)·(G_ε/C_ε)` in the notation of `app:transfer`. The tangential part `G_ε` tends to zero if the tangential derivative of the kernel is continuous almost everywhere on the tangent plane. The normal part `M_ε/C_ε` tends to zero, and `G_ε/C_ε` is bounded. Hence the correction → 0 and Response → d. Convergence of the Jacobian matrix itself to the projector may fail in this case.

**3. Kernels with a jump.** The kernel score `∇K/K` ceases to be a function: inside the support it is zero, and all the information sits on the jump surface. For the uniform ball:
- the posterior law of X given `Y_ε = y` is the data law restricted to the ball `B(y, ε)`;
- `b_ε(y) = E_{X∼μ(· | X ∈ B(y, ε))}[X]` is the center of mass of the data in the ball (the vector `b_ε(y) − y` is known as the mean shift);
- the Jacobian of `b_ε` is a flux through the sphere: it is determined only by the data on the sphere `∂B(y, ε)`, a slice of dimension d − 1. The formula "minus the covariance of Z and the kernel score" is replaced by a surface integral.

**Proposition 7 (proven, `theorem.tex`).** Let the noise be uniform on a ball, let `ν̄_ε` converge to a centrally symmetric measure, let the thin-shell condition hold for the Euclidean norm, and let `ρ_ε(y)`, `b_ε(y)` be smooth (C¹) in (y, ε) near (x, ε). Then the correction → 0 and Response → d.
Proof in two lines. `(b_ε(x) − x)/ε` is the mean of the magnified measure over the unit ball; it tends to zero by symmetry. And `ε·|∇ log ρ_ε(x)| ≤ 2d + o(1)`: when the center of the ball is shifted by δ, the mass changes by at most the mass of a shell of thickness 2δ, which by the thin-shell condition equals `(2d + o(1))·δ·m(ε)/ε`.

**Check (`ex7`).** Values at ε = 0.1, 0.01, 0.001.
- Data on a circle, x an interior point, density ∝ `1 + 0.5·sin(angle)`: Response = 0.99917, 0.999992, 1.000000; correction = 0.00167, 0.000017, 0.000000; the sum agrees with `R_dens` up to rounding.
- Data on an arc, x its endpoint: Response = 0.50042, 0.500004, 0.500000; the correction is the same.

**4. At the boundary the values depend on the kernel.** On the model "constant density on a half-space of a d-dimensional plane", for the uniform ball the correction equals `(4/(d+1))·(ω_{d−1}/ω_d)²`, where `ω_j` is the volume of the unit j-dimensional ball: 1/2 for d = 1, `16/(3π²) ≈ 0.540` for d = 2, 0.5625 for d = 3, and it tends to `2/π ≈ 0.637` as d → ∞. For the Gaussian the correction equals `2/π` for every d. The sum of Response and correction equals d in both cases. Status: exact computation on the tangent model; for d = 1 confirmed numerically on curved data; convergence on a curved manifold for d ≥ 2 has not been proven.

---

## 3. Question 2. Conditions on the kernel in plain words

d is the intrinsic dimension at the query point. "What breaks": explicit examples from `ex6`.

| No. | Condition in plain words | What it is in the paper | Why |
|---|---|---|---|
| 1 | **The kernel sees the data:** on the tangent directions of the data (taking into account the reflection `z = (x − u)/ε`) the kernel has positive mass | `0 < ∫ K dν̌_x` in (A2) | Otherwise the denominator is zero, and the density at x is determined by curvature or by distant data |
| 2 | **Along each ray from the origin the kernel changes without jumps.** Kinks are allowed; smoothness across rays is not needed for the density criterion | `K ∈ C¹` (the paper requires more than is needed) | The scale derivative is a derivative along a ray |
| 3 | **The tails of the kernel and of its radial derivative decay faster than `\|z\|^{−d}` in all directions.** It suffices that `K(z) + \|z·∇K(z)\| ≤ C·\|z\|^{−β}`, β > d | the terms `K` and `\|z\|\|∇K\|` in `W_K`, condition `eq:UI` | The mass of the magnified data in a ball of radius R is at most `C·R^{d+δ}` (including distant components of the data) |
| 4 | **The tail is "regular":** the derivative decays one power faster than the kernel itself, without ripples | `\|z\|\|∇K\|` separately from `K` | The criterion is a scale derivative; smallness of the kernel far away does not guarantee smallness of its derivative |
| 5 | **Discontinuities of the kernel (if any) do not lie on the directions of the data** | continuity of K | Weak convergence works only for functions that are continuous almost everywhere with respect to the limit measure |
| 6 | **The scale ε is the true physical scale of the noise in data coordinates** | "known physical scale" in class K | The criterion is a derivative with respect to log ε |
| 7 | **The shape of the noise as seen from x in units of ε stabilizes together with its derivative with respect to log ε** (local channels) | errors `e⁽⁰⁾`, `e⁽ˢ⁾` of class K | Otherwise the derivative of the "shape" with respect to log ε is added |
| 8 | **For Response: tails one power faster**, β > d + 1 | the term `\|z\|·K` in `W_K` | The first moment of the posterior law of `Z = (x − X)/ε` is needed |
| 9 | **For Response: the kernel is differentiable in all directions where the data lie;** with a jump, data with a "density on the jump surface" are needed | `\|∇K\|` in `W_K`, (A3) | The Jacobian of the posterior mean is taken with respect to the observation, in all directions |

**What breaks without each condition.**

1. `K(z) = z₂²·exp(−|z|²/2)` vanishes on the tangent line of the parabola `(t, t²)`. The density scales as `ε^{d−D+2}`, and the criterion converges to d + 2 = 3: 2.73, 2.9965, 2.99997, 3.000000 at ε = 10⁻¹…10⁻⁴. After rotating the data by 0.4 rad: 1.12, 1.0018, 1.00002, 1.000000. One-sided noises (exponential, gamma, lognormal, Pareto) see only the data "on one side".
2. Ball and density `1 + ½·cos(1/t)`: the criterion lies in [0.5, 1.5] while (A1) holds.
3. The noise is a product of Cauchy distributions over coordinates, D = d = 3. Along an axis the kernel decays as `|z|^{−2}`, and 2 < d. Data: 90% uniform in a cube around x, 10% an atom differing from x in one coordinate. Criterion at ε = 10⁻²…10⁻⁷: 2.795, 2.953, 2.775, 2.259, 2.034, 2.003; the limit is 2 instead of 3. Without the atom: 2.798, 2.981, 2.998, 2.9998, …
4. `K(z) = (2 + sin z³)/(1 + z²)`, D = d = 1. Data: 90% uniform on (−0.1, 0.1), 10% an atom at distance 1. The contribution of the atom to the density is less than 10⁻⁴, but the criterion equals −97, 390, −1879, −8282 at ε = 0.01, 0.005, 0.002, 0.001. Without the atom: 0.912, 0.955, 0.984, 0.995.
5. Example 6 of Section 2.6: the criterion ranges from 0.014 to 2.86.
6. With `ε' = ε^γ` in place of ε one obtains `D + (d − D)/γ`.
7. D = 2, d = 1, Gaussian noise with standard deviation ε along the data and `ε·(2 + sin(log ε))` across them: `R_dens = 1 − cos(log ε)/(2 + sin(log ε))`, oscillating in [0.423, 1.577].
8. Cauchy noise, D = d = 1, data Uniform(0, 1), x = 0 (the endpoint of the segment). At ε = 10⁻², 10⁻⁴, 10⁻⁸: `R_dens` = 0.9936, 0.99994, 1.000000; correction = 1.89, 3.73, 7.47 (grows as `(4/π²)·log(1/ε)`); Response = −0.90, −2.73, −6.47. Separately they have no limits.
9. See Section 2.7.

**Remark on condition 3.** For a probability density on `R^D` with an isotropic power tail `K ∼ |z|^{−D−α}` it always holds (`D + α > d`). The four-term (A2) of the paper requires `D + α > d + 1` because of the term `|z|·K`, which is not needed for the density criterion. Violations occur for product kernels with heavy tails (slow decay along the axes) and for unnormalized local profiles.

**Which named laws qualify.** "Paper" is the theorem as stated (C¹ and (A2)). "Density" is the density criterion by Theorems 1 and 2.

| Noise law | Paper | Density (new theorems) | Response |
|---|---|---|---|
| Gaussian, any covariance | yes | yes; necessary and sufficient: the mass of ellipsoids is regularly varying | yes |
| Logistic per coordinate | yes | yes | yes |
| Student radial, ν degrees of freedom | yes, if D + ν > d + 1 | yes, always | needs D + ν > d + 1 (violated only for D = d and ν ≤ 1) |
| Cauchy radial (ν = 1) | no for D = d | yes | no for D = d |
| Student or Cauchy per coordinate | depends on the data | ν + 1 > d suffices; otherwise depends on the data | one power stricter |
| Laplace radial | no (kink at zero) | yes | yes (score bounded) |
| Laplace per coordinate | no (kinks) | yes | yes, except for data in a coordinate hyperplane through x: the matrix limit is in question |
| Triangular, Epanechnikov, cosine | no (kink at the edge) | yes | yes |
| Biweight `(1 − r²)²₊` and smoother | yes | yes | yes |
| Uniform: ball, cube, segment, convex body | no | yes if and only if the thin-shell condition holds; it holds on a C¹ manifold with continuous density | yes under additional regularity (Proposition 7) |
| Uniform on an arc or a torus cell (FlowPacker) | no | locally this is a uniform cube: as in the row above | same |
| `(1 − r²)^a₊`, 0 < a < 1 | no | not covered: the derivative is unbounded near the edge (conjecture: a soft shell condition is needed) | not studied |
| Exponential, gamma with shape a ≥ 1 | for a > 2 | yes, if the data lie on the visible side and the boundary of the orthant has zero tangent measure | with caveats near zero |
| Gamma with shape a < 1, arcsine (unbounded density) | no | not covered | not studied |
| Lognormal | yes (one-sided) | yes (one-sided) | yes |
| Pareto (support starts at distance 1) | no | jump across rays: thin shells needed | not studied |
| Beta(a, b) on [0, 1], a ≥ 1 | for a > 2 and b > 2 | b ≥ 2: yes; b = 1: jump at the far edge, thin shells needed; 1 < b < 2: not covered | not studied |
| Wrapped normal, von Mises, Brownian motion on SO(3) | class K with a Gaussian profile (sketch in the journal 2026-11-08, not written up) | same | same |
| Discrete noise (masking, Bernoulli, Poisson) | no density | out of scope | out of scope |

---

## 4. Question 3. The data condition (A1) in plain words

### 4.1. What (A1) means operationally

Take a random data point X conditioned on falling into the ball of radius r around x, and rescale: `W_r = (X − x)/r`. This is "the cloud of neighbors stretched to the unit ball".

**Reformulation (proven).** The following are equivalent:
1. the magnified measures `ν̄_ε` converge (this is (A1) with normalization by the ball mass instead of `ε^d`);
2. the law of the cloud `W_r` given `|X − x| ≤ r` converges as r → 0 to a law P not concentrated on the unit sphere.

And then automatically:
- (i) the relative distance has a power law in the limit: `P_{W∼P}(|W| ≤ a) = a^d`, i.e. `|W|^d` is uniform on (0, 1). This defines d;
- (ii) the direction `W/|W|` has a limit law on the unit sphere (the angular measure);
- (iii) distance and direction are independent in the limit;
- (iv) the number of neighbors grows as `r^d` times a slowly varying factor.

Proof of 2 ⇒ 1 and (i): `P_{X∼μ}(|X − x| ≤ a·r | |X − x| ≤ r) = m(a·r)/m(r)`. If the limit G(a) exists, then `m(ab·r)/m(r) = [m(ab·r)/m(b·r)]·[m(b·r)/m(r)]` implies `G(ab) = G(a)·G(b)`; the monotone solution is `a^d`. The measure on the ball of radius R is recovered from the law of the cloud at scale `R·r` and the ratio `m(R·r)/m(r) → R^d`. Items (ii), (iii) are the polar decomposition of a homogeneous measure: `ν(dr, dθ) = d·r^{d−1} dr × σ(dθ)`.

Our (A1) is the same plus the requirement that there be no slowly varying factor in (iv): `m(r)/r^d → c`.

**In three sentences.**
1. The number of neighbors within radius r grows as `r^d`: on the plot "log of the number of neighbors versus log of the radius" it is a straight line with slope d, without waves.
2. The shape of the cloud of neighbors, stretched to unit size, stops changing as r decreases.
3. For kernels with a jump, additionally: the neighbors do not bunch into clumps and do not leave voids at scales much smaller than r (the number of neighbors in a thin shell is proportional to its thickness).

**Connection with extreme-value statistics.** Condition 2 is multivariate regular variation, the central assumption of multivariate extreme-value theory, applied to the "inverted" displacement `(X − x)/|X − x|²`.
- A ready-made apparatus for testing it exists: Hill plots, estimation of the angular (spectral) measure, tests of independence of radius and angle (Einmahl, Yang, Zhou, 2021).
- The one-dimensional version, regular variation of the distribution function of distances, is a standard assumption of the extreme-value-based LID literature (Houle 2017; Amsaleg et al. 2015). There LID is defined as `lim r·F'(r)/F(r)`: this is exactly the density-slope criterion for the uniform ball.
- That is, generative LID estimators and classical nearest-neighbor estimators estimate the same slope. The difference is the kernel it is averaged with and where the mass function comes from.

**Corollary for the Gaussian case.** By Theorem 1(d) the exact FLIPD limit exists if and only if the ball mass is regularly varying. By the result of Mason (1982), the same property characterizes consistency of the Hill estimator (which is also the Levina–Bickel maximum likelihood estimator) as the number of neighbors k → ∞, k/n → 0. The exact "if and only if" formulation in Mason must be checked against the original source.

### 4.2. Weaker substitutes and how close they are to necessary

| What we want | Sufficient | Necessary? |
|---|---|---|
| Density criterion for Gaussian noise | the ball (ellipsoid) mass is regularly varying | yes, necessary and sufficient (Theorem 1d) |
| Any kernel `k(\|z\|)` without jumps | the ball mass is regularly varying | no, not for each individual kernel (remark after Theorem 1) |
| Uniform ball | thin-shell condition | yes, necessary and sufficient |
| All smooth kernels at once | (A1′): all tangent measures are homogeneous of degree d | yes, necessary and sufficient (Theorem 3) |
| Separate limits of Response and correction | (A1) with a unique tangent measure (as in the paper) | uniqueness is essentially needed: under drift of the shape the limits depend on the subsequence |

### 4.3. When non-manifolds satisfy the condition

The following satisfy it (Lemma 4, `app:tangent-measures`, `app:cone-proof`):
- boundary points and corners of smooth pieces (the tangent measure is a half-space or a cone);
- finite unions of pieces of the same dimension through x (a union of planes; not flat);
- intersections of pieces of different dimensions: the smallest wins;
- rectifiable sets (countable unions of Lipschitz images) with a measurable density: at almost every point, with a flat tangent measure;
- atoms: d = 0;
- exact cones with any angular measure, including a singular one; the exponent d can then be non-integer and larger than the dimension of the support;
- a manifold with a density that has a power-law zero or pole at x, `q(u) ∼ |u − x|^α`: the condition holds, but with exponent `d + α`. **The criterion returns the mass growth exponent, not the topological dimension.** Example: `X = U³`, `U ∼ Uniform(−1, 1)`; the density of X near zero behaves as `|x|^{−2/3}/3`, `m(r) ∼ r^{1/3}`, and any criterion gives 1/3 at the point 0;
- a density with a logarithmic singularity: (A1′) holds, but (A1) does not; the convergence is logarithmically slow.

**How general this family really is.** Classical theorems of geometric measure theory (Marstrand; Preiss 1987; Mattila's book of 1995, Chapters 14–17) state: if the d-dimensional density `lim m(r)/r^d` exists and is positive and finite at almost every point, then d is an integer and the measure is rectifiable. A related result (Mattila 2005, according to the abstract): if the tangent measure is unique up to a factor at almost every point, then almost everywhere it is Lebesgue measure on a linear subspace.

Conclusion: (A1) holding at almost every point is essentially equivalent to the weakest form of the manifold hypothesis: "the data are a countable union of Lipschitz d-dimensional pieces with a density". Non-flat tangent measures (corners, intersections) are possible only on a set of points of measure zero. They matter in practice, because queries near such points feel them at finite scales, but a "typical" point under (A1) is always flat. I did not check the theorem numbers in Mattila's book.

### 4.4. Which mechanisms break the convergence of the magnified measures

1. **Oscillation of mass on a logarithmic scale** (discrete scale invariance): Cantor sets, self-similar fractals, hierarchical clusters with a fixed ratio of scales. The picture repeats under magnification by a factor λ but changes between these scales. A smooth version is the paper's counterexample with `cos(log t)`. It breaks already the secant slope, for any kernel.
2. **Oscillation of shape at constant mass:** the spiral of example B, the logarithmic spiral. The ball masses are perfect, but the direction of the cloud of neighbors rotates on a logarithmic scale. Radial kernels do not see this, non-radial ones do; Response and correction always see it.
3. **Accumulating layers:** infinitely many sheets converging to x. At distances `2^{−k}` one gets mechanism 1. At distances `1/k` (heuristically) the sheets merge under magnification into a measure of higher dimension with a density singularity; the exponent can change or fail to exist.
4. **Floating dimension:** the slope of `log m` versus `log r` drifts slowly and does not settle to a constant. All kernels show the same current value, but there is no limit.
5. **Fine graininess** (only for kernels with a jump): oscillations of the density or of the curvature at scales much smaller than ε (examples 1–3 of Section 2.6). It does not violate weak convergence and does not affect smooth kernels.
6. **Faster-than-power thinning:** `m(r) = exp(−1/r)`; the doubling condition is violated, d = ∞.

### 4.5. Are the conditions realistic, and what can be checked from a sample

**What can be claimed rigorously.** The limit ε → 0 is unattainable on real data: from below it is obstructed by measurement noise, quantization and the finite sample size, from above by curvature. A meaningful practical analogue of the condition is approximate invariance under magnification in a window of scales `[ε₁, ε₂]`, i.e. a plateau on the curve `ε ↦ R_dens(ε)`. For radial monotone kernels the formula "weighted average of ball criteria" (Section 2.3) gives an exact finite-scale meaning: `R^K(ε) − d` equals a weighted average, over radii around `ε·√(d+1)` (for the Gaussian), of the deviations of the local slope of the neighbor count from d.

**What remains a judgment, not a measured fact.** Whether approximate invariance holds on specific real data was not checked here. From general considerations: hierarchically clustered and discrete data violate it by mechanisms 1 and 5; data with a "scale-dependent dimension" by mechanism 4.

**Sample checks (no model required).** Let `r_(1) ≤ r_(2) ≤ …` be the distances from x to the sample points in increasing order.
1. *Power-law growth of the neighbor count.* The Hill estimate `hill(k) = 1 / mean_{i ≤ k} log(r_(k+1)/r_(i))` as a function of k should reach a plateau. This checks regular variation of the ball mass, i.e. exactly the condition for the Gaussian criterion.
2. *Stability of the shape.* The principal direction of the second-moment matrix `Σ_i (X_i − x)(X_i − x)ᵀ` over the k nearest neighbors should not depend on k. The directions computed from the inner half of the neighbors (ranks 1…k/2) and from the outer half (k/2+1…k) should coincide. This checks independence of direction and distance. In the general case one compares the laws of the directions with a two-sample test.
3. *For kernels with a jump:* uniformity of `(r_(i)/r_(k))^d` at fine resolution (no clumps and voids).

**Demonstration (`ex8`, n = 4·10⁶ points, fixed random number generator).** Three laws in the plane with numerical dimension 1 at x = 0: S is a smooth curve; A is the paper's counterexample; B is the spiral. Columns: number of neighbors k; radius of the k-th neighbor; Hill estimate; angle of the principal direction (degrees, modulo 180); difference between the angles from the inner and the outer halves of the neighbors.

| Law | k | radius | hill(k) | angle | angle difference |
|---|---|---|---|---|---|
| S | 10³ | 2.4·10⁻⁴ | 1.054 | 22.92 | 0.00 |
| S | 10⁴ | 2.5·10⁻³ | 0.995 | 22.92 | 0.00 |
| S | 10⁵ | 2.5·10⁻² | 0.995 | 22.92 | 0.00 |
| A | 10³ | 4.1·10⁻⁴ | 1.042 | 0.00 | 0.00 |
| A | 10⁴ | 2.4·10⁻³ | 1.215 | 0.00 | 0.00 |
| A | 10⁵ | 4.1·10⁻² | 0.754 | 0.00 | 0.00 |
| B | 10³ | 2.5·10⁻⁴ | 0.972 | 131.15 | 43.81 |
| B | 10⁴ | 2.5·10⁻³ | 0.981 | 0.62 | 48.48 |
| B | 10⁵ | 2.5·10⁻² | 1.000 | 49.75 | 18.26 |

- For S both tests pass (22.92° is 0.4 rad, the slope of the tangent).
- For A the Hill estimate does not reach a plateau (0.75–1.24 over the whole grid of k); the direction is stable.
- For B the Hill estimate is close to 1, but the direction wanders.

The first test catches mechanism 1, the second mechanism 2; neither is sufficient on its own. The statistical error of the Hill estimate is of order `1/√k` (about 0.03 at k = 10³).

---

## 5. Open questions

1. **Kernels with an unbounded radial derivative at the edge of the support** (`(1 − r²)^a₊`, 0 < a < 1; Beta with 1 < b < 2; kernels unbounded near the edge). Theorems 1 and 2 require a bounded `ΛK`. Conjecture: a quantitative bound on the mass of thin shells of the form `ν̄_ε(shell of thickness h) ≤ C·h^γ` with a suitable γ suffices. Not proven.
2. **A jump on a surface to which rays are tangent** (a ball not containing the origin; non-convex bodies). Theorem 2 applies, but condition (K3) for such sets on manifolds has been checked only numerically (Table 1). The expected geometric condition: the tangent plane of the data intersects the jump surface transversally. There is no rigorous proof; Lemma 4 covers only sets `{g < 1}` with Lipschitz g.
3. **Necessity for a single non-radial kernel.** For a Gaussian with covariance Σ the condition is necessary and sufficient in terms of the mass of Σ-ellipsoids. For the product logistic kernel and other kernels that do not reduce to a single gauge, only a tautology is known (Lemma 0). For general radial kernels the converse requires a Wiener-type condition (no zeros of the Mellin transform) and general Tauberian theorems; this was not checked.
4. **Response and correction for kernels with a jump on curved data:** existence of the derivatives with respect to the observation and convergence of the Jacobian to the projector. Only convergence of the trace has been proven, under a symmetric tangent measure and smoothness of `ρ_ε`, `b_ε` (Proposition 7). The sketch for kernels with kinks (Section 2.7, item 2) has not been written up.
5. **Rate of convergence and finite-scale bounds** for non-radial kernels (for radial monotone ones there is an exact averaging formula).
6. **Jump channels in real models.** For FlowPacker (uniform noise on arcs) Corollary 6 reduces the question to the thin-shell condition for the cube in angle coordinates; whether it holds for real data was not checked. For OMatG the question of degeneracy of the lattice kernel is additionally unresolved (journal 2026-11-08).
7. **Trained models.** All claims concern exact densities. For kernels with a jump the criterion is sensitive to the structure of the data at scales much smaller than ε; what a trained smooth network outputs is a separate question.
8. **Statistics:** consistent sample-based tests for (A1′); the exact formulation of the connection with the result of Mason (1982).

---

## 6. What of this can be proposed for the paper (a proposal; the decision is the author's)

1. In the part about the density, replace "`K ∈ C¹` and the four-term weight `W_K`" by "K absolutely continuous along rays, the two-term weight `K + |z·∇K|`". The proof in the paper goes through verbatim; Laplace and kernels with kinks enter the class. The four-term weight remains only for Response.
2. Add an appendix based on `theorem.tex`: the exact identity, the theorem for kernels of one gauge with the equivalence for the Gaussian, the general theorem with jumps, necessity, the polar chart lemma. This addresses the remark "the ball is proven in Leung et al., but is not covered by your theorem" and gives a strong claim: FLIPD is correct if and only if the ball mass is regularly varying.
3. In `app:tangent-proof`, replace the paragraph "sufficient condition with non-unique tangents" by (A1′) with a reference to Theorem 3: the condition is not only sufficient but also necessary for the smooth class.
4. For the reply to the reviewer about (A1): Section 4.1 (the cloud of neighbors, the power law of distances, independence of direction) and Section 4.3 (almost everywhere this is equivalent to rectifiability).

---

## 7. What was checked and how to reproduce

Run: `/home/coder/project/lid-repo/.venv/bin/python <script>` from the folder `notes/theory_general_principle_20261119/`; CPU only; each script writes `*_results.json`.

| Script | What it checks | Time |
|---|---|---|
| `ex1_named_kernels_on_manifolds.py` | Table 1 | about 2 min |
| `ex1b_corner_point.py` | Table 2 | seconds |
| `ex2_ex3_logperiodic_and_spiral.py` | Table 3 | 20 s |
| `ex3b_crosscheck_quad.py` | independent recheck of two numbers for the spiral | seconds |
| `ex4_shell_counterexamples.py`, `ex4b_wiggly_curve.py` | Section 2.6, examples 1–3 | 25 s |
| `ex5_slow_variation_and_drift.py` | Section 2.6, examples 4–5 | seconds |
| `ex6_kernel_conditions.py` | Section 3 and example 6 | seconds |
| `ex7_uniform_ball_response.py` | Section 2.7 | seconds |
| `ex8_sample_probes.py` | Section 4.5 | 3 s |
| `ex9_gaussian_as_average_of_balls.py` | Section 2.3 | seconds |
| `common.py` | shared quadratures and kernels | not run on its own |

**Check of facts from the journal.**
- (a) The exact formula and its form for the ball: confirmed (Lemma 0, Section 2.1).
- (b) "For a radial C¹ kernel, convergence of `m(r)/r^d` suffices": confirmed and strengthened. Regular variation of `m` suffices; for the Gaussian it is necessary; C¹ can be replaced by absolute continuity of the profile; for non-radial kernels it is not sufficient.
- (c) "A single numerical dimension is not enough": confirmed.
- The numbers of the 2026-11-01 entry for the spiral:
  - isotropic Gaussian 1.000: matches;
  - Response 0.413–0.562 and correction 0.438–0.587 (journal: 0.42–0.55 and 0.45–0.58): close;
  - **anisotropic Gaussian σ₂ = 0.3: 0.573–1.855 (journal: 0.58–1.34);**
  - **logistic per coordinate: 0.968–1.033 (journal: 0.987–1.008).**
  
  The maxima are narrow in log ε; the probable cause of the discrepancy is a coarse ε grid in the earlier computation. That script was not saved in the repository, so the cause has not been established.
- My values were checked in two independent ways: by the ratio of integrals with `ΛK` (`ex2_ex3`) and by a finite difference of `log Φ_K` computed with the adaptive quadrature `scipy.integrate.quad`, sharing no code with `common.py` (`ex3b`). At log ε = −10.049 they give 1.8535 and 1.8534 for the anisotropic Gaussian; at log ε = −11.097 both give 1.0332 for the logistic kernel.

`theorem.tex` compiles. The system TeX on this machine lacks the packages `enumitem`, `cleveref` and one dependency of `hyperref`, so the syntax was checked by a build with stubs for these packages (stubs in a temporary folder, not in the repository). Only references to labels of the manuscript itself remain unresolved.

---

## 8. Sources

- Leung, Hosseinzadeh, Loaiza-Ganem. On Convolutions, Intrinsic Dimension, and Diffusion Models. TMLR 2025, arXiv:2506.20705v2. The source TeX was read (Sections 4, 5, Appendices A.1, A.2).
- Manuscript: `paper/eng_claude_cut_clean/main.tex` (`sec:setup`, `app:assumptions`, `app:euler-proof`, `app:tangent-proof`, `app:stein-proof`, `app:transfer`, `app:endpoint-proof`, `app:tangent-measures`, `app:cone-proof`).
- Feller. An Introduction to Probability Theory and Its Applications, Vol. 2, Ch. XIII, §5 (Karamata's Tauberian theorem). Bingham, Goldie, Teugels. Regular Variation, 1987, §1.5–1.7. Theorem numbers are given from memory.
- Mattila. Geometry of Sets and Measures in Euclidean Spaces, 1995, Ch. 14–17 (tangent measures, theorems of Marstrand and Preiss). Mattila. Measures with unique tangent measures in metric groups. Math. Scand. 97 (2005), 298–308 (the statement is taken from the abstract).
- Houle. Local Intrinsic Dimensionality I. SISAP 2017. Amsaleg et al. Estimating Local Intrinsic Dimensionality. KDD 2015.
- Mason. Laws of large numbers for sums of extreme values. Ann. Probab. 10 (1982), 754–764. Einmahl, Yang, Zhou. Testing the multivariate regular variation model. J. Bus. Econ. Stat. 39 (2021), 907–919.
