# Exact boundary between prior FM results and this manuscript

2026-09-18 follow-up. This refines the initial literature audit after the author's request for a paper-by-paper comparison. Source statements, our algebraic deductions, and unverified priority are kept separate. No manuscript edits, new experiments, or broad literature search were performed.

## Main correction to any overly broad novelty reading

The Gaussian squared-score term is already part of FLIPD. We do **not** introduce a correction missing from FLIPD. We identify the relationship between the existing density statistic and the covariance/response statistic, and calculate when the term separating them survives. Similarly, the Gaussian covariance–denoiser-Jacobian identity, its velocity form, and its connection to conditional risk are prior results. Even the Gaussian tangent-limit interpretation has close prior statements in Kim's June 2026 preprint. A priority claim must therefore concern a substantially more specific theorem, such as the stated class-K/homogeneous-tangent result and its boundary/cone specialization; absence of prior work at that exact level has not been established exhaustively.

## Common notation and which comparisons are exact

Let \(R_\sigma=X+\sigma Z\), with independent standard Gaussian \(Z\), and define the Bayes denoiser \(b_\sigma(r)=E[X\mid R_\sigma=r]\). Write

\[
R_\sigma^{resp}(r)=\operatorname{tr}Jb_\sigma(r),\qquad
F_\sigma(r)=D+\partial_{\log\sigma}\log p_\sigma(r).
\]

The exact population identities are

\[
Jb_\sigma(r)=\sigma^{-2}\operatorname{Cov}(X\mid R_\sigma=r),
\quad R_\sigma^{resp}=D+\sigma^2\operatorname{div}s_\sigma,
\quad F_\sigma=R_\sigma^{resp}+\sigma^2\|s_\sigma\|^2.
\]

By Tweedie, the last term also equals \(\|b_\sigma(r)-r\|^2/\sigma^2\). This is exact at every positive scale. Reading any of these expressions as the geometric dimension \(d\) is a separate small-noise theorem, with restrictions on the query and geometry. A learned neural field introduces another approximation issue.

For \(Y_t=\alpha_tX+\beta_tZ\), \(\sigma_t=\beta_t/\alpha_t\), define \(a_t=\dot\alpha_t/\alpha_t\), \(\kappa_t=\partial_t\log\sigma_t\), and the population velocity \(v_t(y)\). In data coordinates \(r=y/\alpha_t\),

\[
R_t^{resp}(r)=D+\frac{Da_t-\operatorname{div}v_t(y)}{\kappa_t}
=\frac{\ell_t^*(y)}{\beta_t^2\kappa_t^2}.
\]

These are identities between normalized **readouts**. They do not identify native training objectives, finite-network solutions, uncertainty-estimation algorithms, or sampling algorithms.

## What each primary paper establishes

| Source | Statement actually present | Assumptions and status | Precise relationship to this manuscript |
|---|---|---|---|
| **Wan et al., ICML 2025** | General Gaussian schedule rescaling, Props. 2.1–2.2; velocity–denoiser Eq. (8); covariance–Jacobian Prop. C.2. Theorem D.1 proves posterior convergence in Wasserstein-2 to the nearest-point mass; Cor. D.3 gives convergence of the mean. | Independent Gaussian source; covariance and posterior-concentration statements assume finite second moment. The query avoids the medial axis for projection convergence. **Remark C.3 explicitly calls convergence of the Jacobian to the projection Jacobian a conjecture.** | Gaussian finite-scale algebra is prior art. Our clean-support, flat-tangent derivative limit addresses a restricted part of their conjectured picture. It does **not** solve their whole off-support conjecture, where the projection Jacobian generally is not the tangent projector. |
| **Kim, Zenodo v1, June 2026** | Eq. (4) gives denoiser Jacobian as normalized Gaussian posterior covariance; Prop. 2 states a tangent-dimension plateau; **Lemma 6** states tangential-block convergence to identity and vanishing normal block. App. D, Lemma 10, gives a tangent Gaussian argument. §8.3, Eq. (23), ports the response to rectified flow. | Non-peer-reviewed preprint. Its manifold statistical theorem assumes compact, boundaryless \(C^3\) support of positive reach and positive bounded \(C^2\) density; Gaussian smoothing. Some proofs are explicitly sketches. Its assertions were read, not fully independently verified. | It already asserts Gaussian endpoint-response geometry: do not dismiss it as merely a finite-scale heuristic. Its native FM trace differs from our canonical trace by a factor \(1/t\). No general-kernel theorem or boundary/cone correction was found. App. D's final boundary remark excludes a boundary collar rather than analyzing the boundary query itself. |
| **Cha et al., ECCV 2026, v2** | **Theorem 3.1 / Eq. (7)** gives conditional velocity-regression risk as an affine function of divergence, with proof in App. A. | Independent standard Gaussian source and data; differentiable monotone affine schedules. At an interior time, denominators and conditional moments/differentiation must be meaningful. The equation is for the true conditional-mean velocity; the trained field is then a plug-in approximation. | General-schedule Gaussian conditional-risk/divergence equivalence is already proved. Our displayed normalized risk formula is its algebraic rewrite. The paper uses it for sampling-state refinement; it supplies no pointwise LID limit or boundary correction. |
| **Xing/Lv et al., v5** | §§3.2–3.3, Eqs. (16)–(19), derive posterior covariance, denoiser Jacobian, velocity Jacobian, and divergence for linear interpolation. | Independent Gaussian source, \(0<t<1\), arbitrary data law where posterior moments/differentiation exist; exact at the population optimum. These are displayed derived identities, not a manifold-dimension theorem. | This is the same normalized covariance/response after converting coordinates and scale. The introduction already points out that concurrent Cha/FDS uses the same divergence quantity. It studies uncertainty; its “boundary” image examples are semantic/image edges, not a theorem about the boundary of a data-support manifold. |
| **Yeats et al., SPIGM 2025, v2** | Theorems 3.1 and 3.3 state loss/dimension lower bounds in a small-noise, locally flat and locally constant-density regime. Remark 3.2 motivates a local estimator. Eq. (6) links implicit score matching to FLIPD. §4 implements both DSM and FLIPD on FM/SD3.5. | Formal theorem labels are present, but assumptions use negligible curvature/local constancy and Appendix A uses local tangent approximations. This is not a general finite-positive-noise pointwise equality theorem with explicit derivative/tail control. | FM-based LID is established precedent. Its clean-conditioned noise average is not Cha's conditional risk at a fixed noisy query or our Response at the clean point. The FM-to-score FLIPD calculation is the Full branch. |
| **Kamkari et al., NeurIPS 2024, FLIPD** | Eq. (18) explicitly includes divergence **and the squared score**. Theorem 3.1 proves the density-slope limit for affine support; Appendix B derives the density-rate formula. | Affine-subspace support, continuous data density positive at the query, finite second moments, and the population smoothing law for that theorem. The later Leung result extends consistency to curved manifolds under its assumptions. | The Gaussian Full formula and its squared-score term are already known. Our contribution cannot be insertion of this term into FLIPD. It is the response/density separation and the explicit surviving correction on homogeneous boundary/cone geometry. |

Primary links: [Wan](https://arxiv.org/html/2412.18730v4), [Kim PDF](https://zenodo.org/api/records/20775709/files/preprint_zenodo.pdf/content), [Cha](https://arxiv.org/html/2604.04646v2), [Xing/Lv](https://arxiv.org/html/2605.00941v5), [Yeats](https://arxiv.org/html/2510.12975v2), [FLIPD](https://arxiv.org/html/2406.03537v2). Kim's verified primary PDF and metadata are retained in `sources/` next to this report.

## Two distinctions that prevent false equivalence claims

### The Yeats conditioning distinction

At the population optimum, the clean-point statistic implemented by a noise-averaged DSM readout is

\[
L_{clean}(x,\sigma)
=E_Z\frac{\|x-b_\sigma(x+\sigma Z)\|^2}{\sigma^2}.
\]

The noisy-point conditional risk in canonical denoising units is

\[
L_{noisy}(r,\sigma)
=E\!\left[\frac{\|X-b_\sigma(r)\|^2}{\sigma^2}\mid R_\sigma=r\right]
=R_\sigma^{resp}(r).
\]

The law of total expectation gives

\[
E_X L_{clean}(X,\sigma)=E_{R_\sigma}L_{noisy}(R_\sigma,\sigma).
\]

It does not give \(L_{clean}(x,\sigma)=R_\sigma^{resp}(x)\). The conditional expectation runs in opposite directions. Moreover, averaging Full over noisy observations does not preserve the desired clean-point LID interpretation: under the exact Gaussian model and the requisite integrability,

\[
E_{R_\sigma}F_\sigma(R_\sigma)
=\sigma^{-2}E\|X-R_\sigma\|^2=D.
\]

This exact identity explains why a result about an average over corrupted queries cannot be silently substituted for a result about clean support points.

### A convergent posterior mean does not imply its derivative converges

Wan's \(b_\sigma(x)\to\operatorname{proj}(x)\) alone does not yield \(Jb_\sigma(x)\to J\operatorname{proj}(x)\). Small-amplitude functions may have large derivatives. Our A3 and weighted control address derivative limits explicitly. Nevertheless, Kim already states the Gaussian tangent derivative limit under stronger smooth-manifold assumptions. Therefore a safe comparison is “extends the endpoint analysis to the stated kernel/tangent class,” not “first proves that Gaussian denoiser Jacobians recover dimension.”

## What exactly our boundary result adds

The current manuscript proves the following under full tangent convergence and Gaussian-weighted second-moment uniform integrability. If the tangent measure is proportional to \(d\)-dimensional area on a cone \(C\) in a tangent plane, let \(W_C\) be a standard Gaussian on that plane conditioned on the cone. Then

\[
\sigma^{-2}\operatorname{Cov}(X\mid R_\sigma=x)\to\operatorname{Cov}(W_C),
\qquad (b_\sigma(x)-x)/\sigma\to E W_C.
\]

Since cone membership constrains direction but not Gaussian radius,

\[
\operatorname{tr}\operatorname{Cov}(W_C)+\|E W_C\|^2=d.
\]

For a half-space tangent,

\[
R_\sigma^{resp}(x)\to d-2/\pi,\quad
C_\sigma(x)\to2/\pi,\quad F_\sigma(x)\to d.
\]

This establishes a concrete limitation of using normalized covariance, conditional risk, or divergence alone **as a clean-query LID estimator**. It does not show that covariance or risk was previously wrong for its original uncertainty/sampling task. The existing Full formula already retains the necessary term. Our boundary theorem explains why discarding it can change the limiting dimension. In particular, Yeats's comment that the extra score norm is usually negligible on noiseless inputs needs an interior-geometry qualification; noiselessness by itself is insufficient.

## What is broader in our theorem, and what is still outside it

The current master theorem assumes: (A1) convergence of the entire normalized blow-up family to a nonzero homogeneous tangent measure; (A2) controlled weighted kernel tails and nondegenerate limiting mass; class-K convergence in value, scale derivative and observation derivative; and (A3) reconstruction differentiation/integration-by-parts regularity for response statements. Under these assumptions it gives a density-slope limit, a scaled posterior limit, and

\[
JB_\epsilon^Q(x)\to-\operatorname{Cov}_{\Pi_x}(Z,\nabla\log K_x(Z)).
\]

For a flat tangent the limit is a rank-\(d\) possibly oblique projector; radial kernels give the orthogonal tangent projector. For nonflat homogeneous tangents the density result can remain correct when the response trace differs. This is the theorem-level extension beyond the Gaussian covariance case. It is not universality over arbitrary kernels, couplings or generative models.

The exact additive non-Gaussian decomposition also follows algebraically from an established continuity-equation principle: for the scale path, the population transport velocity is \(u_\epsilon(r)=E[Z\mid R_\epsilon=r]=(r-b_\epsilon(r))/\epsilon\). Substitution into continuity gives

\[
D+\epsilon\partial_\epsilon\log\rho_\epsilon
=\operatorname{tr}Jb_\epsilon+(b_\epsilon-r)^T\nabla\log\rho_\epsilon.
\]

Thus the new mathematical content should not be inflated into first discovery of conditional averaging or the continuity equation. The substantive content is identifying assumptions that let these finite-scale identities recover dimension and determining their distinct endpoint geometry.

Two limits of the present claim remain explicit:

- The independent-affine FM theorem does not automatically cover dependent OT couplings or repeated reflow.
- `app_a_assumptions.tex` currently explicitly excludes polynomial-tail Student kernels from its stated convenient kernel classes. The abstract may refer to admissible non-Gaussian kernels; Student-specific theorem coverage requires reconciling this sentence with the formal A2 condition and proving the needed weighted control. The existing native Student experiment does not itself repair that theoretical gap.

## Wording that accurately captures the comparison

> Prior work establishes Gaussian denoiser, covariance, risk, and velocity identities, and already uses flow-matching models for LID estimation. Our contribution is a pointwise endpoint criterion for the stated class of perturbation kernels and local tangent measures. It both recovers these Gaussian relations and explains why their response statistic agrees with the density estimator at regular interior points but can retain a nonzero deficit at boundaries and cones.

This is a supported description of manuscript content and the inspected overlap. It is not a certificate of first priority for the entire general theorem.
