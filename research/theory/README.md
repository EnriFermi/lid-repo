# Theory notes

These are the theoretical working notes behind the LID project, from September to November 2026, translated into English.
They hold derivations, theorems, proofs and theoretical analyses. Experiment logs, editing reviews and manuscript copies are not included.

Each status gives what the source document itself claims:

- **proven** means proven in the note under its stated assumptions;
- **derived** means a derivation without a full proof;
- **checked** means numerical checks of analytic identities;
- **measured** means experiments on trained models.

Links to private notes, run outputs and receipts that are not part of this repository are left as plain paths.
LaTeX sources were not compiled here, because the local TeX installation lacks some packages; environment counts were checked against the originals.

## September–October 2026 (this folder)

| Path | Date | Content | Status |
|---|---|---|---|
| `math_compendium/` | 2026-09-20 | Self-contained notes on the full LID theory. Definitions with sources; assumptions A1–A3; proofs of the general theorem and of each family's estimators: diffusion, flow matching, non-Gaussian noise, Schrödinger bridges, normalizing flows. Error sources, second-order correction, computational recipes. 13 sections; `verify_math.py` runs 103 analytic checks and regenerates the figures. | Proofs as in the 2026-09-19 paper snapshot. The checks test identities only. |
| `review_math_20260904/` | 2026-09-04 | Math check of the manuscript: a trace-variance counterexample, pointwise vs integrated SB consistency, closing a second-order proof gap, and a Response bias formula with circle, sphere and half-space controls. | The variance claim is refuted as stated and a fix is given. The second-order coefficient is verified. Priority of the bias formula was not checked. |
| `sigma_selection_and_knees/` | 2026-09-03 | Why the learned LID curve has a left D-to-d knee: the Gaussian-tube model, a one-forward gain probe for the effective thickness, and a plateau-window selector. | The tube-model statement is exact. The probe is measured. Using the thickness directly as the scale is a measured negative result. The selector is a proposal. |
| `fm_terms_20260906/` | 2026-09-06 | Flow-matching glossary: posterior, native coordinates, R/C/F, covariance and second-moment identities, error decompositions, and the relation to FLIPD. | The identities are exact. The page-6 numbers come from one checkpoint pair. |
| `response_full_20260907/` | 2026-09-07 | Nine short notes. An identifiability counterexample; E_Y Full(Y) = D; σ² coefficients at smooth interior points, with Full better iff ‖H‖² > (4/3)‖II‖²; exact sphere readouts with 0 < R < F < d. Also: a fixed-network endpoint (Response → D), a rotational sampling gauge, applying the posterior twice, and R/C/F as conditional distances. | Exact identities and counterexamples, checked numerically. No learned-model claims. |
| `sphere_posterior_20260907/` | 2026-09-07 | Exact von Mises–Fisher posterior on S^d: mean, Jacobian, and R/C/F at a clean query. | Exact; 135 numerical checks in the source folder. |
| `lid_formula_guide_20260907/` | 2026-09-07 | Reference on R/C/F: trace, centre transfer, density and Gibbs views, the 2/π boundary, SURE/I-MMSE, model interfaces. | Mostly manuscript identities plus elementary derivations; 40 identities checked. |
| `response_correction_synthesis_20260909/` | 2026-09-09 | A 30-page report on when the correction C (Full = Response + C) helps or hurts. Exact geometry (boundary, sphere, cylinder, Exp, Spiral), a value/Jacobian error decomposition, training-side mechanisms, repair attempts. | Identities and expansions proven for the Gaussian channel. Mechanisms measured in paired experiments. Repairs help on Spaghetti but not on Spiral or Exp. The causal training history is left open. |
| `abstract_claim_audit_20260918/` | 2026-09-18 | Three theorem-scope analyses: the master endpoint theorem (density slope, class-K correction limit), Gaussian FM identities and clean- vs noisy-query conditioning, and SB readouts with the boundary constants d − 2/π and 2/π. | Derivations from published identities. The novelty assessment is limited. |
| `tflow_lid_formula_audit_20260919/` | 2026-09-19 | Re-derivation of the radial-Student finite-scale Full identity, an implementation check, and an analytic value-error example. | Proven for the exact posterior and confirmed numerically. |
| `nongaussian_resumed_20260921/` | 2026-09-21 | Robust Response lemma: the Jacobian of the conditional-Huber predictor (practical LIM) tends to the tangent projector. | Proven under sufficient conditions, at zero scale only. |
| `full_completion_20260921/` | 2026-09-21 | Full readout for Beta diffusion via residual dilation: closed-form Beta score and Gamma-floor bounds. | Exact population identity with checked bounds. No small-noise LID limit is claimed. |
| `nongaussian_reasoning_20260921/` | 2026-09-21 | Density-time derivative from a local diffusion generator plus the score (Fokker–Planck); CIR and multiplicative-diffusion readouts. | The identity is checked on a finite mixture. The LID limit is only motivated. |
| `response_full_rates_20260924/` | 2026-09-24 | ε² coefficients of F/C/R with O(ε⁴) remainders: under A = 0, Full is O(ε⁴) while Response is Θ(ε²). | A finite-order proof sketch; coefficients quadrature-checked. The gain is non-generic. |
| `fm_predecessor_mapping_20260925/` | 2026-09-25 | The Yeats denoising loss equals E_Z[F + R − D] exactly; its limit is d on compact C² manifolds of positive reach. | The identity is exact. The limit is proven under sufficient conditions. |
| `correction_finite_eps_20260922/` | 2026-09-22 | Full, Response and C as moments of one Gaussian posterior: exact flat-support formulas and the O(ε²) expansion on a compact manifold. | Proven for population quantities with a Gaussian kernel. `verify.py` agrees to about 1e-8. |
| `first_projector_eval_20261012/` | 2026-10-08 | Label-free scale selector: anchored operator B, normalized projector defect Φ, first local minimum, eigenvalue count > 1/2. | The matrix-path theorem and the anisotropic-Gaussian theorem are proven. Not validated on trained models. |

## November 2026 (next to the study code)

| Path | Date | Content | Status |
|---|---|---|---|
| `../theory_general_principle_20261119/REPORT.md`, `theorem.tex` | 2026-11-19 | What the density-slope criterion needs from the kernel and the data: an exact identity, Theorems 1–3, Lemma 4, Corollaries 5–6, counterexamples, and Response/correction for jump kernels. `theorem.tex` is a proposed extension of the master theorem beyond C¹ kernels. | Theorems 1–3, Lemma 4, Corollaries 5–6 and Proposition 7 are proven. The listed gaps are open and some references are unverified. `theorem.tex` is a proposal, not part of the submitted paper. |
| `../theory_general_principle_20261119/WORKING_NOTES.md` | 2026-11-20 | The kernel as a mixture of balls; Theorem 1.6 of related work compared with ours; regular variation and a Cantor-set counterexample; fractal dimension; a log-ε-averaged criterion. | Working notes with untested links. The fractal section was not adopted. |
| `../prior_pointiness_20261119/WORKING_NOTES.md` | 2026-11-22 | Where the dependence of MAE on ν comes from: the error at λ* splits into model error plus estimator bias, with T* − d ≈ λ² s_d² Δ log p and a four-link U-shape hypothesis. | The decomposition is measured and link 1 is proven. Link 2 holds for ν ≥ 5 and fails for ν ≤ 3. The cause of link 4 is open. |
| `../prior_pointiness_20261119/prior_loss_fable/README.md` | 2026-11-22 | A loss on the noise-law parameters (β, ν) when d is unknown: the idempotency defect ‖J − J²‖²_F / ‖J‖²_F at clean points, and the readout 3 tr J² − 2 tr J³. | A candidate criterion, checked on synthetic tasks only. |
| `../prior_pointiness_20261119/trace_sign_beta8/README.md` | 2026-11-22 | Why the small-λ trace error is negative for β = 8 and positive for heavy tails: extrapolation in the off-span Jacobian block. | The off-span block being zero is proven. The mechanism is measured and reproduced in a CPU retraining. |
| `../prior_pointiness_20261119/fisher_loss_check/README.md` | 2026-11 | Numerical check of a Fisher-type loss for the prior parameters. | Measured on synthetic data. |
| `../prior_pointiness_20261119/trace_penalty/DESIGN.md` | 2026-11 | Design of a Jacobian-trace penalty, with a literature survey. | A proposal. |
| `../arrows_rf_autoresearch_20261122/README_gent_posterior.md` | 2026-11-22 | Posterior-mean analytic part under a per-pixel prior for generalized-t and ball noise (tilted measure, τ* rule). | The formula is verified. The readout with this part was later found to fail for heavy tails (see the note below). |
| `../arrows_rf_autoresearch_20261122/sigma_cond/NOTE_lambda_vs_sigma_conditioning.md` | 2026-11-22 | Exact posterior of the Student scale at a clean point, σ = s_d λ with s_d = sqrt((ν−2)/(ν+D−d−2)), and the claim that λ-conditioning breaks the readout. | The exact theory holds. The attribution to λ-conditioning was refuted on 2026-11-23 (correction block inside). |
