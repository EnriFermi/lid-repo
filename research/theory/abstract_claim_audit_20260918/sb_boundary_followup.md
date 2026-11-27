# Follow-up: precisely separating prior results from the SB contribution

Date: 2026-09-18. This follow-up corrects the initial audit's implication that a Gaussian boundary correction might itself be unclaimed prior territory. A newly located primary paper establishes closely overlapping Gaussian boundary/cone asymptotics. No manuscript or empirical artifacts were changed.

## Finding that changes the novelty assessment

[Brosse and Dalalyan, Boundary-layer asymptotics for Gaussian-smoothed singular measures](https://arxiv.org/html/2607.04514v1), arXiv:2607.04514, 5 July 2026, is directly relevant. Theorem 3 gives the Gaussian cone density expansion; Theorem 4 adds its next term; Theorems 5–6 control score/Hessian derivatives. Equation (9) is the leading cone integral. Section 1.1 gives Tweedie and heat identities; Section 4 gives explicit half-space coefficients. Assumption 1 requires locally smooth corner charts and positive smooth support density. There is no Schrödinger-bridge theorem identified in this paper.

Our inference from those published formulas is exact: their boundary expansions already imply the familiar \(2/\pi\) correction and the deficit of the Gaussian reconstruction-response trace. Thus the constants and Gaussian boundary mechanism cannot safely be presented as newly discovered here. The manuscript can explain and use them, with attribution, while its wider kernel/tangent criterion and explicit bridge application remain separate scope.

## Algebra already available before this manuscript

Write \(\tau=T-t\), \(\sigma^2=\gamma\tau\), and
\[
\varphi_t(r)=h_{\gamma\tau}*G(r),\qquad
b_t^+(r)=\gamma\nabla\log\varphi_t(r),\qquad
B_t(r)=E[X_T\mid X_t=r].
\]

Pooladian–Niles-Weed's [paper](https://arxiv.org/pdf/2408.11686) supplies the generalized bridge construction in (14), its two heat factors in (16), its endpoint-mean drift in (18), and covariance/Hessian identity in (8); Proposition 3.1 handles the generalized construction. Consequently,
\[
B_t(r)=r+\tau b_t^+(r),\qquad
JB_t(r)=I+\tau Jb_t^+(r)
=\operatorname{Cov}(X_T\mid X_t=r)/(\gamma\tau)
\]
are inherited identities. The static covariance identity is applied to the entropic map from the intermediate marginal to the terminal marginal with regularization \(\gamma\tau\).

Now put \(s^G=\nabla\log(h_{\sigma^2}*G)=b_t^+/\gamma\). The Gaussian FLIPD functional is
\[
D+\sigma^2\bigl(\operatorname{div}s^G+\|s^G\|^2\bigr).
\]
Its existing score-plus-squared-score form is displayed in [Leung et al., Section 2.2, equations (15)–(16)](https://arxiv.org/html/2506.20705v1), attributed there to Kamkari et al. (2024). Substitution gives
\[
\boxed{D+\tau\operatorname{div}b_t^+
       +(\tau/\gamma)\|b_t^+\|^2.}
\]
This calculation is our comparison of the formulas, not a prior claim that Leung stated the SB estimator. It shows that the extra squared-drift term is existing Gaussian FLIPD algebra in bridge coordinates. It is neither a newly invented correction nor a correction to FLIPD: FLIPD already retains it.

The response-only quantity is
\[
D+\tau\operatorname{div}b_t^+
=\operatorname{tr}\operatorname{Cov}(X_T\mid X_t=r)/(\gamma\tau).
\]
Adding \((\tau/\gamma)\|b_t^+\|^2\) completes variance to the second moment about \(r\):
\[
D+\tau\operatorname{div}b_t^++(\tau/\gamma)\|b_t^+\|^2
=E[\|X_T-r\|^2\mid X_t=r]/(\gamma\tau).
\]
Again this is variance plus squared mean, not a new moment identity.

## Derivation of the overlapping boundary constants

This paragraph explicitly derives the comparison rather than attributing a LID theorem that Brosse–Dalalyan did not state. Use our notation \(D\) for ambient dimension and \(d\) for support dimension. Let \(n\) be the inward unit vector perpendicular to a smooth boundary within the support tangent plane, and \(P_N\) the ambient-normal projector. The half-space coefficient and derivative formulas specialize at a clean boundary point to
\[
\sigma s_\sigma(x)\to \sqrt{2/\pi}\,n,\qquad
\sigma^2H_\sigma(x)\to-P_N-(2/\pi)nn^\top .
\]

For the full-dimensional ellipsoid worked out in their Section 4, \(P_N=0\). They explicitly give the functions
\(\lambda(a)=\phi_N(a)/\Phi_N(a)\) and
\(\lambda'(a)=-\lambda(a)(a+\lambda(a))\).
At \(a=0\), \(\lambda(0)=\sqrt{2/\pi}\) and \(\lambda'(0)=-2/\pi\).
For a lower-dimensional smooth boundary, the normal factor of equation (9) additionally contributes \(-P_N\).

Tweedie gives \(JB_\sigma=I+\sigma^2H_\sigma\). Taking its trace and using \(\operatorname{tr}P_N=D-d\) yields
\[
\operatorname{tr}JB_\sigma(x)\to d-2/\pi,\qquad
\|B_\sigma(x)-x\|^2/\sigma^2
=\sigma^2\|s_\sigma(x)\|^2\to2/\pi.
\]
Their sum tends to \(d\). Setting \(\sigma^2=\gamma\tau\) gives the manuscript's Brownian SB constants immediately whenever the reweighted measure satisfies the required endpoint assumptions.

For a cone \(C\) with positive Gaussian solid angle, let \(W_C\) be a standard Gaussian on its \(d\)-dimensional span conditioned to lie in \(C\). The leading cone integral yields mean/covariance coefficients \(E W_C\) and \(\operatorname{Cov}(W_C)\). Radial-angular independence gives
\[
\operatorname{tr}\operatorname{Cov}(W_C)+\|E W_C\|^2
=E\|W_C\|^2=d.
\]
The identity itself is elementary; the substantive theorem concerns when the actual smoothed measure and its derivatives converge to these cone coefficients. The manuscript's homogeneous-tangent assumptions cover a different, potentially wider geometric class than smooth manifolds with corners; Brosse–Dalalyan provide stronger uniform higher-order expansions in their smooth class. Neither blanket equivalence nor strict inclusion of the full theorem packages is justified.

## Exact assumptions needed for the SB transfer

The manuscript's theorem and proof are in main.tex, labels thm:sb, sb-tangent-reweight, sb-marginal-slope, and app:sb-proof.

1. The bridge is the classical finite-path-KL object when those hypotheses hold, or the previously defined generalized entropic-coupling/Brownian-mixture object for singular endpoints. The generalized definition is not new.
2. The factors \(F,G\) are locally Radon; \(\varphi_t=h_{\gamma(T-t)}*G\) and \(\widehat\varphi_t=h_{\gamma t}*F\) are finite at the relevant times. At the evaluation point the terminal convolution is positive, its posterior second moment is finite, and observation derivatives can pass under the integral.
3. \(G=\widehat\varphi_T^{-1}\mu_T\). Positivity and continuity of \(\widehat\varphi_T\) at \(x\) preserve the local tangent measure up to the constant \(\widehat\varphi_T(x)^{-1}\). This follows by testing the blown-up measures against compactly supported functions.
4. The full family \(\varepsilon^{-d}(z\mapsto(z-x)/\varepsilon)_\#G\) must converge to a nonzero homogeneous tangent. A numerical local dimension alone is insufficient.
5. Gaussian weighted uniform integrability, and second-moment weighted uniform integrability for covariance/cone limits, are imposed on \(G\) itself. Local positivity of \(\widehat\varphi_T\) does not control \(G\)'s remote tails.
6. Response converges to \(d\) at a flat tangent; the full functional does so under the homogeneous-tangent assumptions. Cone response can retain a nonzero deficit.
7. To replace the terminal-potential log slope by the actual bridge-marginal log slope, one additionally requires the opposite-potential term to vanish:
\[
D-2\tau\partial_t\log p_t(x)
=d_{\mathrm{full}}^{\mathrm{SB}}(x,t)
-2\tau\partial_t\log\widehat\varphi_t(x).
\]
Bounded \(\partial_t\log\widehat\varphi_t(x)\) suffices. These two slopes are generally different at finite time.

The classical path-KL problem does not automatically admit a finite-KL solution when the terminal marginal is singular relative to the Brownian terminal law. This is why the generalized construction matters; it was already covered in Pooladian, not introduced here.

## Raju–Zhang is a different dimension target

[Raju and Zhang](https://arxiv.org/html/2608.23916v1), Section 4.4 and equations (4.10)–(4.11), study
\[
\operatorname{MMSE}(\lambda)
=E\|X-E[X\mid\sqrt{\lambda}X+Z]\|^2
\]
and the growth of its integrated loss floor. This expectation includes the noisy observation; the dimension coefficient is global information/MMSE dimension. Their theorem is not a claim that \(D+\tau\operatorname{div}b_t^+(x)\) equals local dimension at every fixed \(x\), particularly a support boundary. Boundaries may have zero population mass, so a global averaged limit does not settle the boundary value.

## Defensible contribution statement after this follow-up

The current SB subsection **assembles existing bridge identities with an endpoint theorem into explicit native-drift LID readouts, with their exact assumptions and boundary behavior made explicit**. No earlier source stating this exact SB pointwise estimator package was identified. That does not prove the package is a major independent novelty, nor that its Gaussian boundary components are new; parts are immediate consequences of existing identities and asymptotic theory.

Recommended wording:

> We specialize the criterion to generalized Brownian Schrödinger bridges, deriving native-drift LID readouts and characterizing their behavior at support boundaries.

Avoid: first bridge–dimension connection; first bridge posterior identity; first Gaussian boundary correction; and "non-Gaussian posterior" as a novelty distinction. The wider general-kernel theorem must be assessed separately from this Brownian specialization.
