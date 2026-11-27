# Robust (Huber) Response lemma for practical LIM, 2026-09-21

`ROBUST_RESPONSE_LEMMA.md`: a local population argument that the Jacobian of the
conditional Huber-location predictor learned by the practical LIM loss (Yoon et al.,
NeurIPS 2023) tends to the orthogonal tangent projector at interior manifold points,
so its trace (our Response readout) tends to the intrinsic dimension d.
Status: proof sketch under stated sufficient conditions (C^3 manifold, radial noise
density with Gaussian-type tails, non-atomic coordinates); a zero-scale population
statement, not a finite-scale or trained-model bound. Copied unchanged from the English
original; its relative links point to audit/review notes that are not part of this repository.
