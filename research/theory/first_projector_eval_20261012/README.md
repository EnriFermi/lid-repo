# First-projector scale selection: proofs, 2026-10-08

`PROOFS.md`: derivation and scope of a label-free noise-scale selector. It anchors the
denoiser Jacobian at the model's native noise floor, B = (a/tau) I + (1 - a/tau) A_tau,
measures the normalized projection defect Phi(B) = ||B - B^2|| / (||B|| ||I - B||), takes the
first local minimum in tau, and counts eigenvalues above 1/2. Contents: a matrix-path theorem
for the first minimum (with proof), an exact finite-noise theorem for anisotropic affine
Gaussians, and perturbation limits. Status: proofs for the stated matrix-path assumptions;
not validated on trained models here; no priority claim. Copied unchanged from the English
original; the code and the empirical evaluation (2026-10-12) are not included.
