# Beta diffusion: residual-dilation Full, 2026-09-21

`beta_dilation_math.md`: a finite-scale construction of a Full readout for Beta diffusion
(Zhou et al., NeurIPS 2023) by dilating the conditional residual about the clean value at a fixed
native alpha. It proves the identity F = tr DQ + (Q - y)^T s at dilation 1 for clean-dependent
kernels, gives the closed-form ideal-Beta score in terms of the posterior mean, and bounds the
effect of the source's Gamma floor at interior queries. Status: exact population identity plus
numerically checked bounds; no small-noise LID limit is claimed. Copied unchanged from the English
original; the linked check script, receipt, source audit and protocol are not included here.
