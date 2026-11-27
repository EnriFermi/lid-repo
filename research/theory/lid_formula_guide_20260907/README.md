# LID formula and intuition reference (2026-09-07)

English translation of a nine-page reference note (source: `notes/lid_formula_guide_20260907/lid_formulas_intuition_ru.tex`).
It explains the exact-posterior quantities Response R = tr Jb, Correction C = |b - y|^2 / lambda^2 and Full F = R + C:
trace as total spread, the centre-transfer identity, soft degrees of freedom, density-scale and Gibbs-energy views,
boundary constants 2/pi, SURE and I-MMSE analogies, learned-error decomposition, and the diffusion, flow matching,
general-kernel, Schroedinger-bridge and normalizing-flow interfaces.
Status: a reference, not new theory; most identities are restated from the manuscript (grey `label` captions),
and the elementary derivations added in the note are listed in `SOURCE_MAP.md` (the original English README).
The original folder checked 40 identities numerically (`check_identities.py`, not included).
