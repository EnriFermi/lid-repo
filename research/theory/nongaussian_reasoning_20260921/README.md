# Density readout from a local diffusion generator, 2026-09-21

`GENERATOR_READOUT.md`: shows that a known local forward diffusion generator plus a learned
ordinary score yields the density-time derivative through the Fokker-Planck equation, without a
posterior-mean interface. Worked cases: the CIR diffusion of Tang et al. (inferred Full readout
from one score network) and conservative multiplicative diffusion (Gruhlke et al.). Status: density
identities checked algebraically on a finite mixture; the LID limits are motivated, not proved;
no model trained. Copied unchanged from the English original.
