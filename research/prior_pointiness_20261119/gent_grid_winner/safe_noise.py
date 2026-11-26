"""models.native_gent.gent_noise with a safe Gamma(shape < 1) draw (added 2026-11-21 after the main grid run).

torch's CUDA _standard_gamma for shape < 1 occasionally returns exactly the float64 minimum normal 2.2250738585072014e-308
instead of a proper small value (observed rate ~3e-8 per draw, consistent with a float32 uniform equal to 1 in the
shape < 1 boost step). In gent_noise this is g2 ~ Gamma(nu/beta), so the radius (nu g1/g2)**(1/beta) overflows to inf
and the model becomes non-finite: in the main grid every cell with nu/beta < 1 (b4_n3, b8_n3, b8_n5; 63 cells) failed.
For shape a < 1 this module uses the exact identity Gamma(a) = Gamma(a + 1) * U**(1/a), U ~ Uniform(0, 1) in float64
(clamped to >= 2**-60). For nu = inf, the ball, or nu/beta >= 1 it calls gent_noise itself (same draws as the main run).
"""
import math

import torch

from models.native_gent import gent_noise, is_ball, is_gaussian, unit_variance_scale


def _gamma(shape, n, device, generator):
    full = torch.full((n,), shape, device=device, dtype=torch.float64)
    if shape >= 1:
        return torch._standard_gamma(full, generator=generator)
    g = torch._standard_gamma(full+1, generator=generator)
    u = torch.rand(n, device=device, dtype=torch.float64, generator=generator).clamp_min(2.0**-60)
    return g*u**(1/shape)


def safe_gent_noise(gaussian, beta, nu, generator):
    if is_gaussian(beta, nu) or is_ball(beta, nu) or math.isinf(nu) or nu/beta >= 1:
        return gent_noise(gaussian, beta, nu, generator)
    n, dimension = gaussian.shape
    direction = gaussian/gaussian.norm(dim=1, keepdim=True)
    g1 = _gamma(dimension/beta, n, gaussian.device, generator)
    g2 = _gamma(nu/beta, n, gaussian.device, generator)
    radius = (nu*g1/g2)**(1/beta)
    scale = unit_variance_scale(dimension, beta, nu)
    return (direction.double()*(scale*radius)[:, None]).to(gaussian.dtype)
