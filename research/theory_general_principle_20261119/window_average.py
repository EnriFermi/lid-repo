"""Board section 13: readout averaged over a log-scale window of width H; max |avg - d| for the Cantor measure and the paper log-periodic line (Gaussian kernel)."""
import numpy as np
from scipy import integrate
# Cantor measure at 0, Gaussian kernel, D = 1
K = 22; pts = np.zeros(1)
for k in range(1, K+1): pts = np.concatenate([pts, pts + 2*3.0**-k])
dC = np.log(2)/np.log(3)
def logPhi_cantor(eps): return np.log(np.exp(-(pts/eps)**2/2).mean())
# paper counterexample: T on (0,1) with density (4/5)(1 + cos(log t)/2), Gaussian kernel, readout of the line (d = 1)
u = np.linspace(np.log(1e-30), 0, 200001)                     # t = e^u, dt = e^u du
t = np.exp(u); w = 0.8*(1+0.5*np.cos(u))*t
def logPhi_line(eps): return np.log(integrate.trapezoid(np.exp(-(t/eps)**2/2)*w, u))
for name, logPhi, d, lo, hi in [('Cantor (period ln3=1.10)', logPhi_cantor, dC, np.log(3.0**-13), np.log(3.0**-9)),
                                ('paper line (period 2pi=6.28)', logPhi_line, 1.0, np.log(1e-12), np.log(1e-3))]:
    grid = np.linspace(lo-9, hi, 1500); L = np.array([logPhi(np.exp(g)) for g in grid])
    f = lambda x: np.interp(x, grid, L)
    ends = np.linspace(lo, hi, 400)
    out = []
    for H in (0.25, 1.0, 2.0, np.log(3), 2*np.pi, 8.0):
        avg = (f(ends)-f(ends-H))/H
        out.append(f"H={H:4.2f}: {np.abs(avg-d).max():.4f}")
    print(f"{name:30s} max|avg - d|  " + "  ".join(out))
