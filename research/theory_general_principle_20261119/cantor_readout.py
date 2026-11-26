"""Cantor measure at x = 0 (board section 11): ball mass m(r), doubling ratio m(2r)/m(r), Gaussian and secant readouts (exact sums)."""
import numpy as np
K = 22                                             # 2^22 atoms: Cantor points with 22 ternary digits in {0, 2}
pts = np.zeros(1)
for k in range(1, K+1):
    pts = np.concatenate([pts, pts + 2*3.0**-k])
pts.sort()
d = np.log(2)/np.log(3)
def m(r):                                          # mass of [0, r] (x = 0 is the left end of the support)
    return np.searchsorted(pts, r, side='right')/len(pts)
def gauss_R(eps):                                  # D = 1: R = E[(X/eps)^2 w] / E[w], w = exp(-X^2/(2 eps^2))
    z2 = (pts/eps)**2; w = np.exp(-z2/2)
    return (z2*w).sum()/w.sum()
le = np.linspace(np.log(3.0**-14), np.log(3.0**-11), 241)   # three periods of log(eps), period ln 3
R = np.array([gauss_R(np.exp(t)) for t in le])
r = np.exp(le)
ratio = np.array([m(2*x)/m(x) for x in r])
P = np.array([m(x)/x**d for x in r])
sec = np.array([(np.log(m(3*x)) - np.log(m(x)))/np.log(3) for x in r])
sec2 = np.array([(np.log(m(2*x)) - np.log(m(x)))/np.log(2) for x in r])
print(f"d = log2/log3 = {d:.4f}; 2^d = {2**d:.4f}")
print(f"m(r)/r^d: {P.min():.3f} .. {P.max():.3f}  (constant iff regularly varying)")
print(f"m(2r)/m(r): {ratio.min():.3f} .. {ratio.max():.3f}  (regular variation needs -> 2^d)")
print(f"secant slope, factor 2: {sec2.min():.3f} .. {sec2.max():.3f};  factor 3: {sec.min():.4f} .. {sec.max():.4f}")
print(f"Gaussian readout R(eps): {R.min():.4f} .. {R.max():.4f}; mean over 3 periods {R.mean():.4f}")
for t in (-14, -13, -12):
    e = 3.0**t
    print(f"  eps = 3^{t}: R = {gauss_R(e):.4f}, eps = 1.7*3^{t}: R = {gauss_R(1.7*e):.4f}")
