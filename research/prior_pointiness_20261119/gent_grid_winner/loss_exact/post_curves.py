"""Exact posterior moments for the two curve tasks (spiral, spaghetti) at generic noisy points: midpoint rule over the
curve parameter, restricted to where the kernel is within e^-60 of its value at the nearest curve point.

  spiral    : tau ~ U[1, 100],    X = (sin tau^2 / tau, cos tau^2 / tau)      (polar radius 1/tau, polar angle tau^2)
  spaghetti : th ~ U[0, 2 pi),    X_i = sin((i + 2) th), i = 0..19
Node spacing (arclength) <= H * sqrt(core), core = one-nat increment of |y' - x|^2 at the nearest point (common.Src.window),
and in parameter <= the cap below (curve resolved).  Each routine returns the moments of the full rule and of the rule on
every second node (error estimate |fine - coarse|, conservative).

Spiral window: an upper bound on the nearest squared distance from the curve points on the ray through y'_A (polar angle
alpha_y: tau_m = sqrt(alpha_y + 2 pi m), the three turns nearest in radius) and the two end points; in-plane window radius
R_A = sqrt(W2 - rest); nodes only on the parameter intervals that can lie within R_A: the annulus |1/tau - rho_y| <= R_A and,
when R_A < rho_y / 2, on each turn only the arc with polar angle within arcsin(R_A / rho_y) of alpha_y.
Spaghetti window: distances to a coarse grid of 2^17 parameter nodes (upper bound on the nearest distance), then cells whose
centre is within R_A + (half the cell's arclength) of y'_A are refined to the required spacing (power-of-two subdivision of
the coarse cells; the coarse grid itself when it is already fine enough).
"""
import math

import numpy as np

H = 0.4
SPIRAL_DTAU_CAP = 99/200_000           # >= 63 nodes per turn at tau = 100 (turn period pi / tau in tau)
SPAG_NC = 2**17
SPAG_SPEED = 57.6                       # |dX/dth| <= sqrt(sum_{k=2}^{21} k^2) = 57.53


def _moments(w, x, dA, d2A, d2, gam):
    return np.array([*(w@x), w@d2A, w@gam, *((w*gam)@dA), w@(d2*gam*gam)])


def _weights(lw, d2):
    """normalised weights; if no node carries weight (ball kernel thinner than the node spacing: posterior = the nearest
    node to within that spacing), all weight on the nearest node."""
    mx = lw.max()
    if not np.isfinite(mx):
        w = np.zeros_like(lw); w[int(d2.argmin())] = 1.0
        return w
    w = np.exp(lw-mx)
    return w/w.sum()


def _unpack(M, a):
    return dict(m=M[:, :a], v2=M[:, a], g0=M[:, a+1], g1=M[:, a+2:2*a+2], g2=M[:, 2*a+2])


def _eval(src, x, wts, yA, rest, lam):
    dA = x-yA
    d2A = (dA*dA).sum(1)
    d2 = d2A+rest
    z2 = d2/lam**2
    with np.errstate(divide='ignore'):
        lw = np.log(wts)+src.logf_z2(z2)
    out = []
    gam = src.gamma_z2(z2)
    for sel in (slice(None), slice(0, None, 2)):
        out.append(_moments(_weights(lw[sel], d2[sel]), x[sel], dA[sel], d2A[sel], d2[sel], gam[sel]))
    return out


def spiral(src, yr, lam, h=H, cap=SPIRAL_DTAU_CAP):
    B = len(yr)
    a = 2
    fine = np.zeros((B, 2*a+3)); coarse = np.zeros_like(fine); nodes = np.zeros(B, dtype=np.int64)
    for i in range(B):
        y0, y1 = yr[i, 0], yr[i, 1]
        rest = float((yr[i, 2:]**2).sum()); l = lam[i]
        rho = math.hypot(y0, y1); al = math.atan2(y0, y1) % (2*math.pi)
        ty = min(max(1/max(rho, 1e-300), 1.0), 100.0)
        mlo = math.ceil((1-al)/(2*math.pi)); mhi = math.floor((1e4-al)/(2*math.pi))
        ms = int(round((ty*ty-al)/(2*math.pi)))
        cand = [1.0, 100.0]+[math.sqrt(al+2*math.pi*m) for m in range(ms-1, ms+2) if mlo <= m <= mhi]
        cand = np.array(cand)
        cx = np.stack([np.sin(cand**2)/cand, np.cos(cand**2)/cand], 1)
        d2min = float((((cx-[y0, y1])**2).sum(1)).min())+rest
        W2, core = src.window(np.array(d2min), l)
        if src.ball:
            core = max(float(core), (1e-3*l*src.s)**2)
        RA = math.sqrt(max(float(W2)-rest, 0.0))
        dtau = min(h*math.sqrt(float(core))/2.24, cap)
        tlo = max(1.0, 1/(rho+RA)); thi = 100.0 if rho-RA <= 0.01 else min(100.0, 1/(rho-RA))
        if RA < 0.5*rho and thi > tlo:
            da = math.asin(min(RA/rho, 1.0))*1.05+2*100*dtau
            m0 = math.floor((tlo*tlo-al-da)/(2*math.pi)); m1 = math.ceil((thi*thi-al+da)/(2*math.pi))
            m = np.arange(m0, m1+1)
            lo = np.sqrt(np.maximum(al-da+2*math.pi*m, 0)); hi = np.sqrt(np.maximum(al+da+2*math.pi*m, 0))
            lo = np.maximum(lo, tlo); hi = np.minimum(hi, thi)
            keep = hi > lo
            lo, hi = lo[keep], hi[keep]
        else:
            lo, hi = np.array([tlo]), np.array([max(thi, tlo)])
        n = np.maximum(2*np.ceil((hi-lo)/dtau/2).astype(np.int64), 2)
        step = (hi-lo)/n
        start = np.repeat(lo, n); st = np.repeat(step, n)
        k = np.arange(n.sum())-np.repeat(np.cumsum(n)-n, n)
        tau = start+(k+0.5)*st
        x = np.stack([np.sin(tau*tau)/tau, np.cos(tau*tau)/tau], 1)
        f, c = _eval(src, x, st, np.array([y0, y1]), rest, l)
        fine[i], coarse[i], nodes[i] = f, c, len(tau)
    return _unpack(fine, a), _unpack(coarse, a), nodes


class Spaghetti:
    def __init__(self, nc=SPAG_NC):
        th = (np.arange(nc)+0.5)*(2*math.pi/nc)
        self.th = th
        self.C = np.sin(np.outer(th, np.arange(2, 22)))
        self.C2 = (self.C*self.C).sum(1)
        self.dth = 2*math.pi/nc

    def __call__(self, src, yr, lam, h=H, cap=2*math.pi/100_000, msub_max=2**12, chunk=128):
        B = len(yr); a = 20
        fine = np.zeros((B, 2*a+3)); coarse = np.zeros_like(fine); nodes = np.zeros(B, dtype=np.int64)
        ks = np.arange(2, 22)
        half_arc = SPAG_SPEED*self.dth/2
        for c0 in range(0, B, chunk):
            yA = yr[c0:c0+chunk, :a]
            d2c = np.maximum((yA*yA).sum(1)[:, None]-2*yA@self.C.T+self.C2[None], 0.0)
            for jj in range(len(yA)):
                i = c0+jj
                rest = float((yr[i, a:]**2).sum()); l = lam[i]
                dc = d2c[jj]
                d2min = float(dc.min())+rest
                W2, core = src.window(np.array(d2min), l)
                if src.ball:
                    core = max(float(core), (1e-3*l*src.s)**2)
                W2 = float(W2); RA2 = max(W2-rest, 0.0)
                dth_f = min(h*math.sqrt(float(core))/SPAG_SPEED, cap)
                if dth_f >= self.dth:
                    sel = np.nonzero(dc <= RA2)[0]
                    if len(sel) < 2:
                        sel = np.argsort(dc)[:2]
                    sel = np.sort(sel)
                    th = self.th[sel]; wts = np.full(len(sel), self.dth); x = self.C[sel]
                    # every-second-node rule = the 2^16 grid: keep nodes of one parity only
                    par = sel % 2 == 0
                    order = np.concatenate([np.nonzero(par)[0], np.nonzero(~par)[0]])
                    neven = int(par.sum())
                    x, wts = x[order], wts[order]
                    f, cc = self._eval_parity(src, x, wts, yr[i, :a], rest, l, neven)
                else:
                    msub = 2**int(math.ceil(math.log2(self.dth/dth_f)))
                    msub = min(msub, msub_max)
                    sel = np.nonzero(np.sqrt(dc) <= math.sqrt(RA2)+half_arc)[0]
                    if len(sel) == 0:
                        sel = np.array([int(dc.argmin())])
                    kk = np.arange(msub)
                    th = (self.th[sel][:, None]-self.dth/2+(kk[None]+0.5)*self.dth/msub).ravel()
                    x = np.sin(np.outer(th, ks))
                    wts = np.full(len(th), self.dth/msub)
                    f, cc = _eval(src, x, wts, yr[i, :a], rest, l)
                fine[i], coarse[i], nodes[i] = f, cc, len(th)
        return _unpack(fine, a), _unpack(coarse, a), nodes

    @staticmethod
    def _eval_parity(src, x, wts, yA, rest, lam, neven):
        dA = x-yA
        d2A = (dA*dA).sum(1); d2 = d2A+rest; z2 = d2/lam**2
        with np.errstate(divide='ignore'):
            lw = np.log(wts)+src.logf_z2(z2)
        gam = src.gamma_z2(z2)
        out = []
        for sel in (slice(None), slice(0, max(neven, 1))):
            out.append(_moments(_weights(lw[sel], d2[sel]), x[sel], dA[sel], d2A[sel], d2[sel], gam[sel]))
        return out
