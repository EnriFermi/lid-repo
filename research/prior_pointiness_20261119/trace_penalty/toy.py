"""Toy priors with an exactly known posterior: a finite set of equally weighted atoms X (K, D).
y = x + lam z;  posterior weights w_k(y) = softmax_k(-||y - x_k||^2 / (2 lam^2));
q(y) = sum_k w_k x_k;  Cov[x|y] = sum_k w_k x_k x_k^T - q q^T;  Tweedie: dq/dy = Cov / lam^2.
A curve is represented by K atoms at a uniform parameter grid (valid as a continuous-curve reference when
lam >> node spacing).  CPU, float64."""
import math, torch

f64 = torch.float64


def curve_points(theta, D, kind='circle'):
    """closed curve in the first coordinates of R^D, zero elsewhere."""
    x = torch.zeros(theta.shape[0], D, dtype=theta.dtype)
    if kind == 'circle':
        x[:, 0], x[:, 1] = theta.cos(), theta.sin()
    elif kind == 'knot':            # unit-speed-ish curve with curvature in several normal directions
        s = 1/math.sqrt(1 + 9*0.25)  # so that |dx/dtheta| = 1
        x[:, 0], x[:, 1] = theta.cos(), theta.sin()
        x[:, 2], x[:, 3] = 0.5*(3*theta).cos(), 0.5*(3*theta).sin()
        x = x*s
    return x


def curve_atoms(K, D, kind='circle'):
    th = (torch.arange(K, dtype=f64) + 0.5)*(2*math.pi/K)
    return curve_points(th, D, kind)


def skew_atoms(D=2, K=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(K, D, generator=g, dtype=f64)*torch.tensor([1.5, 0.6] + [0.3]*(D - 2), dtype=f64)


def post_w(X, y, lam):
    """posterior weights (n, K); lam scalar or (n,)."""
    lam = torch.as_tensor(lam, dtype=y.dtype)
    d2 = (y*y).sum(-1, keepdim=True) - 2*y@X.T + (X*X).sum(-1)
    return torch.softmax(-d2/(2*(lam*lam).reshape(-1, 1) if lam.ndim else 2*lam*lam), -1)


def q_exact(X, y, lam):
    return post_w(X, y, lam)@X


def moments(X, y, lam, chunk=4096):
    """q (n, D), trace of Cov/lam^2 (n,), Full = E||x - y||^2/lam^2 (n,)."""
    qs, trs, fulls = [], [], []
    lam_t = torch.as_tensor(lam, dtype=y.dtype)
    for a in range(0, len(y), chunk):
        yy = y[a:a+chunk]; l = lam_t[a:a+chunk] if lam_t.ndim else lam_t
        w = post_w(X, yy, l); q = w@X
        ex2 = w@(X*X).sum(-1)
        l2 = l*l
        tr = (ex2 - (q*q).sum(-1))/l2
        full = (ex2 - 2*(q*yy).sum(-1) + (yy*yy).sum(-1))/l2
        qs.append(q); trs.append(tr); fulls.append(full)
    return torch.cat(qs), torch.cat(trs), torch.cat(fulls)


def cov_over_lam2(X, y1, lam):
    """full matrix Cov[x|y]/lam^2 for a single y (D,)."""
    w = post_w(X, y1[None], lam)[0]; q = w@X
    return ((X*w[:, None]).T@X - torch.outer(q, q))/lam**2
