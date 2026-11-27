"""Check Gaussian small-noise coefficients by direct posterior quadrature.

These are analytic population examples, not fitted models or benchmark runs.
The density is specified relative to graph surface area; normalization cancels.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_hermitenorm

OUT = Path(__file__).resolve().parent
SCALES = np.array([0.1, 0.05, 0.025, 0.0125])
CASES = [
    ("flat_nonuniform", [0., 0.], [.6, -.3], [-1., -1.]),
    ("umbilic_paraboloid", [1., 1.], [0., 0.], [0., 0.]),
    ("unequal_convex_curvatures", [1.3, .7], [0., 0.], [0., 0.]),
    ("saddle", [1., -1.], [0., 0.], [0., 0.]),
    ("cylindrical_patch", [1., 0.], [0., 0.], [0., 0.]),
    ("density_curvature_cancellation", [1.3, .7], [.4, .2], [-.145, -.145]),
]


def evaluate(eps, curvature, gradient, log_hessian, order):
    nodes, weights = roots_hermitenorm(order)
    z = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2)
    base = np.outer(weights, weights).ravel() / (2 * np.pi)
    u = eps * z
    h = .5 * np.sum(curvature * u**2, axis=1)
    area = np.sqrt(1 + np.sum((curvature * u)**2, axis=1))
    log_density = u @ gradient + .5 * np.sum(log_hessian * u**2, axis=1)
    log_density -= .05 * np.sum(u**2, axis=1)**2
    w = base * area * np.exp(log_density - .5 * (h/eps)**2)
    w /= w.sum()
    points = np.column_stack([u, h])
    mean = w @ points
    response = float(w @ np.sum((points-mean)**2, axis=1) / eps**2)
    correction = float(mean @ mean / eps**2)
    full = float(w @ np.sum(points**2, axis=1) / eps**2)
    assert abs(response + correction - full) < 1e-12
    return np.array([response, correction, full])


def run():
    cases = []
    for name, k, g, a in CASES:
        k, g, a = map(np.array, (k, g, a))
        h2, ii2 = k.sum()**2, k @ k
        q = g @ g + h2/4
        full_coefficient = a.sum() + g @ g + ii2/2 - h2/4
        expected = np.array([full_coefficient-q, q, full_coefficient])
        values = np.array([evaluate(eps, k, g, a, 96) for eps in SCALES])
        refined = np.array([evaluate(eps, k, g, a, 144) for eps in SCALES])
        refinement_gap = float(np.max(np.abs(values-refined)))
        assert refinement_gap < 1e-11, (name, refinement_gap)
        residual = values - np.array([2, 0, 2]) - SCALES[:, None]**2*expected
        scaled_residual = residual / SCALES[:, None]**4
        # Coefficients converge at second order after dividing the error by eps^2.
        coefficient_error = np.abs(values[-1]-[2, 0, 2]-SCALES[-1]**2*expected)
        assert np.max(coefficient_error) < 50*SCALES[-1]**4, (name, coefficient_error)
        errors = np.abs(values - [2, 0, 2])
        observed_orders = np.full(3, np.nan)
        resolved = np.minimum(errors[-2], errors[-1]) > 1e-12
        observed_orders[resolved] = np.log2(errors[-2, resolved]/errors[-1, resolved])
        if name in ("umbilic_paraboloid", "density_curvature_cancellation"):
            assert 3.9 < observed_orders[2] < 4.1, observed_orders
            assert 1.9 < observed_orders[0] < 2.1, observed_orders
        if name == "cylindrical_patch":
            assert 3.9 < observed_orders[0] < 4.1, observed_orders
            assert 1.9 < observed_orders[2] < 2.1, observed_orders
        cases.append(dict(name=name,curvatures=k.tolist(),log_density_gradient=g.tolist(),
                          log_density_hessian_diagonal=a.tolist(),
                          expected_epsilon_squared_coefficients=expected.tolist(),
                          scales=SCALES.tolist(),readouts=values.tolist(),
                          remainder_divided_by_epsilon_fourth=scaled_residual.tolist(),
                          observed_orders_last_pair=[float(v) if np.isfinite(v) else None
                                                     for v in observed_orders],
                          quadrature_refinement_gap=refinement_gap))
    result=dict(status="passed",columns=["Response", "Correction", "Full"],
                dimension=2,query=[0,0,0],
                scope="Six smooth graph examples, four scales, two quadrature orders; population identities only.",
                cases=cases)
    (OUT/"rate_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = [1, 0, 4]
    titles = ["Umbilic paraboloid: leading error cancels",
              "Nonuniform plane: both errors quadratic",
              "Parabolic cylinder: correction worsens order"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True)
    for ax, idx, title in zip(axes, selected, titles):
        case = cases[idx]
        errors = np.abs(np.array(case["readouts"])[:, [0, 2]] - 2)
        for col, label, color, marker in [(0,"Response","#326ba8","o"),
                                           (1,"Full","#d9782d","s")]:
            ax.loglog(SCALES, errors[:, col], marker=marker, color=color, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Noise scale ε")
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
        ax.xaxis.set_major_locator(FixedLocator(SCALES[::-1]))
        ax.xaxis.set_major_formatter(FixedFormatter(["0.0125", "0.025", "0.05", "0.1"]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="both", alpha=.2)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Absolute LID error (true d = 2)")
    fig.suptitle("Exact posterior under Gaussian noise on smooth graphs without boundary", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT/"rates.png", dpi=180)
    fig.savefig(OUT/"rates.pdf")
    plt.close(fig)
    print(json.dumps({"status":"passed","cases":[
        {"name":c["name"],"coefficients":c["expected_epsilon_squared_coefficients"],
         "orders":c["observed_orders_last_pair"]} for c in cases]},indent=2))


if __name__ == "__main__":
    run()
