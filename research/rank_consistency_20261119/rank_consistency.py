"""Rank consistency of diffusion and flow-matching LID readouts across LID-Benchmarks tasks.

Source numbers are the ones behind Table 1 (tab:cross-family) of the submitted paper:
paper/unified_results.csv (September 16 campaign) and paper/logistic_fm_results.csv,
filtered with the same helpers as the table (supervised source-train holdout selection, test split).

Per task the error is the relative MAE of the cell, mae / |mean true LID|, exactly as in the paper.
Inside one task this is MAE divided by a constant, so the ranking equals the MAE ranking.
Run: /opt/conda/bin/python3 rank_consistency.py
"""
from pathlib import Path
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper"
sys.path.insert(0, str(PAPER))
from check_cross_family_table import _benchmark_track, SUPERVISED, POINTWISE  # noqa: E402

GEOMETRIES = [  # (dataset id, short name) in the paper's suite order
    ("e1_spiral_pca", "Spiral"),
    ("e2_uniform_pca", "Uniform"),
    ("e6_exp_pca", "Funnel"),
    ("e7_crescent_moon_radius3.0", "Moon"),
    ("e8_gaussian4_pca", "Gaussians"),
    ("e8_spaghetti_pca", "Spaghetti"),
    ("e8_sphere4_pca", "Spheres"),
]
MAIN = [  # diffusion and flow-matching rows of Table 1, primary (Full) readout
    ("vp_diffusion", "full", "VP diffusion"),
    ("ve_diffusion", "full", "VE diffusion"),
    ("rectified_flow", "full", "Rectified flow"),
    ("direct_vp_trigonometric_flow", "full", "Trigonometric flow"),
    ("t_flowmatching", "full", "t-Flow"),
    ("logistic_flowmatching", "full", "Logistic FM"),
]
RESPONSES = [
    ("vp_diffusion", "response", "VP diffusion (resp.)"),
    ("rectified_flow", "response", "Rectified flow (resp.)"),
    ("t_flowmatching", "response", "t-Flow (resp.)"),
    ("logistic_flowmatching", "response", "Logistic FM (resp.)"),
]
CONTROLS = [
    ("direct_log_noise_affine_flow", "full", "Log-noise velocity ctrl"),
    ("posterior_log_noise_affine_flow", "full", "Log-noise posterior ctrl"),
    ("posterior_rectified_flow", "full", "Rectified posterior ctrl"),
    ("posterior_vp_trigonometric_flow", "full", "VP posterior ctrl"),
]


def load(protocol):
    frames = [_benchmark_track(pd.read_csv(PAPER / name), protocol)
              for name in ("unified_results.csv", "logistic_fm_results.csv")]
    data = pd.concat(frames, ignore_index=True)
    data = data[(data["split"] == "test") & (data["analysis"] == "known_lid")].copy()
    data["truth"] = data["mean"] - data["bias"]
    data["relative_mae"] = data["mae"] / data["truth"].abs()
    return data


def error_matrix(data, recipes):
    tasks, columns = [], []
    for representation, tag in (("coefficients", "Coef"), ("dataset", "IDR")):
        for dataset, name in GEOMETRIES:
            tasks.append((dataset, representation))
            columns.append(f"{name}\n{tag}")
    tasks.append(("e2_arrows", "dataset"))
    columns.append("Arrows")
    matrix = np.full((len(recipes), len(tasks)), np.nan)
    for i, (variant, readout, _) in enumerate(recipes):
        for j, (dataset, representation) in enumerate(tasks):
            row = data[(data.model_variant == variant) & (data.readout == readout)
                       & (data.dataset == dataset) & (data.representation == representation)]
            if len(row) != 1:
                raise AssertionError(f"{variant}/{readout}/{dataset}/{representation}: {len(row)} rows")
            matrix[i, j] = row.iloc[0]["relative_mae"]
    if not np.isfinite(matrix).all():
        raise AssertionError("non-finite error in matrix")
    return matrix, columns


def kendall_w(ranks):
    """Kendall's W for an (objects x judges) rank matrix, with tie correction."""
    m_objects, n_judges = ranks.shape
    sums = ranks.sum(axis=1)
    s = ((sums - sums.mean()) ** 2).sum()
    ties = 0.0
    for j in range(n_judges):
        _, counts = np.unique(ranks[:, j], return_counts=True)
        ties += (counts ** 3 - counts).sum()
    return 12 * s / (n_judges ** 2 * (m_objects ** 3 - m_objects) - n_judges * ties)


def w_permutation_p(ranks, draws=20000, seed=0):
    """P(W_perm >= W_obs), where W_perm uses an independent uniform random permutation of each
    task's ranks (the null hypothesis: tasks rank the models independently)."""
    rng = np.random.default_rng(seed)
    observed = kendall_w(ranks)
    hits = 0
    for _ in range(draws):
        shuffled = np.column_stack([rng.permutation(ranks[:, j]) for j in range(ranks.shape[1])])
        hits += kendall_w(shuffled) >= observed - 1e-12
    return (hits + 1) / (draws + 1)


def summary(matrix, labels):
    ranks = np.column_stack([rankdata(matrix[:, j]) for j in range(matrix.shape[1])])
    rho = np.array([[spearmanr(ranks[:, a], ranks[:, b])[0] for b in range(ranks.shape[1])]
                    for a in range(ranks.shape[1])])
    off = rho[~np.eye(len(rho), dtype=bool)]
    return ranks, rho, {
        "models": labels,
        "kendall_w": kendall_w(ranks),
        "w_permutation_p": w_permutation_p(ranks),
        "mean_pairwise_spearman": float(off.mean()),
        "share_pairs_rho_negative": float((off < 0).mean()),
        "mean_rank": dict(zip(labels, ranks.mean(axis=1).round(2).tolist())),
        "rank_sd": dict(zip(labels, ranks.std(axis=1).round(2).tolist())),
    }


def block_stats(ranks):
    coef, idr = ranks[:, :7], ranks[:, 7:14]
    same_geometry = [spearmanr(coef[:, k], idr[:, k])[0] for k in range(7)]
    return {
        "kendall_w_coef_only": kendall_w(coef),
        "kendall_w_idr_only": kendall_w(idr),
        "spearman_coef_vs_idr_same_geometry": dict(zip([g for _, g in GEOMETRIES],
                                                       np.round(same_geometry, 3).tolist())),
        "spearman_mean_rank_coef_vs_idr": float(spearmanr(coef.mean(1), idr.mean(1))[0]),
        "spearman_mean_rank_idr_vs_arrows": float(spearmanr(idr.mean(1), ranks[:, 14])[0]),
    }


INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
BLUES = ["#104281", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]


def plot(matrix, ranks, rho, columns, labels, stats, path):
    order = np.argsort(ranks.mean(axis=1), kind="stable")
    matrix, ranks, labels = matrix[order], ranks[order], [labels[i] for i in order]
    m = len(labels)
    fig = plt.figure(figsize=(15, 15.5), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, height_ratios=[m * 0.62 + 1.2, 10.5], width_ratios=[40, 1],
                            hspace=0.32, wspace=0.03, left=0.17, right=0.94, top=0.92, bottom=0.07)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})

    # Panel A: rank of each model inside each task.
    ax = fig.add_subplot(grid[0, 0])
    cmap = ListedColormap(BLUES[:m] if m <= 6 else
                          LinearSegmentedColormap.from_list("b", BLUES)(np.linspace(0, 1, m)))
    norm = BoundaryNorm(np.arange(0.5, m + 1.5), cmap.N)
    image = ax.imshow(ranks, cmap=cmap, norm=norm, aspect="auto")
    for i in range(m):
        for j in range(ranks.shape[1]):
            dark = ranks[i, j] <= m / 2
            colour = "#ffffff" if dark else INK
            rank_text = f"{ranks[i, j]:g}"
            ax.text(j, i - 0.13, rank_text, ha="center", va="center", fontsize=12,
                    fontweight="bold", color=colour)
            ax.text(j, i + 0.25, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color=colour)
    ax.set_yticks(range(m), [f"{lab}  (mean {ranks[i].mean():.1f})" for i, lab in enumerate(labels)])
    ax.set_xticks(range(len(columns)), columns, fontsize=8.5)
    for x in (6.5, 13.5):
        ax.axvline(x, color=SURFACE, lw=4)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, m), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("A. Rank inside each task (1 = lowest error); small number = relative MAE",
                 loc="left", fontsize=12, color=INK, pad=10)
    cax = fig.add_subplot(grid[0, 1])
    bar = fig.colorbar(image, cax=cax, ticks=range(1, m + 1))
    bar.set_label("rank", color=INK2)
    bar.outline.set_visible(False)

    # Panel B: Spearman correlation between the model rankings of two tasks.
    ax = fig.add_subplot(grid[1, 0])
    diverging = LinearSegmentedColormap.from_list("rg", ["#c22f2f", "#e34948", "#f0efec", "#3987e5", "#104281"])
    image = ax.imshow(rho, cmap=diverging, vmin=-1, vmax=1, aspect="equal")
    names = [c.replace("\n", " ") for c in columns]
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(names)), names, fontsize=8.5)
    for x in (6.5, 13.5):
        ax.axvline(x, color=INK, lw=1.2)
        ax.axhline(x, color=INK, lw=1.2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("B. Spearman correlation of the model rankings between two tasks",
                 loc="left", fontsize=12, color=INK, pad=10)
    cax = fig.add_subplot(grid[1, 1])
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Spearman rho", color=INK2)
    bar.outline.set_visible(False)

    fig.suptitle(
        f"Diffusion and flow-matching LID readouts on LID-Benchmarks, supervised scale selection, test split\n"
        f"Kendall's W = {stats['kendall_w']:.2f} (permutation p = {stats['w_permutation_p']:.4f}), "
        f"mean pairwise rho = {stats['mean_pairwise_spearman']:.2f}",
        x=0.17, ha="left", fontsize=12.5, color=INK)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    results = {}
    data = load(SUPERVISED)
    sets = {
        "main6_full": MAIN,
        "main5_full_without_tflow": [r for r in MAIN if r[0] != "t_flowmatching"],
        "main6_full_plus_4_responses": MAIN + RESPONSES,
        "main6_full_plus_4_fm_controls": MAIN + CONTROLS,
    }
    for key, recipes in sets.items():
        matrix, columns = error_matrix(data, recipes)
        labels = [r[2] for r in recipes]
        ranks, rho, stats = summary(matrix, labels)
        stats.update(block_stats(ranks))
        results[key] = stats
        if key == "main6_full":
            plot(matrix, ranks, rho, columns, labels, stats, HERE / "rank_consistency_main6.png")
            pd.DataFrame(matrix, index=labels, columns=[c.replace("\n", " ") for c in columns]).to_csv(
                HERE / "relative_mae_main6.csv")
            pd.DataFrame(ranks, index=labels, columns=[c.replace("\n", " ") for c in columns]).to_csv(
                HERE / "ranks_main6.csv")
        if key == "main6_full_plus_4_responses":
            plot(matrix, ranks, rho, columns, labels, stats, HERE / "rank_consistency_with_responses.png")
    (HERE / "rank_consistency.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
