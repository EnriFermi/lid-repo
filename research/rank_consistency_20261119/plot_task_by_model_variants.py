"""Task x model rank heatmap in several colour schemes (rank 1 = darkest, higher rank = lighter).

Reads ranks_main6.csv and relative_mae_main6.csv written by rank_consistency.py.
Run: /opt/conda/bin/python3 plot_task_by_model_variants.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgb

HERE = Path(__file__).resolve().parent
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def sample(name, start, stop, n=6):
    return [colormaps[name](x) for x in np.linspace(start, stop, n)]


SCHEMES = {  # rank 1 -> rank 6, dark -> light
    "viridis": sample("viridis", 0.0, 1.0),
    "magma": sample("magma", 0.12, 0.97),
    "oranges": sample("Oranges", 0.95, 0.12),
    "greens": sample("Greens", 0.95, 0.12),
}

ranks = pd.read_csv(HERE / "ranks_main6.csv", index_col=0).T
errors = pd.read_csv(HERE / "relative_mae_main6.csv", index_col=0).T
order = ranks.mean(axis=0).sort_values(kind="stable").index
ranks, errors = ranks[order], errors[order]
n_tasks, n_models = ranks.shape
short = {"Rectified flow": "Rectified", "Logistic FM": "Logistic FM", "VP diffusion": "VP",
         "Trigonometric flow": "Trig", "VE diffusion": "VE", "t-Flow": "t-Flow"}


def luminance(colour):
    r, g, b = to_rgb(colour)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def draw(ax, colours, show_tasks, compact):
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(np.arange(0.5, n_models + 1.5), cmap.N)
    image = ax.imshow(ranks.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
    for i in range(n_tasks):
        for j in range(n_models):
            rank = ranks.iat[i, j]
            colour = "#ffffff" if luminance(colours[int(round(rank)) - 1]) < 0.45 else INK
            ax.text(j, i - (0 if compact else 0.12), f"{rank:g}", ha="center", va="center",
                    fontsize=10 if compact else 12, fontweight="bold", color=colour)
            if not compact:
                value = errors.iat[i, j]
                ax.text(j, i + 0.27, f"{value:.2f}" if value >= 0.01 else f"{value:.3f}", ha="center",
                        va="center", fontsize=7.5, color=colour)
    ax.xaxis.tick_top()
    labels = [f"{short[m]}\n{ranks[m].mean():.1f}" for m in ranks.columns] if compact else \
        [f"{m.replace(' ', chr(10), 1) if len(m) > 12 else m}\nmean {ranks[m].mean():.1f}" for m in ranks.columns]
    ax.set_xticks(range(n_models), labels, fontsize=8.5 if compact else 9.5, color=INK)
    ax.set_yticks(range(n_tasks), ranks.index if show_tasks else [""] * n_tasks, fontsize=9, color=INK)
    ax.set_xticks(np.arange(-0.5, n_models), minor=True)
    ax.set_yticks(np.arange(-0.5, n_tasks), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    for y in (6.5, 13.5):
        ax.axhline(y, color=SURFACE, lw=6)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    return image


# Comparison sheet: all schemes side by side, ranks only.
fig, axes = plt.subplots(1, len(SCHEMES), figsize=(17, 8.5), facecolor=SURFACE)
fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.03, wspace=0.08)
for k, (ax, (name, colours)) in enumerate(zip(axes, SCHEMES.items())):
    draw(ax, colours, show_tasks=(k == 0), compact=True)
    ax.set_title(f"{k + 1}. {name}", loc="left", fontsize=12, color=INK, pad=42)
fig.suptitle("Same rank heatmap in four colour schemes (rank 1 = darkest; number under model = mean rank)",
             x=0.08, ha="left", fontsize=12, color=INK)
fig.savefig(HERE / "rank_task_by_model_schemes.png", dpi=130, facecolor=SURFACE)
plt.close(fig)

# Full-size version of each scheme.
for name, colours in SCHEMES.items():
    fig, ax = plt.subplots(figsize=(9.5, 10.5), facecolor=SURFACE)
    fig.subplots_adjust(left=0.2, right=0.9, top=0.86, bottom=0.04)
    image = draw(ax, colours, show_tasks=True, compact=False)
    cax = fig.add_axes([0.92, 0.3, 0.02, 0.4])
    bar = fig.colorbar(image, cax=cax, ticks=range(1, n_models + 1))
    bar.set_label("rank inside the task (1 = lowest error)", color=INK2)
    bar.outline.set_visible(False)
    fig.suptitle("Rank of each model inside each LID-Benchmarks task\n"
                 "Full readout, supervised scale selection, test split; small number = relative MAE",
                 x=0.2, ha="left", fontsize=11.5, color=INK)
    fig.savefig(HERE / f"rank_task_by_model_{name}.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
print("ok")
