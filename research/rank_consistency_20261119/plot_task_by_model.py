"""Heatmap task x model of the rank inside each task, viridis: rank 1 (lowest error) = lightest (yellow),
rank 6 = darkest (purple).

Reads ranks_main6.csv and relative_mae_main6.csv written by rank_consistency.py.
Run: /opt/conda/bin/python3 plot_task_by_model.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = Path(__file__).resolve().parent
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
from matplotlib import colormaps
from matplotlib.colors import to_rgb
COLOURS = [colormaps["viridis"](x) for x in np.linspace(1.0, 0.0, 6)]  # rank 1 -> 6, light -> dark

ranks = pd.read_csv(HERE / "ranks_main6.csv", index_col=0).T  # rows = tasks, columns = models
errors = pd.read_csv(HERE / "relative_mae_main6.csv", index_col=0).T
order = ranks.mean(axis=0).sort_values(kind="stable").index
ranks, errors = ranks[order], errors[order]
n_tasks, n_models = ranks.shape

fig, ax = plt.subplots(figsize=(9.5, 10.5), facecolor=SURFACE)
fig.subplots_adjust(left=0.2, right=0.9, top=0.86, bottom=0.04)
cmap = ListedColormap(COLOURS[:n_models])
norm = BoundaryNorm(np.arange(0.5, n_models + 1.5), cmap.N)
image = ax.imshow(ranks.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
for i in range(n_tasks):
    for j in range(n_models):
        rank = ranks.iat[i, j]
        r, g, b = to_rgb(COLOURS[int(round(rank)) - 1])
        colour = "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK
        ax.text(j, i - 0.12, f"{rank:g}", ha="center", va="center", fontsize=12, fontweight="bold", color=colour)
        ax.text(j, i + 0.27, (f"{errors.iat[i, j]:.2f}" if errors.iat[i, j] >= 0.01 else f"{errors.iat[i, j]:.3f}"), ha="center", va="center", fontsize=7.5, color=colour)

ax.xaxis.tick_top()
ax.set_xticks(range(n_models),
              [f"{name.replace(' ', chr(10), 1) if len(name) > 12 else name}\nmean {ranks[name].mean():.1f}"
               for name in ranks.columns], fontsize=9.5, color=INK)
ax.set_yticks(range(n_tasks), ranks.index, fontsize=9.5, color=INK)
ax.set_xticks(np.arange(-0.5, n_models), minor=True)
ax.set_yticks(np.arange(-0.5, n_tasks), minor=True)
ax.grid(which="minor", color=SURFACE, lw=2)
for y in (6.5, 13.5):  # Coef | IDR | Arrows
    ax.axhline(y, color=SURFACE, lw=6)
ax.tick_params(which="both", length=0)
for side in ax.spines.values():
    side.set_visible(False)

cax = fig.add_axes([0.92, 0.3, 0.02, 0.4])
bar = fig.colorbar(image, cax=cax, ticks=range(1, n_models + 1))
bar.set_label("rank inside the task (1 = lowest error, lightest)", color=INK2)
bar.outline.set_visible(False)
fig.suptitle("Rank of each model inside each LID-Benchmarks task\n"
             "Full readout, supervised scale selection, test split; small number = relative MAE",
             x=0.2, ha="left", fontsize=11.5, color=INK)
fig.savefig(HERE / "rank_task_by_model.png", dpi=150, facecolor=SURFACE)
print(HERE / "rank_task_by_model.png")
