"""Task x readout rank heatmap: Full and Response of the six diffusion/FM models (12 columns).

Ranks are taken among all 12 readouts inside each task (1 = lowest relative MAE). Response uses the scale that
supervised holdout selection chose for Full of the same checkpoint (readout_scale_rule =
reuse_primary_holdout_scale), so a Full/Response pair shares one model and one scale.
Colours: viridis, rank 1 = lightest (yellow), rank 12 = darkest (purple).
Run: /opt/conda/bin/python3 plot_task_by_readout.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgb

from rank_consistency import load, error_matrix, MAIN, SUPERVISED

HERE = Path(__file__).resolve().parent
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
SHORT = {"VP diffusion": "VP", "VE diffusion": "VE", "Rectified flow": "Rectified",
         "Trigonometric flow": "Trig", "t-Flow": "t-Flow", "Logistic FM": "Logistic FM"}

recipes = []
for variant, _, label in MAIN:
    recipes += [(variant, "full", f"{label} | Full"), (variant, "response", f"{label} | Response")]
matrix, columns = error_matrix(load(SUPERVISED), recipes)
ranks = np.column_stack([rankdata(matrix[:, j]) for j in range(matrix.shape[1])])  # readouts x tasks
labels = [r[2] for r in recipes]
tasks = [c.replace("\n", " ") for c in columns]
pd.DataFrame(ranks.T, index=tasks, columns=labels).to_csv(HERE / "ranks_full_response.csv")
pd.DataFrame(matrix.T, index=tasks, columns=labels).to_csv(HERE / "relative_mae_full_response.csv")

# Order model pairs by the mean rank of their Full column; Full first, Response next to it.
full_mean = {labels[i].split(" | ")[0]: ranks[i].mean() for i in range(0, len(labels), 2)}
models = sorted(full_mean, key=full_mean.get)
order = [labels.index(f"{m} | {kind}") for m in models for kind in ("Full", "Response")]
R, E = ranks[order].T, matrix[order].T  # tasks x readouts
names = [labels[i] for i in order]
n_tasks, n_cols = R.shape

colours = [colormaps["viridis"](x) for x in np.linspace(1.0, 0.0, n_cols)]
cmap = ListedColormap(colours)
norm = BoundaryNorm(np.arange(0.5, n_cols + 1.5), cmap.N)
fig, ax = plt.subplots(figsize=(15, 11), facecolor=SURFACE)
fig.subplots_adjust(left=0.12, right=0.92, top=0.84, bottom=0.03)
image = ax.imshow(R, cmap=cmap, norm=norm, aspect="auto")
for i in range(n_tasks):
    for j in range(n_cols):
        r, g, b = to_rgb(colours[int(round(R[i, j])) - 1])
        colour = "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK
        ax.text(j, i - 0.12, f"{R[i, j]:g}", ha="center", va="center", fontsize=11, fontweight="bold", color=colour)
        ax.text(j, i + 0.27, f"{E[i, j]:.2f}" if E[i, j] >= 0.01 else f"{E[i, j]:.3f}", ha="center",
                va="center", fontsize=7, color=colour)
ax.xaxis.tick_top()
ax.set_xticks(range(n_cols), [f"{SHORT[n.split(' | ')[0]]}\n{n.split(' | ')[1]}\nmean {R[:, j].mean():.1f}"
                              for j, n in enumerate(names)], fontsize=9, color=INK)
ax.set_yticks(range(n_tasks), tasks, fontsize=9.5, color=INK)
ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
ax.set_yticks(np.arange(-0.5, n_tasks), minor=True)
ax.grid(which="minor", color=SURFACE, lw=2)
for x in np.arange(1.5, n_cols - 1, 2):  # gap between models
    ax.axvline(x, color=SURFACE, lw=7)
for y in (6.5, 13.5):  # Coef | IDR | Arrows
    ax.axhline(y, color=SURFACE, lw=7)
ax.tick_params(which="both", length=0)
for side in ax.spines.values():
    side.set_visible(False)
cax = fig.add_axes([0.935, 0.25, 0.015, 0.5])
bar = fig.colorbar(image, cax=cax, ticks=range(1, n_cols + 1))
bar.set_label("rank among the 12 readouts inside the task (1 = lowest error, lightest)", color=INK2)
bar.outline.set_visible(False)
fig.suptitle("Rank of each readout inside each LID-Benchmarks task: Full and Response of six diffusion/FM models\n"
             "Supervised scale selection on Full, Response at the same scale; test split; small number = relative MAE",
             x=0.12, ha="left", fontsize=11.5, color=INK)
fig.savefig(HERE / "rank_task_by_readout.png", dpi=150, facecolor=SURFACE)
print(HERE / "rank_task_by_readout.png")
print(pd.Series(R.mean(axis=0), index=names).round(2).to_string())
wins = (E[:, 1::2] < E[:, 0::2]).sum(axis=0)
print("Response better than Full (tasks out of 15):", dict(zip(models, wins.tolist())))
