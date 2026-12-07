import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_A_schedule.png"
cells = ["λ=0", "λ=2", "λ=4", "schedule"]
colors = ["#BBBBBB", "#4C72B0", "#8172B3", "#55A868"]
names = {"full": "Full (no eviction)", "h2o": "H2O b128"}
nonterm = {"full": [49, 23, 15, 17], "h2o": [79, 44, 32, 36]}
acc = {"full": [45, 54, 47, 55], "h2o": [20, 30, 32, 34]}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
w = 0.2
for ax, data, title, yl in ((axes[0], nonterm, "Non-termination (of 100)", "non-terminated"),
                            (axes[1], acc, "Accuracy (math-verify, of 100)", "correct")):
    for j, (c, col) in enumerate(zip(cells, colors)):
        for i, m in enumerate(names):
            v = data[m][j]
            ax.bar(i + (j - 1.5) * w, v, w, color=col, label=c if i == 0 else None,
                   edgecolor="black" if c == "schedule" else None, linewidth=1.2)
            ax.text(i + (j - 1.5) * w, v + 1, str(v), ha="center", fontsize=8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(list(names.values()))
    ax.set_ylim(0, 90); ax.set_title(title); ax.set_ylabel(yl)
axes[0].legend(fontsize=8)
fig.suptitle("Linear schedule λ = min(0.25·k, 8): non-termination near λ=4, accuracy at or above λ=2 (seed 42)", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved:", out)
