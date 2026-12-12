import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_A_schedule.png"
cells = ["lambda=0", "fixed lambda=2", "A (schedule)"]
colors = ["#BBBBBB", "#4C72B0", "#55A868"]
names = {"full": "Full (no eviction)", "h2o": "H2O b128"}
nonterm = {"full": [157, 72, 58], "h2o": [236, 130, 104]}
acc = {"full": [133, 160, 161], "h2o": [62, 92, 102]}
p_nt = {"full": "p 0.043", "h2o": "p 0.0005"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
w = 0.26
for ax, data, title, yl in ((axes[0], nonterm, "Non-termination (of 300)", "non-terminated"),
                            (axes[1], acc, "Correct (math-verify, of 300)", "correct")):
    for j, (c, col) in enumerate(zip(cells, colors)):
        for i, m in enumerate(names):
            v = data[m][j]
            ax.bar(i + (j - 1) * w, v, w, color=col, label=c if i == 0 else None,
                   edgecolor="black" if j == 2 else None, linewidth=1.2)
            ax.text(i + (j - 1) * w, v + 3, str(v), ha="center", fontsize=8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(list(names.values()))
    ax.set_ylim(0, 270); ax.set_title(title); ax.set_ylabel(yl)
for i, m in enumerate(names):
    axes[0].text(i + 0.5 * w, nonterm[m][1] + 22, f"A vs lambda=2: {p_nt[m]}", ha="center", fontsize=7, color="gray")
axes[0].legend(fontsize=8)
fig.suptitle("Linear schedule (lambda = 0.25 x k, max 8), 300 items: fewer non-terminations than fixed lambda=2, same accuracy", fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved:", out)
