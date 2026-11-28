import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_h1.png"
budgets = ["128", "256", "512"]
panels = [
    ("Cap 8192", 49, {"H2O": [79, 79, 73], "Random": [81, 65, 65]}, []),
    ("Cap 4096 (on-device)", 69, {"H2O": [89, 91, 86], "Random": [84, 71, 74]}, [("Random", 1), ("Random", 2)]),
]
colors = {"H2O": "#4C72B0", "Random": "#DD8452"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (title, full, data, ns) in zip(axes, panels):
    for m, ys in data.items():
        ax.plot(range(3), ys, "o-", color=colors[m], label=m)
    for m, i in ns:
        ax.annotate("n.s.", (i, data[m][i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="gray")
    ax.axhline(full, ls="--", c="gray", lw=1)
    ax.text(-0.25, full + 1.5, f"full {full}", fontsize=8, c="gray")
    ax.set_xticks(range(3)); ax.set_xticklabels(budgets)
    ax.set_xlim(-0.3, 2.3); ax.set_ylim(30, 100)
    ax.set_xlabel("eviction budget (tokens kept)"); ax.set_title(title)
axes[0].set_ylabel("Non-terminated samples (of 100)")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("KV cache eviction raises non-termination over full cache (seed 42, MATH-500 100 problems)", fontsize=11)
fig.text(0.5, 0.005, "n.s. = McNemar one-sided p ≥ 0.05 vs full; all others p < 0.01", ha="center", fontsize=8, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out, dpi=200)
print("saved:", out)
