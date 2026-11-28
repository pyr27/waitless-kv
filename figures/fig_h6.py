import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_h6.png"
lams = [0, 0.5, 1, 2, 4, 8, 16]
names = {"full": "Full (no eviction)", "h2o": "H2O b128", "random": "Random b128"}
colors = {"full": "#55A868", "h2o": "#4C72B0", "random": "#DD8452"}
nonterm = {"full": [49, 49, 33, 23, 15, 14, 14], "h2o": [79, 73, 66, 44, 32, 28, 29], "random": [81, 70, 66, 58, 51, 47, 49]}
acc = {"full": [45, 47, 54, 54, 47, 51, 51], "h2o": [20, 22, 23, 30, 32, 34, 35], "random": [29, 27, 28, 29, 39, 29, 29]}
ent = {"full": [17.23, 13.99, 9.28, 4.84, 1.06, 0.07, 0.0], "h2o": [11.43, 9.27, 6.98, 3.91, 1.10, 0.03, 0.0],
       "random": [13.58, 10.24, 7.20, 3.37, 0.74, 0.01, 0.0]}

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, data, title, yl in ((axes[0], nonterm, "Non-termination (of 100)", "non-terminated"),
                            (axes[1], acc, "Accuracy (math-verify, of 100)", "correct"),
                            (axes[2], ent, "Re-reasoning entries per 1k tokens", "entries / 1k tokens")):
    ax.axvspan(3.7, 5.3, color="gray", alpha=0.12)
    for m in names:
        ax.plot(range(len(lams)), data[m], "o-", color=colors[m], label=names[m])
    ax.set_xticks(range(len(lams))); ax.set_xticklabels([str(l) for l in lams])
    ax.set_xlabel("penalty strength λ"); ax.set_title(title); ax.set_ylabel(yl)
axes[0].legend(fontsize=8)
fig.suptitle("Non-termination stops falling at λ=4–8, where hesitation tokens have nearly disappeared (shaded: λ 4–8)", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved:", out)
