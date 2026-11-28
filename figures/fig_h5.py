"""H5 figure: non-termination count by eviction budget, method and penalty strength.
Numbers are the paired results in results/h5/h5_results.md (seed 42, 100 problems, cap 8192).
Usage: python fig_h5.py [out.png]
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_h5.png"
BUDGETS = ["128", "256", "512"]
NONTERM = {  # method -> lambda -> [b128, b256, b512]
    "H2O":    {0: [79, 79, 73], 1: [66, 53, 45], 2: [44, 38, 31]},
    "Random": {0: [81, 65, 65], 1: [66, 46, 33], 2: [58, 33, 17]},
}
FULL = {0: 49, 1: 33, 2: 23}          # no eviction, same lambda
STYLE = {0: ("#84b9f3", "o"), 1: ("#257de0", "s"), 2: ("#0e3d7e", "D")}  # one hue, light -> dark
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
XF = 3.35                              # x position of the no-eviction reference

for ax, (method, by_lam) in zip(axes, NONTERM.items()):
    for lam, ys in by_lam.items():
        color, marker = STYLE[lam]
        ax.plot(range(3), ys, color=color, marker=marker, lw=2, ms=8,
                mec="white", mew=1.5, label=f"λ = {lam}", zorder=3)
        ax.plot([XF], [FULL[lam]], color=color, marker=marker, ms=8, ls="none",
                mec="white", mew=1.5, zorder=3)
        if lam in (0, 2):              # label the before/after values only
            for x, y in list(enumerate(ys)) + [(XF, FULL[lam])]:
                ax.annotate(str(y), (x, y), textcoords="offset points",
                            xytext=(0, 9 if lam == 0 else -15), ha="center",
                            fontsize=9, color=INK)
    ax.axvline(2.675, color=AXIS, lw=1, ls=(0, (3, 3)))
    ax.set_xticks([0, 1, 2, XF])
    ax.set_xticklabels(BUDGETS + ["no eviction"])
    ax.set_xlim(-0.35, XF + 0.45)
    ax.set_ylim(0, 100)
    ax.set_title(method, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel("eviction budget (tokens kept)", color=INK2)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)

axes[0].set_ylabel("non-terminated problems (out of 100)", color=INK2)
axes[1].legend(title="penalty", frameon=False, loc="upper right",
               labelcolor=INK, title_fontsize=9)
fig.suptitle("The penalty cuts non-termination at every budget, for both eviction methods",
             x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.005, "R1-Distill-Qwen-1.5B, MATH-500 Pilot-100, seed 42, generation cap 8192 tokens. "
         "Same problems across all conditions.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.savefig(OUT, dpi=200, facecolor="white")
print("saved", OUT)
