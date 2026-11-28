import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_h6_ab.png"
ab = [("pilot 100", "H2O", 19, 31, 16, 48, "0.036"), ("pilot 100", "Random", 15, 36, 9, 45, "0.10"),
      ("N=200", "H2O", 45, 62, 28, 93, "<0.0001"), ("N=200", "Random", 27, 66, 17, 90, "0.028"),
      ("seed 42+43", "H2O", 34, 59, 35, 101, "0.023"), ("seed 42+43", "Random", 25, 60, 20, 98, "0.013")]
stage = {"full": {0: (49, 0), 2: (23, 0), 8: (13, 1)}, "h2o": {0: (72, 7), 2: (31, 13), 8: (16, 12)},
         "random": {0: (67, 14), 2: (18, 40), 8: (7, 40)}}
names = {"full": "full", "h2o": "H2O", "random": "Random"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
w = 0.38
for i, (grp, m, af, an, bf, bn, p) in enumerate(ab):
    ra, rb = 100 * af / an, 100 * bf / bn
    ax1.bar(i - w / 2, ra, w, color="#4C72B0", label="A: non-term caused by eviction" if i == 0 else None)
    ax1.bar(i + w / 2, rb, w, color="#DD8452", label="B: non-term also under full" if i == 0 else None)
    ax1.text(i - w / 2, ra + 1, f"{ra:.0f}", ha="center", fontsize=8)
    ax1.text(i + w / 2, rb + 1, f"{rb:.0f}", ha="center", fontsize=8)
    ax1.text(i, max(ra, rb) + 7, f"p {p}", ha="center", fontsize=7, color="gray")
ax1.set_xticks(range(len(ab))); ax1.set_xticklabels([f"{m}\n{g}" for g, m, *_ in ab], fontsize=8)
ax1.set_ylim(0, 100); ax1.set_ylabel("terminated at λ=2 (%)")
ax1.set_title("Rescued at λ=2 (N=200 = pilot + new 100)")
ax1.legend(fontsize=8, loc="upper left")

labels, think, answer = [], [], []
for m in stage:
    for lam in (0, 2, 8):
        labels.append(f"{names[m]}\nλ={lam}")
        think.append(stage[m][lam][0]); answer.append(stage[m][lam][1])
x = range(len(labels))
ax2.bar(x, think, color="#4C72B0", label="thinking stage (cut before </think>)")
ax2.bar(x, answer, bottom=think, color="#C44E52", label="answer stage (cut after </think>)")
ax2.set_xticks(list(x)); ax2.set_xticklabels(labels, fontsize=8)
ax2.set_ylim(0, 100); ax2.set_ylabel("Non-terminated samples (of 100)")
ax2.set_title("Non-termination by stage (seed 42, pilot 100)")
ax2.legend(fontsize=8, loc="upper right")
fig.suptitle("The penalty works better on non-termination caused by eviction (budget 128, p: Mantel-Haenszel by Level)", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved:", out)
