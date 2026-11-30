import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_check.png"
runs = ["baseline\n(ours, 8192)", "HF generate\n(8192)", "DeepSeek prompt\n(8192)", "cap 32768"]
nonterm = [49, 48, 56, 20]
acc = [45, 47, 45, 54]
p_nt = ["", "p 1.0", "p 0.31", "p < 0.0001"]
p_acc = ["", "p 0.85", "p 1.0", "p 0.022"]
levels = [1, 2, 3, 4, 5]
lv_n = [8, 18, 21, 26, 27]
lv_nt8k = [2, 5, 9, 15, 18]
lv_nt32k = [2, 2, 2, 8, 6]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
w = 0.38
x = range(len(runs))
ax1.bar([i - w / 2 for i in x], nonterm, w, color="#C44E52", label="non-terminated")
ax1.bar([i + w / 2 for i in x], acc, w, color="#4C72B0", label="correct (math-verify)")
for i in x:
    ax1.text(i - w / 2, nonterm[i] + 1, str(nonterm[i]), ha="center", fontsize=8)
    ax1.text(i + w / 2, acc[i] + 1, str(acc[i]), ha="center", fontsize=8)
    if p_nt[i]:
        ax1.text(i, max(nonterm[i], acc[i]) + 7, f"{p_nt[i]} / {p_acc[i]}", ha="center", fontsize=7, color="gray")
ax1.set_xticks(list(x)); ax1.set_xticklabels(runs, fontsize=8)
ax1.set_ylim(0, 80); ax1.set_ylabel("samples (of 100)")
ax1.set_title("Full-cache baseline checks (seed 42, pilot 100)")
ax1.legend(fontsize=8, loc="upper right")

ax2.bar([l - w / 2 for l in levels], lv_nt8k, w, color="#DD8452", label="cap 8192")
ax2.bar([l + w / 2 for l in levels], lv_nt32k, w, color="#55A868", label="cap 32768")
for l, a, b, n in zip(levels, lv_nt8k, lv_nt32k, lv_n):
    ax2.text(l - w / 2, a + 0.3, str(a), ha="center", fontsize=8)
    ax2.text(l + w / 2, b + 0.3, str(b), ha="center", fontsize=8)
ax2.set_xticks(levels); ax2.set_xticklabels([f"Level {l}\n(n={n})" for l, n in zip(levels, lv_n)], fontsize=8)
ax2.set_ylim(0, 22); ax2.set_yticks(range(0, 21, 5)); ax2.set_ylabel("Non-terminated samples")
ax2.set_title("Non-termination by difficulty: cap 8192 vs 32768")
ax2.legend(fontsize=8, loc="upper left")
fig.suptitle("The low full-cache accuracy is not from our generation loop or prompt; the 8192 cap explains part of it", fontsize=11)
fig.text(0.5, 0.005, "p: McNemar two-sided vs baseline (non-termination / accuracy). Greedy decoding: our loop and HF generate give identical tokens on 10/10 problems (1024 tokens).", ha="center", fontsize=8, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out, dpi=200)
print("saved:", out)
