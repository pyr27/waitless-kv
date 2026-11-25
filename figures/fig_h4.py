import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = json.load(open("/data/debora1628/h2kv/h4_table.json"))
# λ=0 기준값과 λ8(팀원 측정, 2026-11-20 로그)
base = {"full": (49, 45), "h2o": (79, 20), "random": (81, 29)}
lam8 = {"full": (14, 51), "h2o": (28, 34), "random": (47, 29)}

series = {}
for m in ("full", "h2o", "random"):
    xs, nts, accs = [0], [base[m][0]], [base[m][1]]
    for r in sorted([r for r in rows if r["method"] == m], key=lambda r: r["penalty_lambda"]):
        xs.append(r["penalty_lambda"]); nts.append(r["nonterm_l"]); accs.append(r["acc_l"])
    xs.append(8); nts.append(lam8[m][0]); accs.append(lam8[m][1])
    series[m] = (xs, nts, accs)

names = {"full": "Full (no eviction)", "h2o": "H2O b128", "random": "Random b128"}
colors = {"full": "#55A868", "h2o": "#4C72B0", "random": "#DD8452"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4), sharex=True)
for m, (xs, nts, accs) in series.items():
    ax1.plot(xs, nts, "o-", color=colors[m], label=names[m])
    ax2.plot(xs, accs, "o-", color=colors[m], label=names[m])
for ax, ttl, yl in ((ax1, "Non-termination (of 100)", "non-terminated"),
                    (ax2, "Accuracy (math-verify, of 100)", "correct")):
    ax.set_xscale("symlog", linthresh=0.5); ax.set_xticks([0, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8"])
    ax.set_xlabel("penalty strength λ"); ax.set_title(ttl); ax.set_ylabel(yl)
ax1.legend(fontsize=8)
ax2.annotate("accuracy ≥ λ=0 baseline at every tested λ", xy=(0.45, 0.06), xycoords="axes fraction", fontsize=8, color="gray")
fig.suptitle("Hesitation-token logit penalty: non-termination falls monotonically, accuracy stays at or above λ=0 (tested up to λ=8)", fontsize=10)
fig.tight_layout()
fig.savefig("/data/debora1628/h2kv/fig_h4.png", dpi=200)
print("saved: /data/debora1628/h2kv/fig_h4.png")