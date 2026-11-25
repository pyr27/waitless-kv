import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(p):
    rows = json.load(open(p))
    rows.sort(key=lambda r: (r["method"] != "full", r["method"], r["budget"]))
    return rows

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (path, title) in zip(axes, [
        ("/data/debora1628/h2kv/classified_base7/h2_table.json", "Cap 8192"),
        ("/data/debora1628/h2kv/classified_base7_cut4096/h2_table.json", "Cap 4096 (on-device)")]):
    rows = load(path)
    labels = ["full" if r["method"]=="full" else f'{r["method"]}\n{r["budget"]}' for r in rows]
    rer  = [r["rereason"] for r in rows]
    tra  = [r["rereason_collapse"] for r in rows]
    ce   = [r["collapse_early"] for r in rows]
    x = range(len(rows))
    ax.bar(x, rer, color="#4C72B0", label="Re-reasoning")
    ax.bar(x, tra, bottom=rer, color="#DD8452", label="Transition (re-reason→loop)")
    ax.bar(x, ce, bottom=[a+b for a,b in zip(rer,tra)], color="#C44E52", label="Early collapse")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(title); ax.set_ylim(0, 100)
    ax.axhline(rows[0]["nonterm"], ls="--", c="gray", lw=1)
    ax.text(len(rows)-0.4, rows[0]["nonterm"]+2, "full non-term", fontsize=8, c="gray", ha="right")
axes[0].set_ylabel("Non-terminated samples (of 100)")
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("Non-termination is almost entirely re-reasoning-initiated (baseline 7 cells, R1-Distill-1.5B)", fontsize=11)
fig.tight_layout()
fig.savefig("/data/debora1628/h2kv/fig_h2.png", dpi=200)
print("saved: /data/debora1628/h2kv/fig_h2.png")