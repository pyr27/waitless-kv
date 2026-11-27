"""H1 미종료율 요약: 조건별 미종료율, 무압축 대비 짝 비교, 실패 유형

실행: python h1_nonterm_rate.py [--partial] [--cutoff 4096]
출력: nonterm_rate[_cut4096].csv (조건별), nonterm_items[_cut4096].csv (문항별)
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

REASON = Path(__file__).resolve().parent.parent
WAIT_RE = re.compile(r"\b(Wait|wait|Hmm|hmm|Alternatively)\b")


def has_loop(ids, tail=1024, nmin=2, nmax=30, rep=5):
    """끝 1024토큰 안 2~30토큰 구절 5회 연속 반복 여부"""
    t = ids[-tail:]
    L = len(t)
    for n in range(nmin, nmax + 1):
        for i in range(0, L - n * rep + 1):
            seg = t[i:i + n]
            if all(t[i + r * n:i + (r + 1) * n] == seg for r in range(1, rep)):
                return True
    return False


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_one_sided(b, c):
    """b: full 종료·압축 미종료, c: 반대. P(X>=b), X~Bin(b+c, 0.5)"""
    n = b + c
    if n == 0:
        return None
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REASON / "results" / "nonterm"))
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--cutoff", type=int, default=0, help=">0 이면 그 토큰 수 안에 EOS를 냈는지로 미종료를 다시 판정 (예: 4096)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "nonterm__*.jsonl")))
    files = [f for f in files if args.partial or not f.endswith(".partial.jsonl")]
    runs = {}  # (cond, seed) -> {uid: rec}
    for f in files:
        for line in open(f):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            cond = "full" if o["method"] == "full" else f'{o["method"]}_b{o["budget"]}'
            if args.cutoff > 0:  # 사후 절단 (문항별 seed 고정)
                ok = o["finished"] and o["n_gen"] <= args.cutoff
                o["finished"], o["nonterm"] = ok, not ok
                o["gen_ids"] = o["gen_ids"][: args.cutoff]
                o["n_gen"] = min(o["n_gen"], args.cutoff)
                tp = o.get("think_close_pos")
                o["think_closed"] = tp is not None and tp < args.cutoff
            runs.setdefault((cond, o["seed"]), {})[o["unique_id"]] = o

    items = []
    for (cond, seed), recs in runs.items():
        for uid, o in recs.items():
            loop = has_loop(o["gen_ids"])
            o["_loop"] = loop
            o["_type"] = "" if not o["nonterm"] else ("collapse" if loop else "rethink")
            items.append({
                "cond": cond, "seed": seed, "unique_id": uid, "level": o.get("level"),
                "nonterm": int(o["nonterm"]), "type": o["_type"], "think_closed": int(o["think_closed"]),
                "n_gen": o["n_gen"], "correct_mv": o.get("correct_mv"), "correct_em": int(o["correct_em"]),
                "loop_tail": int(loop),
                # --cutoff 시 공란 (글자 단위 절단 위치 불명)
                "wait_per_1k": "" if args.cutoff else round(1000 * len(WAIT_RE.findall(o["gen_text"])) / max(1, o["n_gen"]), 2),
            })

    def order(k):
        c, s = k
        return (s, -1 if c == "full" else int(c.split("_b")[1]), c)

    summary = []
    pooled = defaultdict(lambda: [0, 0, 0, 0])  # cond -> [b, c, n_pairs, k_nonterm]
    for key in sorted(runs, key=order):
        cond, seed = key
        recs = runs[key]
        n = len(recs)
        k = sum(o["nonterm"] for o in recs.values())
        lo, hi = wilson(k, n)
        nt = [o for o in recs.values() if o["nonterm"]]
        mv = [o["correct_mv"] for o in recs.values() if o.get("correct_mv") is not None]
        row = {
            "cond": cond, "seed": seed, "n": n,
            "nonterm_rate": round(k / n, 3), "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3),
            "acc_mv": round(sum(mv) / len(mv), 3) if mv else "",
            "acc_em": round(sum(o["correct_em"] for o in recs.values()) / n, 3),
            "mean_tokens": round(sum(o["n_gen"] for o in recs.values()) / n),
            "nt_collapse": sum(o["_type"] == "collapse" for o in nt),
            "nt_rethink": sum(o["_type"] == "rethink" for o in nt),
            "nt_think_unclosed": sum(not o["think_closed"] for o in nt),
            "vs_full_pairs": "", "delta_vs_full": "", "b_full_ok_cond_nt": "", "c_full_nt_cond_ok": "", "p_mcnemar_1s": "",
        }
        base = runs.get(("full", seed))
        if cond != "full" and base:
            common = sorted(set(recs) & set(base))
            b = sum(base[u]["finished"] and recs[u]["nonterm"] for u in common)
            c = sum(base[u]["nonterm"] and recs[u]["finished"] for u in common)
            d = (sum(recs[u]["nonterm"] for u in common) - sum(base[u]["nonterm"] for u in common)) / max(1, len(common))
            p = mcnemar_one_sided(b, c)
            row.update(vs_full_pairs=len(common), delta_vs_full=round(d, 3), b_full_ok_cond_nt=b,
                       c_full_nt_cond_ok=c, p_mcnemar_1s="" if p is None else round(p, 4))
            pooled[cond][0] += b
            pooled[cond][1] += c
            pooled[cond][2] += len(common)
        summary.append(row)

    out_dir = Path(args.dir)
    sfx = f"_cut{args.cutoff}" if args.cutoff > 0 else ""
    with open(out_dir / f"nonterm_rate{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["cond"])
        w.writeheader()
        w.writerows(summary)
    with open(out_dir / f"nonterm_items{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0].keys()) if items else ["cond"])
        w.writeheader()
        w.writerows(items)

    print(f"{'cond':<12}{'seed':>5}{'n':>5}{'미종료율':>9}{'95%CI':>15}{'acc_mv':>8}{'토큰':>7}{'붕괴':>5}{'재추론':>6}{'Δ vs full':>11}{'b/c':>8}{'p(1s)':>8}")
    for r in summary:
        ci = f"[{r['ci95_lo']:.2f},{r['ci95_hi']:.2f}]"
        bc = f"{r['b_full_ok_cond_nt']}/{r['c_full_nt_cond_ok']}" if r["vs_full_pairs"] != "" else ""
        print(f"{r['cond']:<12}{r['seed']:>5}{r['n']:>5}{r['nonterm_rate']:>9.3f}{ci:>15}{str(r['acc_mv']):>8}"
              f"{r['mean_tokens']:>7}{r['nt_collapse']:>5}{r['nt_rethink']:>6}{str(r['delta_vs_full']):>11}{bc:>8}{str(r['p_mcnemar_1s']):>8}")
    if pooled:
        print("\n[seed 합산 짝 비교] (문항×seed 쌍을 독립으로 본 참고값)")
        for cond, (b, c, npairs, _) in sorted(pooled.items(), key=lambda x: (x[0].split('_b')[0], int(x[0].split('_b')[1]))):
            p = mcnemar_one_sided(b, c)
            print(f"  {cond:<12} 쌍={npairs:>4}  b={b:>3} c={c:>3}  Δ={(b - c) / max(1, npairs):+.3f}  p(1s)={'' if p is None else f'{p:.4f}'}")
    print(f"\n저장: {out_dir / f'nonterm_rate{sfx}.csv'}, {out_dir / f'nonterm_items{sfx}.csv'}")


if __name__ == "__main__":
    main()
