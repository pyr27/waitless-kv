#!/usr/bin/env python
"""
h5_excess_rescue.py — H5 분석 + 교수님 요청(A6): eviction이 늘린 미종료를 페널티가 얼마나 되돌리나

조건(기법×예산)·λ마다, 무압축(full)과 같은 문항끼리 묶어서:
  초과분      = 그 조건 λ=0 미종료 − full λ=0 미종료   (eviction이 더 만든 미종료)
  감소(조건)  = 그 조건 λ=0 미종료 − λ 미종료
  감소(full)  = full λ=0 미종료 − full λ 미종료         (같은 λ의 full 셀이 있을 때)
  G1 구제율   = eviction 때문에만 미종료였던 문항(full은 종료) 중 λ에서 종료한 비율
  G2 구제율   = full에서도 미종료였던 문항(모델 고유) 중 λ에서 종료한 비율
그리고 λ마다 조건들 사이에서 초과분과 감소(조건)의 순위 상관(Spearman)을 낸다.

실행 (master, json만 읽음):
  /data/debora1628/anaconda3/envs/laat/bin/python /data/debora1628/h2kv/h5_excess_rescue.py
환경변수: BASE(λ=0 폴더, 기본 base7) · LAMS(λ 셀 폴더, 기본 results/nonterm) · OUT
"""
import glob
import json
import math
import os
from collections import defaultdict

BASE = os.environ.get("BASE", "/data/debora1628/h2kv/base7")
LAMS = os.environ.get("LAMS", "/data/debora1628/h2kv/results/nonterm")
OUT = os.environ.get("OUT", "/data/debora1628/h2kv/h5_table.json")


def load(d, lam_only=False):
    cells = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        if p.endswith(".partial.jsonl") or (lam_only and "__lam" not in os.path.basename(p)):
            continue
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                k = (str(r["method"]), int(r.get("budget", -1)), float(r.get("penalty_lambda", 0) or 0))
                cells[k][r["unique_id"]] = r.get("finished") is not True  # True = 미종료
    return cells


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def pct(a, b):
    return f"{a / b:>5.0%}" if b else "    —"


def main():
    base, lams = load(BASE), load(LAMS, lam_only=True)
    full0 = base.get(("full", 0, 0.0))
    if not full0:
        print("full λ=0 기준 셀 없음:", BASE); return

    print("=" * 118)
    print("eviction이 늘린 미종료(초과분)를 페널티가 얼마나 되돌리나  — 같은 문항끼리, 미종료 개수")
    print("=" * 118)
    print(f"{'기법':>7} {'예산':>4} {'λ':>3} | {'full0':>5} {'조건0':>5} {'초과분':>5} | {'조건λ':>5} {'감소(조건)':>9} "
          f"{'감소(full)':>9} {'차이':>5} | {'G1 n':>4} {'구제':>4} {'율':>5} | {'G2 n':>4} {'구제':>4} {'율':>5}")
    rows, by_lam = [], defaultdict(list)
    for key in sorted(lams, key=lambda k: (k[2], k[0], k[1])):
        m, b, lam = key
        if m == "full" or (m, b, 0.0) not in base:
            continue
        ev0, evl = base[(m, b, 0.0)], lams[key]
        fl = lams.get(("full", 0, lam))
        common = set(ev0) & set(full0) & set(evl)
        n_f0 = sum(full0[u] for u in common)
        n_e0 = sum(ev0[u] for u in common)
        n_el = sum(evl[u] for u in common)
        excess, d_cond = n_e0 - n_f0, n_e0 - n_el
        if fl:
            cf = common & set(fl)
            d_full = sum(full0[u] for u in cf) - sum(fl[u] for u in cf)
        else:
            d_full = None
        g1 = [u for u in common if ev0[u] and not full0[u]]
        g2 = [u for u in common if ev0[u] and full0[u]]
        r1 = sum(1 for u in g1 if not evl[u])
        r2 = sum(1 for u in g2 if not evl[u])
        df_s = f"{d_full:>9}" if d_full is not None else "        —"
        gap_s = f"{d_cond - d_full:>+5}" if d_full is not None else "    —"
        print(f"{m:>7} {b:>4} {lam:>3g} | {n_f0:>5} {n_e0:>5} {excess:>+5} | {n_el:>5} {d_cond:>9} {df_s} {gap_s} | "
              f"{len(g1):>4} {r1:>4} {pct(r1, len(g1))} | {len(g2):>4} {r2:>4} {pct(r2, len(g2))}")
        rows.append(dict(method=m, budget=b, penalty_lambda=lam, n_pairs=len(common), nonterm_full0=n_f0,
                         nonterm_cond0=n_e0, excess=excess, nonterm_cond_l=n_el, drop_cond=d_cond, drop_full=d_full,
                         g1_n=len(g1), g1_rescued=r1, g2_n=len(g2), g2_rescued=r2))
        by_lam[lam].append((excess, d_cond))

    print("\n초과분 ↔ 감소(조건) 순위 상관 (λ마다, 조건 수가 적어 서술용)")
    for lam in sorted(by_lam):
        xs, ys = zip(*by_lam[lam])
        print(f"  λ={lam:g}: 조건 {len(xs)}개, Spearman ρ = {spearman(list(xs), list(ys)):+.2f}")
    json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {OUT}")
    print("[읽는 법] G1/G2 구제율은 참고용이다. 두 집단의 문항 난이도가 달라 근거로 쓰지 않는다.")
    print("          차이 = 감소(조건) − 감소(full) > 0 → 같은 λ에서 eviction 조건이 더 많이 줄었다.")
    print("          ρ > 0 이면 eviction이 미종료를 많이 늘린 조건일수록 페널티가 더 많이 줄인다는 뜻. 실제로는 λ=1, 2에서 음수라 이 문장은 버렸다.")


if __name__ == "__main__":
    main()