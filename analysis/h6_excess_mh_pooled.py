"""교수님 피드백 검정의 합산판: 문항 묶음·seed를 합쳐 A(eviction이 만든 미종료) vs B(원래 미종료) 회복률을 비교한다.

h6_excess_mh.py 는 묶음 하나(pilot 100문항, seed 하나)만 본다. 이 스크립트는 여러 묶음을 합치고,
층을 (묶음, Level 1~5)로 나눠 Mantel-Haenszel 검정(연속성 보정, 양측)을 한다.

묶음 이름 (--sets, 쉼표로 여러 개)
  pilot   : seed 42, pilot 100문항      (λ0 = results/nonterm, λ>0 = results/lam)
  seed43  : seed 43, pilot 100문항      (results/lam_seed43)
  c1..c4  : seed 42, 새 100문항 묶음    (results/lam_n500/c1 ...)
실행 예:
  python h6_excess_mh_pooled.py --sets pilot,c1          # 문항 200개 (seed 42)
  python h6_excess_mh_pooled.py --sets pilot,seed43      # seed 2개 (pilot 100문항)
  RES=<결과 폴더> 로 jsonl 위치를 바꿀 수 있다 (기본: 이 파일 기준 ../results).
출력: ../results/h6/excess_mh_pooled__{sets}.csv (조건 × λ: A·B 회복 수, 오즈비, p)
"""
import argparse, csv, glob, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("RES", os.path.join(HERE, "..", "results"))
SETS = {"pilot": ("nonterm", "lam", 42), "seed43": ("lam_seed43", "lam_seed43", 43)}
for k in range(1, 5):
    SETS[f"c{k}"] = (f"lam_n500/c{k}", f"lam_n500/c{k}", 42)


def load(p): return {json.loads(l)["unique_id"]: json.loads(l) for l in open(p)}


def find(d, cond, lam, seed):
    pat = f"{RES}/{d}/nonterm__*__{cond}__*seed{seed}.jsonl" if cond == "full" else f"{RES}/{d}/nonterm__*__{cond}_r64__*seed{seed}.jsonl"
    fs = [f for f in glob.glob(pat) if "partial" not in f and ((f"__lam{lam:g}__" in f) if lam else "__lam" not in f)]
    return load(fs[0]) if fs else None


def mh(strata):
    num = den = E = V = sa = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2 or (a + c) == 0 or (b + d) == 0: continue
        num += a * d / n; den += b * c / n
        m1, m0, n1, n0 = a + c, b + d, a + b, c + d
        E += n1 * m1 / n; V += n1 * n0 * m1 * m0 / (n * n * (n - 1)); sa += a
    if V == 0: return float("nan"), float("nan")
    z = (abs(sa - E) - 0.5) / math.sqrt(V)  # 양측
    return (num / den if den else float("inf")), math.erfc(z / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="pilot,c1")
    ap.add_argument("--lams", default="1,2,4,8,16", help="있는 λ만 쓴다 (모든 묶음에 있는 λ)")
    a = ap.parse_args()
    sets = a.sets.split(",")
    rows = []
    print(f"묶음 {sets}  층 = (묶음, Level)")
    print(f"{'조건':<12}{'λ':>5}  {'A 끝남':>10} {'B 끝남':>10}  {'오즈비':>7}  {'양측 p':>8}")
    for cond in ("h2o_b128", "random_b128"):
        for lam in [float(x) for x in a.lams.split(",")]:
            strata, tA, tB, aA, aB, ok = [], 0, 0, 0, 0, True
            for s in sets:
                d0, dl, seed = SETS[s]
                F0, E0, El = find(d0, "full", 0, seed), find(d0, cond, 0, seed), find(dl, cond, lam, seed)
                if not (F0 and E0 and El):
                    ok = False; break
                A = [u for u in F0 if F0[u]["finished"] and not E0[u]["finished"]]
                B = [u for u in F0 if not F0[u]["finished"] and not E0[u]["finished"]]
                tA += len(A); tB += len(B)
                for L in range(1, 6):
                    a_ = [u for u in A if F0[u]["level"] == L]; b_ = [u for u in B if F0[u]["level"] == L]
                    x = sum(El[u]["finished"] for u in a_); y = sum(El[u]["finished"] for u in b_)
                    aA += x; aB += y
                    strata.append((x, len(a_) - x, y, len(b_) - y))
            if not ok: continue
            orr, p = mh(strata)
            rows.append(dict(cond=cond, lam=lam, sets="+".join(sets), A_finished=aA, A_n=tA, B_finished=aB, B_n=tB,
                             odds_ratio=round(orr, 3), p_two_sided=round(p, 6)))
            print(f"{cond:<12}{lam:>5g}  {aA:>4}/{tA:<5} {aB:>4}/{tB:<5}  {orr:>7.2f}  {p:>8.4f}")
    out = os.path.join(HERE, "..", "results", "h6", f"excess_mh_pooled__{'+'.join(sets)}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("저장:", os.path.normpath(out))


if __name__ == "__main__":
    main()
