"""eviction이 만든 미종료(A) vs 원래 미종료(B)의 페널티 회복률 비교

A: λ0 무압축 종료 + λ0 eviction 미종료 문항
B: λ0 무압축·λ0 eviction 모두 미종료 문항
결과: 같은 eviction 조건 λ>0 셀의 종료 여부
검정: Level 1~5 층화 Mantel-Haenszel (연속성 보정, 양측), 공통 오즈비
실행: python h6_excess_mh.py          (seed 42: results/nonterm λ0 + results/lam λ>0)
      SEED=43 python h6_excess_mh.py  (results/lam_seed43)
"""
import glob, json, math, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
SEED = os.environ.get("SEED", "42")
BASE = f"{RES}/nonterm" if SEED == "42" else f"{RES}/lam_seed{SEED}"
LAMD = f"{RES}/lam" if SEED == "42" else f"{RES}/lam_seed{SEED}"
def load(p): return {json.loads(l)["unique_id"]: json.loads(l) for l in open(p)}
def find(d, cond, lam):
    pat = f"{d}/nonterm__*__{cond}__*seed{SEED}.jsonl" if cond == "full" else f"{d}/nonterm__*__{cond}_r64__*seed{SEED}.jsonl"
    fs = [f for f in glob.glob(pat) if "partial" not in f and ((f"__lam{lam:g}__" in f) if lam else "__lam" not in f)]
    return load(fs[0]) if fs else None
def norm_sf(z): return 0.5 * math.erfc(z / math.sqrt(2))
def mh(strata):
    # strata: (a, b, c, d) = (A 종료, A 미종료, B 종료, B 미종료)
    num = den = E = V = sa = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2 or (a + c) == 0 or (b + d) == 0: continue
        num += a * d / n; den += b * c / n
        m1, m0, n1, n0 = a + c, b + d, a + b, c + d
        E += n1 * m1 / n; V += n1 * n0 * m1 * m0 / (n * n * (n - 1)); sa += a
    if V == 0: return float("nan"), float("nan")
    z = (abs(sa - E) - 0.5) / math.sqrt(V)  # 양측
    return (num / den if den else float("inf")), min(1.0, 2 * norm_sf(z))
F0 = find(BASE, "full", 0)
lams = sorted({float(m.group(1)) for f in glob.glob(f"{LAMD}/*__lam*__seed{SEED}.jsonl") for m in [re.search(r"__lam([\d.]+)__", f)] if m})
print(f"{'조건':<12}{'λ':>5}  {'A 끝남':>9} {'B 끝남':>9}   층별(L1..L5) A/B            MH 오즈비   양측 p")
for cond in ("h2o_b128", "random_b128"):
    E0 = find(BASE, cond, 0)
    A = [u for u in F0 if F0[u]["finished"] and not E0[u]["finished"]]
    B = [u for u in F0 if not F0[u]["finished"] and not E0[u]["finished"]]
    for lam in lams:
        El = find(LAMD, cond, lam)
        if El is None: continue
        strata, txt = [], []
        for L in range(1, 6):
            a_ = [u for u in A if F0[u]["level"] == L]; b_ = [u for u in B if F0[u]["level"] == L]
            a = sum(El[u]["finished"] for u in a_); c = sum(El[u]["finished"] for u in b_)
            strata.append((a, len(a_) - a, c, len(b_) - c)); txt.append(f"{a}/{len(a_)}·{c}/{len(b_)}")
        orr, p = mh(strata)
        ta = sum(s[0] for s in strata); tb = sum(s[2] for s in strata)
        print(f"{cond:<12}{lam:>5g}  {ta:>3}/{len(A):<5} {tb:>3}/{len(B):<5}  {' '.join(txt):<34} {orr:>8.2f}   {p:.4f}")
