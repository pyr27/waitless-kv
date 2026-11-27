"""페널티 무관 재검토 지표: 생각 부분 문장 중복률

문장: </think> 앞(없으면 전체)을 줄바꿈·마침표로 나눈 20자 이상 조각
중복률: 앞서 동일하게 나온 문장의 비율 (망설임 단어 미사용, λ 영향 없음)
실행: python h6_sentence_repeat.py          (seed 42: results/nonterm + results/lam)
      SEED=43 python h6_sentence_repeat.py  (results/lam_seed43)
"""
import glob, json, os, re, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
SEED = os.environ.get("SEED", "42")
DIRS = [f"{RES}/nonterm", f"{RES}/lam"] if SEED == "42" else [f"{RES}/lam_seed{SEED}"]
def rep(t):
    t = t.split("</think>", 1)[0]
    L = [l.strip() for l in re.split(r"[\n.]", t) if len(l.strip()) >= 20]
    if not L: return 0.0
    seen, d = set(), 0
    for l in L:
        d += l in seen; seen.add(l)
    return d / len(L)
cells = {}
for d in DIRS:
    for f in glob.glob(f"{d}/nonterm__*seed{SEED}.jsonl"):
        for l in open(f):
            o = json.loads(l)
            c = "full" if o["method"] == "full" else f'{o["method"]}_b{o["budget"]}'
            if c not in ("full", "h2o_b128", "random_b128"): continue
            cells.setdefault((c, float(o.get("penalty_lambda") or 0)), {})[o["unique_id"]] = o
print(f"seed {SEED}  생각 부분 문장 중복률 (중앙값, 전체 100문항 / 끝난 문항만) · λ0보다 줄어든 문항 수")
for c in ("full", "h2o_b128", "random_b128"):
    base = cells[(c, 0.0)]; br = {u: rep(o["gen_text"]) for u, o in base.items()}
    for lam in sorted(l for (cc, l) in cells if cc == c):
        R = cells[(c, lam)]; r = {u: rep(o["gen_text"]) for u, o in R.items()}
        fin = [r[u] for u in R if R[u]["finished"]]
        down = sum(r[u] < br[u] for u in R); up = sum(r[u] > br[u] for u in R)
        print(f"  {c:<12} λ{lam:<4g} 전체 {st.median(r.values()):.3f}  끝난 {st.median(fin) if fin else float('nan'):.3f}  줄어든/늘어난 {down}/{up}")
