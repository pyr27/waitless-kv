"""H5 재현: seed 43, 예산 256·512, λ=0 대 λ=2 짝 비교 (results/supp).
실행: cd waitless-kv/analysis && RES=/data/debora1628/h2kv <laat153 python> h5_seed43.py
"""
import csv, glob, json, os, sys
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from acc_paired import ok  # noqa: E402

RES = os.environ.get("RES", "/data/debora1628/h2kv")
DIR = os.path.join(RES, os.environ.get("DS", "results/supp"))
SEED = int(os.environ.get("SEED", "43"))


def load(cond, lam):
    tag = f"__lam{lam}" if lam else ""
    pat = os.path.join(DIR, f"nonterm__*__{cond}__max8192__t0.6p0.95{tag}__seed{SEED}.jsonl")
    ps = [p for p in glob.glob(pat) if "partial" not in p]
    if len(ps) != 1:
        return None
    rows = [json.loads(l) for l in open(ps[0]) if l.strip()]
    key = next((k for k in ("idx", "id", "unique_id", "problem_id") if k in rows[0]), None)
    return {(r[key] if key else i): r for i, r in enumerate(rows)}


def p_one(b, c):  # 단측 정확 부호 검정: 개선 b, 악화 c
    n = b + c
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0


out = []
for cond in ["h2o_b256_r64", "h2o_b512_r64", "random_b256_r64", "random_b512_r64"]:
    a, b = load(cond, 0), load(cond, 2)
    if a is None or b is None:
        print(f"{cond}: 파일 없음"); continue
    ids = sorted(set(a) & set(b), key=str)
    imp = sum(a[i]["nonterm"] and not b[i]["nonterm"] for i in ids)
    wor = sum(b[i]["nonterm"] and not a[i]["nonterm"] for i in ids)
    row = dict(cond=cond, seed=SEED, n=len(ids),
               nonterm0=sum(bool(a[i]["nonterm"]) for i in ids), nonterm2=sum(bool(b[i]["nonterm"]) for i in ids),
               improved=imp, worsened=wor, p_nonterm=round(p_one(imp, wor), 6),
               acc0=sum(ok(a[i]) for i in ids), acc2=sum(ok(b[i]) for i in ids),
               len0=round(sum(a[i]["n_gen"] for i in ids) / len(ids)), len2=round(sum(b[i]["n_gen"] for i in ids) / len(ids)))
    out.append(row); print(row)
if out:
    od = os.path.join(HERE, "..", "results", "h5"); os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"seed{SEED}_budget.csv")
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("→", os.path.relpath(fn, os.path.join(HERE, "..")))