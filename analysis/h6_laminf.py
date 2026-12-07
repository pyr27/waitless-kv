"""λ=∞(망설임 토큰 완전 금지)와 seed 43 재현 결과 정리.

(1) λ=∞: 무압축·H2O 128·Random 128, seed 42. λ=0과 같은 문항끼리 짝 비교(미종료 McNemar 단측, 정답률 차이의 95% 신뢰구간),
    λ=16과 생성 결과가 같은지(문항별 gen_text 일치 수).
(2) seed 43 재현: results/lam_seed43 에 있는 λ 셀을 seed 43 λ=0과 짝 비교.
실행: RES=<결과 폴더> python h6_laminf.py     출력: ../results/h6/laminf.csv, ../results/h6/seed43_lam.csv
"""
import csv, glob, os, sys
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import RES, find, load  # noqa: E402
from acc_paired import ok, newcombe_paired  # noqa: E402


def p_one(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else 1.0


def compare(R0, RL, ids):
    imp = sum(R0[u]["nonterm"] and not RL[u]["nonterm"] for u in ids)
    wor = sum(RL[u]["nonterm"] and not R0[u]["nonterm"] for u in ids)
    o0 = {u: ok(R0[u]) for u in ids}; ol = {u: ok(RL[u]) for u in ids}
    a = sum(o0[u] and ol[u] for u in ids); b = sum(o0[u] and not ol[u] for u in ids); c = sum(ol[u] and not o0[u] for u in ids)
    d, lo, hi = newcombe_paired(a, b, c, len(ids) - a - b - c)
    th = sum(RL[u]["nonterm"] and not RL[u]["think_closed"] for u in ids)
    return dict(nonterm0=sum(R0[u]["nonterm"] for u in ids), nonterm=sum(RL[u]["nonterm"] for u in ids),
                improved=imp, worsened=wor, p_nonterm=float(f"{p_one(imp, wor):.3g}"),
                acc0=a + b, acc=a + c, acc_diff=round(100 * d, 1), ci_lo=round(100 * lo, 1), ci_hi=round(100 * hi, 1),
                think_nonterm=th, answer_nonterm=sum(RL[u]["nonterm"] for u in ids) - th)


def main():
    rows = []
    for cond in ("full", "h2o_b128", "random_b128"):
        tag = "" if cond == "full" else "_r64"
        RI = load(glob.glob(f"{RES}/lam/nonterm__*__{cond}{tag}__*laminf__seed42.jsonl")[0])
        R0, R16 = find("nonterm", cond, 0, 42), find("lam", cond, 16, 42)
        ids = list(RI)
        r = dict(cond=cond, lam="inf", seed=42, **compare(R0, RI, ids))
        r["same_text_as_lam16"] = sum(R16[u]["gen_text"] == RI[u]["gen_text"] for u in ids)
        rows.append(r); print(r)
    with open(os.path.join(HERE, "..", "results", "h6", "laminf.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rows = []
    for cond in ("full", "h2o_b128", "random_b128"):
        R0 = find("lam_seed43", cond, 0, 43)
        for lam in (2, 4, 8, 16):
            RL = find("lam_seed43", cond, lam, 43)
            if not (R0 and RL):
                continue
            r = dict(cond=cond, lam=lam, seed=43, **compare(R0, RL, list(R0))); rows.append(r); print(r)
    with open(os.path.join(HERE, "..", "results", "h6", "seed43_lam.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
