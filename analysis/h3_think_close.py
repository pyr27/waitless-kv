"""H3 연결 고리: 페널티 후 생각(</think>) 닫힘과 재추론 진입의 관계

대상: λ=0 vs λ=2, 무압축·H2O 128·Random 128, seed 42·43
생각 닫힘 짝 비교: λ0 못 닫음 → λ2 닫음(c) vs 반대(b), McNemar 정확 단측
구제 / 고착: λ0 못 닫은 문항 중 λ2에서 닫힘 / 계속 못 닫음
진입률: 생각 부분(</think> 전) 1천 토큰당 재추론 진입 (h3_penalty_check.py와 같은 정의)
구제 > 고착 검정: λ0 진입률 Mann-Whitney 단측 (정규 근사), 전체 및 Level 4 이하
참고: λ0과 λ2 출력은 중앙값 약 100토큰에서 갈림 → 진입 하나 단위 비교 불가, 문항 단위 비교
실행: python h3_think_close.py --results <results 폴더> --tokenizer <tokenizer.json>
출력: think_close.csv (--out_dir, 기본 results/h3)
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st

from tokenizers import Tokenizer

BOUNDARY_END = (".", "?", "!", "\n")
CONDS = (("full", "full"), ("h2o_b128_r64", "h2o_b128"), ("random_b128_r64", "random_b128"))


def load(path):
    return {json.loads(l)["unique_id"]: json.loads(l) for l in open(path)}


def think_ids(o):
    c = o["think_close_pos"]
    return o["gen_ids"][:c] if c is not None else o["gen_ids"]


def mcnemar_p(c, b):
    n = c + b
    return sum(math.comb(n, i) for i in range(c, n + 1)) / 2 ** n if n else float("nan")


def mwu_p(x, y):
    """H: x > y, 단측, 동순위 평균"""
    if not x or not y:
        return float("nan")
    allv = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + j + 1) / 2
        i = j
    n1, n2 = len(x), len(y)
    u = sum(ranks[k] for k, (_, g) in enumerate(allv) if g == 0) - n1 * (n1 + 1) / 2
    sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return 0.5 * math.erfc((u - n1 * n2 / 2) / sd / math.sqrt(2))


def med(xs):
    return round(st.median(xs), 2) if xs else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="nonterm/, lam/, lam_seed43/, h3/ 를 가진 폴더")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "h3"))
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    boundary = {i for i in range(tok.get_vocab_size(with_added_tokens=True))
                if tok.decode([i], skip_special_tokens=False).endswith(BOUNDARY_END)}
    hes = set(json.loads(open(os.path.join(a.results, "h3", "h3__full__all.jsonl")).readline())["hes_ids"])

    def rate(o):
        ids, n, prev_b = think_ids(o), 0, True
        for t in ids:
            if prev_b and t in hes:
                n += 1
            prev_b = t in boundary
        return 1000 * n / max(1, len(ids))

    src = {42: ("nonterm", "lam"), 43: ("lam_seed43", "lam_seed43")}
    rows = []
    for seed, (d0, d2) in src.items():
        for cond, key in CONDS:
            x = load(glob.glob(os.path.join(a.results, d0, f"nonterm__*__{cond}__max8192__t0.6p0.95__seed{seed}.jsonl"))[0])
            y = load(glob.glob(os.path.join(a.results, d2, f"nonterm__*__{cond}__max8192__t0.6p0.95__lam2__seed{seed}.jsonl"))[0])
            ids = sorted(set(x) & set(y))
            c = sum(not x[u]["think_closed"] and y[u]["think_closed"] for u in ids)
            b = sum(x[u]["think_closed"] and not y[u]["think_closed"] for u in ids)
            stuck0 = [u for u in ids if not x[u]["think_closed"]]
            res = [u for u in stuck0 if y[u]["think_closed"]]
            stk = [u for u in stuck0 if not y[u]["think_closed"]]
            r4 = [u for u in res if x[u]["level"] <= 4]
            s4 = [u for u in stk if x[u]["level"] <= 4]
            rows.append({
                "seed": seed, "cond": key, "n": len(ids),
                "think_closed_lam0": sum(x[u]["think_closed"] for u in ids),
                "think_closed_lam2": sum(y[u]["think_closed"] for u in ids),
                "unclosed_to_closed": c, "closed_to_unclosed": b, "p_mcnemar_1s": f"{mcnemar_p(c, b):.1e}",
                "rescued": len(res), "stuck": len(stk),
                "level_med_rescued": med([x[u]["level"] for u in res]), "level_med_stuck": med([x[u]["level"] for u in stk]),
                "entries_1k_lam0_rescued": med([rate(x[u]) for u in res]), "entries_1k_lam0_stuck": med([rate(x[u]) for u in stk]),
                "p_rescued_gt_stuck": round(mwu_p([rate(x[u]) for u in res], [rate(x[u]) for u in stk]), 3),
                "p_rescued_gt_stuck_L1to4": round(mwu_p([rate(x[u]) for u in r4], [rate(x[u]) for u in s4]), 3),
                "entries_1k_lam2_rescued": med([rate(y[u]) for u in res]), "entries_1k_lam2_stuck": med([rate(y[u]) for u in stk]),
                "close_pos_med_rescued": med([y[u]["think_close_pos"] for u in res]),
            })
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "think_close.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"seed{r['seed']} {r['cond']:<12} 닫힘 {r['think_closed_lam0']}→{r['think_closed_lam2']} (c/b {r['unclosed_to_closed']}/{r['closed_to_unclosed']}, p {r['p_mcnemar_1s']})  "
              f"구제/고착 {r['rescued']}/{r['stuck']}  λ0 진입/1k {r['entries_1k_lam0_rescued']}/{r['entries_1k_lam0_stuck']} (p {r['p_rescued_gt_stuck']}, L≤4 p {r['p_rescued_gt_stuck_L1to4']})  "
              f"λ2 진입/1k {r['entries_1k_lam2_rescued']}/{r['entries_1k_lam2_stuck']}  Level {r['level_med_rescued']}/{r['level_med_stuck']}")
    print("저장:", os.path.normpath(out))


if __name__ == "__main__":
    main()
