"""추가 실험 A(선형 스케줄) 정리: λ = min(0.25 × k, 8), k = 그 문항에서 지금까지 나온 망설임 토큰 수.

무압축·H2O 128, 묶음 3개(pilot 100 seed 42, pilot 100 seed 43, 새 100문항 c1 seed 42).
묶음마다, 그리고 세 묶음을 합친 300개에서 A를 고정 λ=0·2(·4)와 같은 문항끼리 짝 비교한다
(미종료 McNemar 단측, 정답률 차이의 95% 신뢰구간 Newcombe). 문항별 망설임 토큰 수와 λ 통계도 함께 낸다.
판정(실행 전에 정함, 합친 300개 기준): 고정 λ=2 대비 미종료 단측 p < 0.05, 정답률 차이 신뢰구간 아래 끝 > −5점.
실행: RES=<결과 폴더> python A_schedule.py     출력: ../results/A/schedule_linear.csv
"""
import csv, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import RES, find  # noqa: E402
from h6_laminf import compare  # noqa: E402

BLOCKS = [("pilot", 42, "schedule_linear", "nonterm", "lam"),
          ("pilot", 43, "schedule_linear_seed43", "lam_seed43", "lam_seed43"),
          ("c1", 42, "schedule_linear_n500/c1", "lam_n500/c1", "lam_n500/c1")]


def stats(d, cond, seed, RS):
    tag = "full" if cond == "full" else f"{cond}_r64"
    st = [json.loads(l) for l in open(glob.glob(f"{RES}/{d}/schedule_stats__{tag}__seed{seed}.jsonl")[0])]
    return dict(mean_pen_tokens=round(sum(s["n_pen_tokens"] for s in st) / len(st), 1),
                mean_lam=round(sum(s["lam_mean"] for s in st) / len(st), 2),
                items_at_max=sum(s["lam_max"] >= 8 for s in st),
                mean_len=round(sum(r["n_gen"] for r in RS.values()) / len(RS)))


def main():
    rows = []
    for cond in ("full", "h2o_b128"):
        pool = {0: ({}, {}), 2: ({}, {})}
        for items, seed, dA, d0, dl in BLOCKS:
            RS = find(dA, cond, 0, seed)
            st = stats(dA, cond, seed, RS)
            for ref in (0, 2, 4):
                R0 = find(d0 if ref == 0 else dl, cond, ref, seed)
                if not R0:
                    continue
                rows.append(dict(cond=cond, items=items, seed=seed, ref_lam=ref, n=len(RS), **compare(R0, RS, list(RS)), **st))
                if ref in pool:
                    pool[ref][0].update({(items, seed, u): R0[u] for u in RS})
                    pool[ref][1].update({(items, seed, u): RS[u] for u in RS})
        for ref, (P0, PS) in pool.items():
            rows.append(dict(cond=cond, items="pooled", seed="42+43", ref_lam=ref, n=len(PS), **compare(P0, PS, list(PS))))
    for r in rows:
        print(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(HERE, "..", "results", "A", "schedule_linear.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
