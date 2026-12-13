"""추가 실험 A(선형 스케줄) 정리: λ = min(0.25 × k, 8), k = 그 문항에서 지금까지 나온 망설임 토큰 수.

무압축·H2O 128, 묶음 3개(pilot 100 seed 42, pilot 100 seed 43, 새 100문항 c1 seed 42).
무압축은 c2(다음 새 100문항, seed 42)를 더해 400개로 최종 판정한다(확장 전에 정한 계획). c2에는 고정 λ=2만 있다.
묶음마다, 그리고 묶음을 합친 결과에서 A를 고정 λ=0·2·3·4와 같은 문항끼리 짝 비교한다
(미종료 McNemar 단측·양측, 정답률 차이의 95% 신뢰구간 Newcombe, 정답 McNemar 양측). 문항별 망설임 토큰 수와 λ 통계도 함께 낸다.
합친 행: λ=0 300개, λ=2 300개(무압축은 c2를 더한 400개 행도), λ=3 300개, λ=4 200개(pilot 두 묶음에만 있다).
판정(실행 전에 정함): 고정 λ=2 대비 미종료 단측 p < 0.05, 정답률 차이 신뢰구간 아래 끝 > −5점.
실행: RES=<결과 폴더> python A_schedule.py     출력: ../results/A/schedule_linear.csv
"""
import csv, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import RES, find  # noqa: E402
from h6_laminf import compare  # noqa: E402
from acc_paired import ok  # noqa: E402
from math import comb


def p_two(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0


def compare2(R0, RS, ids):
    r = compare(R0, RS, ids)
    r["p_nonterm_two"] = float(f"{p_two(r['improved'], r['worsened']):.3g}")
    ac = sum(ok(RS[u]) and not ok(R0[u]) for u in ids); aw = sum(ok(R0[u]) and not ok(RS[u]) for u in ids)
    r.update(acc_improved=ac, acc_worsened=aw, p_acc_two=float(f"{p_two(ac, aw):.3g}"))
    return r

BLOCKS = [("pilot", 42, "schedule_linear", "nonterm", "lam"),
          ("pilot", 43, "schedule_linear_seed43", "lam_seed43", "lam_seed43"),
          ("c1", 42, "schedule_linear_n500/c1", "lam_n500/c1", "lam_n500/c1"),
          ("c2", 42, "schedule_linear_n500/c2", "lam_n500/c2", "lam_n500/c2")]  # 무압축만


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
        pool = {k: ({}, {}) for k in ("0", "2", "2+c2", "3", "4")}
        for items, seed, dA, d0, dl in BLOCKS:
            RS = find(dA, cond, 0, seed)
            if not RS:
                continue
            st = stats(dA, cond, seed, RS)
            for ref in (0, 2, 3, 4):
                R0 = find(d0 if ref == 0 else dl, cond, ref, seed)
                if not R0:
                    continue
                rows.append(dict(cond=cond, items=items, seed=seed, ref_lam=ref, n=len(RS), **compare2(R0, RS, list(RS)), **st))
                keys = ["2+c2"] if items == "c2" else ([str(ref), "2+c2"] if ref == 2 else [str(ref)])
                for k in keys:
                    pool[k][0].update({(items, seed, u): R0[u] for u in RS})
                    pool[k][1].update({(items, seed, u): RS[u] for u in RS})
        for ref, (P0, PS) in pool.items():
            if not PS or (ref == "2+c2" and len(PS) == len(pool["2"][1])):
                continue
            rows.append(dict(cond=cond, items="pooled", seed="42+43", ref_lam=ref, n=len(PS), **compare2(P0, PS, list(PS))))
    for r in rows:
        print(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(HERE, "..", "results", "A", "schedule_linear.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
