"""실험 A(선형 스케줄) 정리: λ = min(0.25 × k, 8), k = 그 문항에서 지금까지 나온 망설임 토큰 수.

무압축·H2O 128, seed 42, pilot 100. 스케줄 셀을 고정 λ=0·2·4와 같은 문항끼리 짝 비교한다
(미종료 McNemar 단측, 정답률 차이의 95% 신뢰구간). 스케줄 셀의 문항별 망설임 토큰 수와 λ 통계도 함께 낸다.
실행: RES=<결과 폴더> python A_schedule.py     출력: ../results/A/schedule_linear.csv
"""
import csv, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import RES, find  # noqa: E402
from h6_laminf import compare  # noqa: E402


def main():
    rows = []
    for cond in ("full", "h2o_b128"):
        RS = find("schedule_linear", cond, 0, 42)
        tag = "full" if cond == "full" else f"{cond}_r64"
        st = [json.loads(l) for l in open(glob.glob(f"{RES}/schedule_linear/schedule_stats__{tag}__seed42.jsonl")[0])]
        stats = dict(mean_pen_tokens=round(sum(s["n_pen_tokens"] for s in st) / len(st), 1),
                     mean_lam=round(sum(s["lam_mean"] for s in st) / len(st), 2),
                     items_at_max=sum(s["lam_max"] >= 8 for s in st),
                     mean_len=round(sum(r["n_gen"] for r in RS.values()) / len(RS)))
        for ref in (0, 2, 4):
            R0 = find("nonterm" if ref == 0 else "lam", cond, ref, 42)
            r = dict(cond=cond, sched="linear", ref_lam=ref, seed=42, **compare(R0, RS, list(RS)), **stats)
            rows.append(r); print(r)
    with open(os.path.join(HERE, "..", "results", "A", "schedule_linear.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
