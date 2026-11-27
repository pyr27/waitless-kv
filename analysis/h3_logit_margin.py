"""H3 재추론 진입 지점의 </think>·망설임 토큰 로짓 차이

입력: replay_logits.py 출력 h3__{조건}__{all|nonterm}.jsonl
재추론 진입: 문장 경계에서 망설임 토큰 선택 지점
  margin: 로짓(고른 망설임 토큰) − 로짓(</think>)
  think_rank: 진입 지점의 </think> 순위
  flip@λ: 망설임 로짓 −λ 시 </think> 1위 여부 (top-5 밖 후보는 </think>보다 낮다고 가정, 상한 추정)
  hes_minus_other: 망설임 토큰 최대 로짓 − 일반 후보(망설임·</think> 외) top-5 최상위 로짓
  other@λ: 망설임 로짓 −λ 시 일반 후보 1위 여부 (top-5 안 후보 기준)
비교 기준: 같은 문항의 비진입 문장 경계
제외: out_of_nucleus > 0 문항 (재생 캐시 불일치)
출력: logit_margin_points.csv (진입 지점별), logit_margin.csv (조건별)
실행: python h3_logit_margin.py [--dir results/h3] [--rethink ../results/nonterm/rethink_tail_items.csv]
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

REASON = Path(__file__).resolve().parent.parent
LAMBDAS = (0.5, 1, 2, 4, 8)
MARGIN_CUTS = (1, 2, 4)


def med(xs):
    xs = sorted(xs)
    if not xs:
        return ""
    n = len(xs)
    return round(xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2, 2)


def frac(xs, f):
    return round(sum(1 for x in xs if f(x)) / len(xs), 3) if xs else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REASON / "results" / "h3"))
    ap.add_argument("--out_dir", default=None, help="출력 폴더 (기본: --dir)")
    ap.add_argument("--rethink", default=str(REASON / "results" / "nonterm" / "rethink_tail_items.csv"),
                    help="rethink_tail.py 결과가 있으면 미종료 문항의 유형(rethink_wait 등)을 붙인다")
    args = ap.parse_args()

    rtype = {}
    if os.path.exists(args.rethink):
        for r in csv.DictReader(open(args.rethink)):
            rtype[(r["cond"], r["unique_id"])] = r["type"]

    points, skipped, items = [], defaultdict(int), defaultdict(int)
    for f in sorted(glob.glob(os.path.join(args.dir, "h3__*.jsonl"))):
        for line in open(f):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            cond = "full" if o["method"] == "full" else f'{o["method"]}_b{o["budget"]}'
            if o["out_of_nucleus"] > 0:
                skipped[cond] += 1
                continue
            items[cond] += 1
            hes = set(o["hes_ids"])
            group = "finished" if o["finished"] else (rtype.get((cond, o["unique_id"])) or "nonterm")
            for p in o["probes"]:
                re_entry = p["chosen"] in hes
                nonhes_top = max([v for i, v in p["top"] if i not in hes and i != o["think_id"]] or [float("-inf")])
                row = {"cond": cond, "unique_id": o["unique_id"], "group": group, "step": p["step"],
                       "re_entry": int(re_entry), "think_rank": p["think_rank"],
                       "margin": round(p["chosen_logit"] - p["think_logit"], 3) if re_entry else "",
                       "hes_minus_think": round(p["hes_max_logit"] - p["think_logit"], 3),
                       "hes_top1": int(p["top"][0][0] in hes),
                       "hes_minus_other": round(p["hes_max_logit"] - nonhes_top, 3)}
                for lam in LAMBDAS:
                    row[f"flip@{lam}"] = int(re_entry and p["think_logit"] > max(p["hes_max_logit"] - lam, nonhes_top))
                for lam in LAMBDAS:
                    row[f"other@{lam}"] = int(re_entry and nonhes_top > p["hes_max_logit"] - lam)
                points.append(row)

    out = Path(args.out_dir or args.dir)
    out.mkdir(parents=True, exist_ok=True)
    if not points:
        print("분석할 지점 없음")
        return
    with open(out / "logit_margin_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]))
        w.writeheader()
        w.writerows(points)

    def order(c):
        return (-1, "") if c == "full" else (int(c.split("_b")[1]), c)

    rows = []
    by = defaultdict(list)
    for p in points:
        by[p["cond"]].append(p)
    for c in sorted(by, key=order):
        for grp in ("all", "nonterm_any", "finished"):
            ps = by[c]
            if grp == "finished":
                ps = [p for p in ps if p["group"] == "finished"]
            elif grp == "nonterm_any":
                ps = [p for p in ps if p["group"] != "finished"]
            re_ = [p for p in ps if p["re_entry"]]
            other = [p for p in ps if not p["re_entry"]]
            if not re_:
                continue
            m = [p["margin"] for p in re_]
            row = {"cond": c, "group": grp, "items": items[c], "skipped_items": skipped[c],
                   "re_entries": len(re_), "margin_median": med(m)}
            for cut in MARGIN_CUTS:
                row[f"margin<{cut}"] = frac(m, lambda x, cut=cut: x < cut)
            row["think_top1"] = frac(re_, lambda p: p["think_rank"] == 1)
            row["think_top2"] = frac(re_, lambda p: p["think_rank"] <= 2)
            row["think_top2_at_other_boundaries"] = frac(other, lambda p: p["think_rank"] <= 2)
            for lam in LAMBDAS:
                row[f"flip@{lam}"] = frac(re_, lambda p, lam=lam: p[f"flip@{lam}"] == 1)
            row["hes_top1"] = frac(re_, lambda p: p["hes_top1"] == 1)
            row["other_diff_median"] = med([p["hes_minus_other"] for p in re_])
            for lam in LAMBDAS:
                row[f"other@{lam}"] = frac(re_, lambda p, lam=lam: p[f"other@{lam}"] == 1)
            rows.append(row)
    with open(out / "logit_margin.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'cond':<11}{'group':<12}{'진입':>6}{'margin중앙':>10}{'<1':>7}{'<2':>7}{'<4':>7}{'think≤2위':>10}{'(다른경계)':>11}"
          + "".join(f"{'flip@' + str(l):>9}" for l in LAMBDAS))
    for r in rows:
        print(f"{r['cond']:<11}{r['group']:<12}{r['re_entries']:>6}{str(r['margin_median']):>10}{str(r['margin<1']):>7}"
              f"{str(r['margin<2']):>7}{str(r['margin<4']):>7}{str(r['think_top2']):>10}{str(r['think_top2_at_other_boundaries']):>11}"
              + "".join(f"{str(r['flip@' + str(l)]):>9}" for l in LAMBDAS))
    if any(skipped.values()):
        print(f"\n재생 캐시가 어긋나 뺀 문항: {dict(skipped)}")
    print(f"\n저장: {out / 'logit_margin_points.csv'}, {out / 'logit_margin.csv'}")


if __name__ == "__main__":
    main()
