"""H6 λ 스윕: λ별 미종료율·정답률 변화, 약한 λ 구간과 무릎 판정

입력: λ=0 기준선 jsonl + λ 셀 jsonl (--dirs 여러 폴더 가능)
조건·λ별 집계
  미종료율: 상한 8192, --cutoff 4096 사후 절단
  λ=0 대비 짝 비교: McNemar 정확 검정 단측 (미종료 감소, 정답률 하락)
  정답률: math_verify 재채점, 없으면 \\boxed 답 LaTeX 정규화 비교
  재추론 진입 빈도: 망설임 표현 문장 시작 횟수 (1천 토큰당)
판정 (사전 기준)
  약한 λ 구간: 미종료 감소 p < alpha, 정답률 하락 acc_margin(기본 5%p) 이내
  무릎: 정답률 하락 p < alpha 최소 λ
  정점 대비 무릎: 정답률 정점 λ보다 큰 λ 중 정점 셀 대비 하락 p < alpha 최소 λ
  Level 1~3 / 4~5 별도
출력: <첫 번째 폴더>/lambda_sweep.csv, lambda_verdict.csv
실행: python h6_lambda_sweep.py --dirs ../results/nonterm ../results/lam [--partial]
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

try:
    from math_verify import parse as mv_parse, verify as mv_verify
except ImportError:
    mv_parse = mv_verify = None

HES = re.compile(r"(?:^|(?<=[.!?\n])\s*)(?:But\s+wait|Wait|Hmm+|Hold\s+on|Alternatively|Actually|Oh)\b")


def norm(s):
    s = str(s).strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("dfrac", "frac"),
                 ("tfrac", "frac"), ("$", ""), ("\\%", ""), ("%", ""), ("^\\circ", ""), ("^{\\circ}", "")]:
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return s.replace(" ", "").rstrip(".")


def grade(ans, gt):
    if not ans:
        return False
    if mv_verify is not None:
        try:
            return bool(mv_verify(mv_parse(f"${gt}$"), mv_parse(f"${ans}$")))
        except Exception:
            pass
    p, g = norm(ans), norm(gt)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-4
    except ValueError:
        return False


def tail_p(b, c):
    """P(X >= b), X ~ Bin(b+c, 0.5). 엇갈린 문항 없으면 None"""
    n = b + c
    if n == 0:
        return None
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--cutoff", type=int, default=4096, help="두 번째 미종료 기준 (온디바이스 4K)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--acc_margin", type=float, default=0.05, help="정답률이 λ=0보다 이만큼 넘게 낮으면 '유지 실패'")
    args = ap.parse_args()

    cells = defaultdict(dict)  # (cond, lam) -> {uid: rec}
    hashes = defaultdict(set)
    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "nonterm__*.jsonl"))):
            if f.endswith(".partial.jsonl") and not args.partial:
                continue
            for line in open(f):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cond = "full" if o["method"] == "full" else f'{o["method"]}_b{o["budget"]}'
                lam = float(o.get("penalty_lambda") or 0.0)
                text = o["gen_text"]
                cells[(cond, lam)][o["unique_id"]] = {
                    "nt": bool(o["nonterm"]),
                    "nt_cut": not (o["finished"] and o["n_gen"] <= args.cutoff),
                    "ok": grade(o.get("extracted_answer"), o["gt_answer"]),
                    "n_gen": o["n_gen"], "level": int(o.get("level") or 0),
                    "hes_1k": 1000 * len(HES.findall(text)) / max(1, o["n_gen"]),
                }
                hashes[(cond, lam)].add(o.get("code_hash"))

    conds = sorted({c for c, _ in cells}, key=lambda c: (-1, "") if c == "full" else (int(c.split("_b")[1]), c))
    groups = {"all": lambda r: True, "L1-3": lambda r: r["level"] <= 3, "L4-5": lambda r: r["level"] >= 4}
    rows, verdicts = [], []
    for cond in conds:
        lams = sorted(l for c, l in cells if c == cond)
        if 0.0 not in lams:
            print(f"[건너뜀] {cond}: λ=0 기준선이 없음")
            continue
        base_all = cells[(cond, 0.0)]
        for gname, gf in groups.items():
            weak, knee = [], None
            for lam in lams:
                cur_all = cells[(cond, lam)]
                ids = sorted(u for u in set(base_all) & set(cur_all) if gf(base_all[u]))
                if not ids:
                    continue
                n = len(ids)
                B = [base_all[u] for u in ids]
                C = [cur_all[u] for u in ids]
                nt, ok = sum(r["nt"] for r in C), sum(r["ok"] for r in C)
                row = {"cond": cond, "group": gname, "lambda": lam, "n": n,
                       "nonterm": round(nt / n, 3), "nonterm_ci": "%s~%s" % wilson(nt, n),
                       f"nonterm_cut{args.cutoff}": round(sum(r["nt_cut"] for r in C) / n, 3),
                       "acc": round(ok / n, 3), "acc_ci": "%s~%s" % wilson(ok, n),
                       "mean_tokens": round(sum(r["n_gen"] for r in C) / n),
                       "hes_per_1k": round(sum(r["hes_1k"] for r in C) / n, 2),
                       "code_hash": "/".join(sorted(h or "?" for h in hashes[(cond, lam)])),
                       "d_nonterm": "", "nt_b/c": "", "p_nonterm_down": "", "d_acc": "", "acc_b/c": "", "p_acc_down": ""}
                if lam > 0:
                    b1 = sum(x["nt"] and not y["nt"] for x, y in zip(B, C))
                    c1 = sum(y["nt"] and not x["nt"] for x, y in zip(B, C))
                    b2 = sum(x["ok"] and not y["ok"] for x, y in zip(B, C))
                    c2 = sum(y["ok"] and not x["ok"] for x, y in zip(B, C))
                    p1, p2 = tail_p(b1, c1), tail_p(b2, c2)
                    d_nt = (nt - sum(r["nt"] for r in B)) / n
                    d_ac = (ok - sum(r["ok"] for r in B)) / n
                    row.update({"d_nonterm": round(d_nt, 3), "nt_b/c": f"{b1}/{c1}",
                                "p_nonterm_down": "" if p1 is None else round(p1, 4),
                                "d_acc": round(d_ac, 3), "acc_b/c": f"{b2}/{c2}",
                                "p_acc_down": "" if p2 is None else round(p2, 4)})
                    if p1 is not None and p1 < args.alpha and d_ac >= -args.acc_margin:
                        weak.append(lam)
                    if knee is None and p2 is not None and p2 < args.alpha:
                        knee = lam
                rows.append(row)
            # 정점 대비 무릎
            accs = {}
            for lam in lams:
                ids = [u for u in set(base_all) & set(cells[(cond, lam)]) if gf(base_all[u])]
                if ids:
                    accs[lam] = sum(cells[(cond, lam)][u]["ok"] for u in ids) / len(ids)
            peak = max(accs, key=lambda l: (accs[l], -l)) if accs else None
            knee_peak = None
            for lam in lams:
                if peak is None or lam <= peak or lam not in accs:
                    continue
                P, Q = cells[(cond, peak)], cells[(cond, lam)]
                ids = [u for u in set(P) & set(Q) if gf(base_all.get(u, P[u]))]
                b = sum(P[u]["ok"] and not Q[u]["ok"] for u in ids)
                c = sum(Q[u]["ok"] and not P[u]["ok"] for u in ids)
                pv = tail_p(b, c)
                if pv is not None and pv < args.alpha:
                    knee_peak = lam
                    break
            verdicts.append({"cond": cond, "group": gname, "lambdas": " ".join(f"{l:g}" for l in lams),
                             "weak_zone": " ".join(f"{l:g}" for l in weak) or "없음",
                             "knee": "없음" if knee is None else f"{knee:g}",
                             "acc_peak_lambda": "" if peak is None else f"{peak:g}",
                             "knee_vs_peak": "없음" if knee_peak is None else f"{knee_peak:g}"})

    if not rows:
        print("분석할 셀 없음")
        return
    out = args.dirs[0]
    for name, data in (("lambda_sweep.csv", rows), ("lambda_verdict.csv", verdicts)):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    print(f"채점: {'math_verify' if mv_verify else 'LaTeX 정규화 비교 (math_verify 없음)'}\n")
    print(f"{'cond':<12}{'λ':>5}{'n':>5}{'미종료':>8}{'Δ':>8}{'b/c':>7}{'p↓':>8}{'@' + str(args.cutoff):>8}{'정답률':>8}{'Δ':>8}{'b/c':>7}{'p↓':>8}{'토큰':>7}{'망설임/1k':>10}  hash")
    for r in rows:
        if r["group"] != "all":
            continue
        print(f"{r['cond']:<12}{r['lambda']:>5g}{r['n']:>5}{r['nonterm']:>8.2f}{str(r['d_nonterm']):>8}{r['nt_b/c']:>7}{str(r['p_nonterm_down']):>8}"
              f"{r[f'nonterm_cut{args.cutoff}']:>8.2f}{r['acc']:>8.2f}{str(r['d_acc']):>8}{r['acc_b/c']:>7}{str(r['p_acc_down']):>8}"
              f"{r['mean_tokens']:>7}{r['hes_per_1k']:>10}  {r['code_hash']}")
    # 무압축 대조: 같은 λ의 eviction 조건 Δ vs 무압축 Δ
    allr = {(r["cond"], r["lambda"]): r for r in rows if r["group"] == "all"}
    lam_pos = sorted({l for (c, l) in allr if l > 0 and c == "full"})
    if lam_pos:
        print("\n무압축 대조 (미종료율 변화 Δ, 괄호는 λ=0 미종료율 대비 줄어든 비율)")
        print(f"{'cond':<12}" + "".join(f"{'λ=' + format(l, 'g'):>18}" for l in lam_pos))
        for cond in conds:
            cellsr = []
            for l in lam_pos:
                r, b0 = allr.get((cond, l)), allr.get((cond, 0.0))
                if r is None or b0 is None or r["d_nonterm"] == "":
                    cellsr.append(f"{'-':>18}")
                    continue
                rel = -r["d_nonterm"] / b0["nonterm"] if b0["nonterm"] else 0
                extra = "" if cond == "full" else f" vs full {r['d_nonterm'] - allr[('full', l)]['d_nonterm']:+.2f}"
                cellsr.append(f"{r['d_nonterm']:+.2f} ({rel:.0%}){extra}".rjust(18) if cond == "full" else f"{r['d_nonterm']:+.2f}({rel:.0%}){extra}".rjust(18))
            print(f"{cond:<12}" + "".join(cellsr))
        print("  vs full = 그 조건의 Δ − 무압축의 Δ. 음수면 eviction 조건에서 페널티가 미종료를 더 많이 줄였다는 뜻")
    print(f"\n판정 (미종료 감소 p<{args.alpha}, 정답률 하락 허용 {args.acc_margin * 100:g}%p)")
    for v in verdicts:
        print(f"  {v['cond']:<12}{v['group']:<6} λ={v['lambdas']:<16} 약한 λ 구간: {v['weak_zone']:<12} 무릎(λ=0 대비): {v['knee']:<5} 정답률 정점 λ={v['acc_peak_lambda']:<4} 정점 대비 무릎: {v['knee_vs_peak']}")
    print(f"\n저장: {os.path.join(out, 'lambda_sweep.csv')}, {os.path.join(out, 'lambda_verdict.csv')}")


if __name__ == "__main__":
    main()
