#!/usr/bin/env python
"""Full 기준선 점검: check_generate.py 결과를 기존 full 기준선(우리 루프, 우리 프롬프트, 상한 8192)과 같은 문항끼리 비교.

비교 항목: 미종료, 정답률(math_verify, 답이 없으면 오답), 끝낸 문항의 생성 길이, McNemar 단측 p.
실행: python analysis/check_baseline.py [--dir results/check]
입력: <dir>/base__full__max8192__seed42.jsonl (기준선), <dir>/check__*.jsonl (점검)
출력: <dir>/check_summary.csv, <dir>/check_by_level.csv
"""
import argparse, csv, glob, json, os, statistics
from math import comb
from math_verify import parse as mvp, verify as mvv


def load(p):
    return {r["unique_id"]: r for r in map(json.loads, open(p)) if r}


def correct(r):
    if r.get("correct_mv") is not None:
        return bool(r["correct_mv"])
    if not r.get("extracted_answer"):
        return False
    try:
        return bool(mvv(mvp(f"${r['gt_answer']}$"), mvp(f"${r['extracted_answer']}$")))
    except Exception:
        return False


def p_one_sided(win, lose):
    n = win + lose
    return sum(comb(n, k) for k in range(win, n + 1)) / 2 ** n if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "..", "results", "check"))
    a = ap.parse_args()
    base = load(os.path.join(a.dir, "base__full__max8192__seed42.jsonl"))
    rows, lv_rows = [], []
    for p in sorted(glob.glob(os.path.join(a.dir, "check__*.jsonl"))):
        c = load(p)
        ids = [i for i in c if i in base]
        cb = {i: correct(base[i]) for i in ids}
        cc = {i: correct(c[i]) for i in ids}
        nt_b = sum(bool(base[i]["nonterm"]) for i in ids)
        nt_c = sum(bool(c[i]["nonterm"]) for i in ids)
        base_only_nt = sum(bool(base[i]["nonterm"]) and not c[i]["nonterm"] for i in ids)
        check_only_nt = sum(bool(c[i]["nonterm"]) and not base[i]["nonterm"] for i in ids)
        base_only_ok = sum(cb[i] and not cc[i] for i in ids)
        check_only_ok = sum(cc[i] and not cb[i] for i in ids)
        fin = [c[i]["n_gen"] for i in ids if not c[i]["nonterm"]]
        r0 = c[ids[0]]
        rows.append({
            "check": os.path.basename(p).replace(".jsonl", ""),
            "mode": r0.get("check_mode"), "prompt": r0.get("prompt_variant"), "max_new_tokens": r0.get("max_new_tokens"),
            "n": len(ids),
            "nonterm_base": nt_b, "nonterm_check": nt_c,
            "nonterm_base_only": base_only_nt, "nonterm_check_only": check_only_nt,
            "p_nonterm_two_sided": float(f"{min(1.0, 2 * p_one_sided(max(base_only_nt, check_only_nt), min(base_only_nt, check_only_nt))):.3g}"),
            "acc_base": sum(cb.values()), "acc_check": sum(cc.values()),
            "correct_base_only": base_only_ok, "correct_check_only": check_only_ok,
            "p_acc_two_sided": float(f"{min(1.0, 2 * p_one_sided(max(base_only_ok, check_only_ok), min(base_only_ok, check_only_ok))):.3g}"),
            "finished_len_median": statistics.median(fin) if fin else "",
            "finished_over_8192": sum(n > 8192 for n in fin),
        })
        for lv in range(1, 6):
            s = [i for i in ids if c[i]["level"] == lv]
            lv_rows.append({"check": rows[-1]["check"], "level": lv, "n": len(s),
                            "nonterm_base": sum(bool(base[i]["nonterm"]) for i in s),
                            "nonterm_check": sum(bool(c[i]["nonterm"]) for i in s),
                            "acc_base": sum(cb[i] for i in s), "acc_check": sum(cc[i] for i in s)})
    for name, data in (("check_summary.csv", rows), ("check_by_level.csv", lv_rows)):
        with open(os.path.join(a.dir, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
