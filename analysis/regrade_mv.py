#!/usr/bin/env python
"""correct_mv가 None인 행을 math_verify로 재채점해 jsonl을 제자리 갱신."""
import json, glob, os, sys
from math_verify import parse as mvp, verify as mvv
pats = sys.argv[1:] or ["/data/debora1628/h2kv/results/nonterm/*lam*__seed42.jsonl"]
for pat in pats:
    for p in sorted(glob.glob(pat)):
        if p.endswith(".partial.jsonl"): continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        fixed = 0
        for r in rows:
            if r.get("correct_mv") is None and r.get("extracted_answer"):
                try:
                    r["correct_mv"] = bool(mvv(mvp(f"${r['gt_answer']}$"), mvp(f"${r['extracted_answer']}$")))
                    fixed += 1
                except Exception:
                    pass
        if fixed:
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, p)
        print(f"{os.path.basename(p)[:60]}  재채점 {fixed}행")
