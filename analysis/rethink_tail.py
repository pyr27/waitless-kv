"""재추론형 분류: 미종료 문항의 출력 끝 30% 구간(tail) 기준 판정

판정 순서 (미종료 문항만)
  1) collapse: 끝 1024토큰 안 2~30토큰 구절 5회 연속 반복
  2) rethink_wait: tail 안 망설임 재진입(재검토 동반) 1천 토큰당 5회 이상
       재진입: 망설임 표현으로 시작하는 문장
       재검토: 검토 단서어 포함 또는 단어 4-gram 30% 이상 중복
  3) rethink_silent: tail 안 60% 이상 중복 문단 1천 토큰당 2개 이상
  4) other
문턱(5, 2): 종료 문항의 tail 분포 기준 임시값
출력: rethink_tail_items.csv, rethink_tail_summary.csv, rethink_label30.md (라벨 양식)
실행: python rethink_tail.py [--partial] [--dir ...]
"""
import argparse
import csv
import glob
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

from h1_nonterm_rate import has_loop

REASON = Path(__file__).resolve().parent.parent
HES = re.compile(r"^(?:But\s+wait|Wait|Hmm+|Hold\s+on|Alternatively|Actually|Oh|Hmm,|No,\s*wait|Let\s+me\s+(?:check|verify|double[- ]check|re))\b", re.I)
CUE = re.compile(r"\b(check|verify|again|earlier|before|mistake|wrong|recalculat|recompute|re-?examin|double[- ]check|confirm|correct|previous)\w*", re.I)
ANS = re.compile(r"\\boxed\{|answer is|final answer", re.I)
TAIL = 0.3
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def shingles(words, n=4):
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def analyze(text):
    """재진입·재검토·무언 반복 집계"""
    sents = [s for s in SENT.split(text) if s and s.strip()]
    seen = set()
    pos = 0
    paras_rep = []  # 무언 반복 문단 위치 (글자)
    entries = []  # (글자 위치, 재검토 여부)
    silent = 0
    first_ans = None
    i = 0
    # 문단 단위 무언 반복
    ppos = 0
    for para in re.split(r"\n\s*\n", text):
        q = text.find(para, ppos)
        ppos = q if q >= 0 else ppos
        w = para.split()
        sh = shingles(w)
        if len(w) >= 8 and sh and not HES.match(para.strip()):
            if len(sh & seen) / len(sh) >= 0.6:
                silent += 1
                paras_rep.append(ppos)
        seen |= sh
    seen = set()
    # 문장 단위 재진입 (다음 재진입 전까지 한 구간)
    cur = None
    for s in sents:
        st = s.strip()
        p = text.find(st, pos)
        pos = p if p >= 0 else pos
        if first_ans is None and ANS.search(st):
            first_ans = pos
        w = st.split()
        sh = shingles(w)
        if HES.match(st):
            if cur is not None:
                entries.append(cur)
            cur = [pos, bool(CUE.search(st)), set(), set(seen)]
        if cur is not None:
            cur[1] = cur[1] or bool(CUE.search(st))
            cur[2] |= sh
        seen |= sh
    if cur is not None:
        entries.append(cur)
    out = []
    for p, cue, sh, before in entries:
        overlap = len(sh & before) / len(sh) if sh else 0.0
        out.append((p, cue or overlap >= 0.3))
    return out, silent, first_ans, paras_rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REASON / "results" / "nonterm"))
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "nonterm__*.jsonl")))
    files = [f for f in files if args.partial or not f.endswith(".partial.jsonl")]

    items = []
    for f in files:
        for line in open(f):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            cond = "full" if o["method"] == "full" else f'{o["method"]}_b{o["budget"]}'
            text = o["gen_text"]
            ent, silent, first_ans, reps = analyze(text)
            L = max(1, len(text))
            cut, tail_tok = L * (1 - TAIL), max(1.0, o["n_gen"] * TAIL)
            tail_reexam_1k = 1000 * sum(1 for p, r in ent if r and p >= cut) / tail_tok
            tail_silent_1k = 1000 * sum(1 for p in reps if p >= cut) / tail_tok
            to_tok = lambda c: c / L * o["n_gen"]  # 글자 위치 → 토큰 위치 근사
            n_re = sum(e[1] for e in ent)
            ev = o.get("eviction_start_gen")
            after_ev = sum(1 for p, _ in ent if ev is not None and to_tok(p) >= ev)
            after_ans = sum(1 for p, _ in ent if first_ans is not None and p > first_ans)
            if not o["nonterm"]:
                typ = ""
            elif has_loop(o["gen_ids"]):
                typ = "collapse"
            elif tail_reexam_1k >= 5:
                typ = "rethink_wait"
            elif tail_silent_1k >= 2:
                typ = "rethink_silent"
            else:
                typ = "other"
            items.append({
                "cond": cond, "unique_id": o["unique_id"], "level": o.get("level"), "nonterm": int(o["nonterm"]),
                "type": typ, "n_gen": o["n_gen"], "entries": len(ent), "reexam_entries": n_re,
                "entries_per_1k": round(1000 * len(ent) / max(1, o["n_gen"]), 2), "silent_repeat_paras": silent,
                "tail_reexam_per_1k": round(tail_reexam_1k, 2), "tail_silent_per_1k": round(tail_silent_1k, 2),
                "answer_seen": int(first_ans is not None), "entries_after_answer": after_ans,
                "entries_after_evict_frac": round(after_ev / len(ent), 3) if ent and ev is not None else "",
                "_tail": text[-1500:],
            })

    out = Path(args.dir)
    keys = [k for k in items[0] if not k.startswith("_")]
    with open(out / "rethink_tail_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)

    def order(c):
        return (-1, "") if c == "full" else (int(c.split("_b")[1]), c)

    by = defaultdict(list)
    for it in items:
        by[it["cond"]].append(it)
    rows = []
    for c in sorted(by, key=order):
        g = by[c]
        nt = [x for x in g if x["nonterm"]]
        fin = [x for x in g if not x["nonterm"]]
        k = lambda t: sum(x["type"] == t for x in nt)
        mean = lambda xs, key: round(sum(x[key] for x in xs) / len(xs), 2) if xs else ""
        rows.append({
            "cond": c, "n": len(g), "nonterm": len(nt), "collapse": k("collapse"),
            "rethink_wait": k("rethink_wait"), "rethink_silent": k("rethink_silent"), "other": k("other"),
            "rethink_wait_share": round(k("rethink_wait") / len(nt), 3) if nt else "",
            "entries_per_1k_nonterm": mean(nt, "entries_per_1k"), "entries_per_1k_finished": mean(fin, "entries_per_1k"),
            "silent_paras_nonterm": mean(nt, "silent_repeat_paras"), "silent_paras_finished": mean(fin, "silent_repeat_paras"),
            "tail_reexam_1k_nonterm": mean(nt, "tail_reexam_per_1k"), "tail_silent_1k_nonterm": mean(nt, "tail_silent_per_1k"),
            "nonterm_answer_seen": sum(x["answer_seen"] for x in nt),
            "after_evict_frac_nonterm": mean([x for x in nt if x["entries_after_evict_frac"] != ""], "entries_after_evict_frac"),
        })
    with open(out / "rethink_tail_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'cond':<12}{'n':>4}{'미종료':>6}{'붕괴':>5}{'재추론W':>8}{'재추론S':>8}{'기타':>5}{'W비중':>7}{'재진입/1k(미/끝)':>18}{'무언반복(미/끝)':>16}{'답본뒤':>7}")
    for r in rows:
        print(f"{r['cond']:<12}{r['n']:>4}{r['nonterm']:>6}{r['collapse']:>5}{r['rethink_wait']:>8}{r['rethink_silent']:>8}{r['other']:>5}"
              f"{str(r['rethink_wait_share']):>7}{str(r['entries_per_1k_nonterm']) + ' / ' + str(r['entries_per_1k_finished']):>18}"
              f"{str(r['silent_paras_nonterm']) + ' / ' + str(r['silent_paras_finished']):>16}{r['nonterm_answer_seen']:>7}")

    # 사람 라벨 양식 30문항 (비붕괴 미종료 무작위, seed 0)
    pool = [x for x in items if x["nonterm"] and x["type"] != "collapse"]
    random.Random(0).shuffle(pool)
    with open(out / "rethink_label30.md", "w") as f:
        f.write("# 재추론형 사람 라벨 30문항\n\n각 문항 끝 1500자를 읽고 `사람 라벨:` 칸에 rethink_wait / rethink_silent / other 중 하나를 적는다.\n\n")
        for j, x in enumerate(pool[:30], 1):
            f.write(f"## {j}. {x['cond']} · {x['unique_id']} · level {x['level']}\n\n자동 판정: {x['type']} (tail 재검토 {x['tail_reexam_per_1k']}/1k, tail 무언 반복 {x['tail_silent_per_1k']}/1k, 전체 재진입 {x['entries']})\n\n사람 라벨: \n\n```\n{x['_tail']}\n```\n\n")
    print(f"\n저장: {out/'rethink_tail_items.csv'}, {out/'rethink_tail_summary.csv'}, {out/'rethink_label30.md'}")


if __name__ == "__main__":
    main()
