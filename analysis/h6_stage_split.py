"""미종료의 생각 단계 / 답 단계 분리

생각 단계: 상한 안에 </think> 못 닫음 (재추론형 후보)
답 단계: </think> 뒤 EOS 없이 상한 도달
  답반복: \\boxed 또는 "Final Answer" 3회 이상
  답단계재추론: 망설임·재검토 표현 3회 이상
  기타
eviction이 만든 미종료: λ=0 무압축 종료 + λ=0 해당 조건 미종료 문항
실행: python h6_stage_split.py [--dirs ../results/nonterm ../results/lam] [--cutoff 4096]
출력: ../results/lam/stage_split[_cut4096].csv
"""
import argparse, csv, glob, json, os, re, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h1_nonterm_rate import has_loop  # noqa: E402

RECHECK = re.compile(r"\b(?:Wait|wait|Hmm|Actually|Alternatively|However|Maybe|Perhaps)\b|Let me (?:check|verify|double|try again|re)|made a mistake|re-?check|re-?calculate")

def cond_of(o):
    return "full" if o["method"] == "full" else f'{o["method"]}_b{o["budget"]}'

def load(dirs):
    cells = defaultdict(dict)
    for d in dirs:
        for f in glob.glob(os.path.join(d, "nonterm__*.jsonl")):
            if f.endswith(".partial.jsonl"):
                continue
            for l in open(f):
                o = json.loads(l)
                cells[(cond_of(o), float(o.get("penalty_lambda") or 0))][o["unique_id"]] = o
    return cells

def stage(o, cut):
    """'fin' | 'think' | 'answer'"""
    if cut:
        fin = o["finished"] and o["n_gen"] <= cut
        closed = o["think_close_pos"] is not None and o["think_close_pos"] < cut
    else:
        fin, closed = o["finished"], o["think_closed"]
    if fin:
        return "fin"
    return "answer" if closed else "think"

def answer_kind(o):
    t = o["gen_text"]
    a = t.split("</think>", 1)[1] if "</think>" in t else t
    if a.count("\\boxed") >= 3 or a.count("Final Answer") >= 3:
        return "답반복"
    if len(RECHECK.findall(a)) >= 3:
        return "답단계재추론"
    return "기타"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=[os.path.join(HERE, "..", "results", "nonterm"), os.path.join(HERE, "..", "results", "lam")])
    ap.add_argument("--cutoff", type=int, default=0)
    a = ap.parse_args()
    cells = load(a.dirs)
    base_full = cells.get(("full", 0.0), {})
    rows = []
    order = lambda k: (0 if k[0] == "full" else int(k[0].split("_b")[1]), k[0], k[1])
    for (c, lam) in sorted(cells, key=order):
        R = cells[(c, lam)]
        st = {u: stage(o, a.cutoff) for u, o in R.items()}
        n = len(R)
        th = sum(s == "think" for s in st.values()); an = sum(s == "answer" for s in st.values())
        kinds = defaultdict(int); loops = 0
        for u, s in st.items():
            if s == "answer":
                kinds[answer_kind(R[u])] += 1
                loops += has_loop(R[u]["gen_ids"])
        row = {"cond": c, "lambda": lam, "n": n, "미종료": th + an, "생각단계": th, "답단계": an,
               "답반복": kinds["답반복"], "답단계재추론": kinds["답단계재추론"], "답기타": kinds["기타"], "답단계중반복붕괴": loops}
        base = cells.get((c, 0.0), {})
        if c != "full" and base and base_full:
            ev = [u for u in base if stage(base_full[u], a.cutoff) == "fin" and stage(base[u], a.cutoff) != "fin" and u in R]
            row["evict만든미종료"] = len(ev)
            row["→끝남"] = sum(st[u] == "fin" for u in ev)
            row["→생각단계"] = sum(st[u] == "think" for u in ev)
            row["→답단계"] = sum(st[u] == "answer" for u in ev)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = os.path.join(HERE, "..", "results", "lam", f"stage_split{'_cut%d' % a.cutoff if a.cutoff else ''}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"상한 {a.cutoff or 8192}  (생각단계 = </think> 전에 잘림, 답단계 = </think> 뒤에 잘림)")
    print(f"{'cond':<12}{'λ':>4}{'미종료':>6}{'생각':>6}{'답':>5}{'답반복':>7}{'답재추론':>8}{'답기타':>6}{'반복붕괴':>8}   evict만든 미종료 → 끝남/생각/답")
    for r in rows:
        e = f"{r['evict만든미종료']:>3} → {r['→끝남']}/{r['→생각단계']}/{r['→답단계']}" if "evict만든미종료" in r else ""
        print(f"{r['cond']:<12}{r['lambda']:>4g}{r['미종료']:>6}{r['생각단계']:>6}{r['답단계']:>5}{r['답반복']:>7}{r['답단계재추론']:>8}{r['답기타']:>6}{r['답단계중반복붕괴']:>8}   {e}")
    print("저장:", os.path.normpath(out))

if __name__ == "__main__":
    main()
