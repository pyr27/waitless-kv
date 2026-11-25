#!/usr/bin/env python
"""
classify.py — 미종료 양상 분류 v2 (H2 · H4 · H5)

행마다
  type         finished | collapse_early | rereason_collapse(전이) | rereason | other
  n_entries    재추론 진입 횟수 (run 단위: RUN_GAP 토큰 이내 연속은 1회)
  n_entries_raw            (토큰 단위)
  first_entry  첫 진입 위치 (생성 토큰 인덱스), 없으면 None
  loop_start   붕괴 개시 위치, n_entries_before_loop = 루프 전 진입 run 수

분류 순서
  finished == True                              -> finished
  loop_start 있음 + 루프 전 진입 run >= TRANS_MIN -> rereason_collapse (재추론하다 붕괴)
  loop_start 있음 + 루프 전 진입 run <  TRANS_MIN -> collapse_early
  루프 없음 + 진입 run >= 1                      -> rereason
  else                                          -> other
지표: 재추론시작% = (rereason+전이)/미종료, 붕괴로끝남% = (조기붕괴+전이)/미종료

사용
  MODEL=<모델경로> RESULTS=<jsonl폴더> OUTDIR=<출력폴더> python classify.py
  CUTOFF=4096 python classify.py     # 토큰 절단 후 재판정 (온디바이스 4K 기준)
  MINL=2 MAXL=30 REPS=5 RUN_GAP=2 TRANS_MIN=3 python classify.py
  λ 셀 포함 폴더를 주면 penalty_lambda 별로 행이 나뉜다. .partial.jsonl 은 건너뛴다.
"""

import os, glob, json
import numpy as np

LAAT    = os.environ.get("LAAT", "/data/debora1628/LAAT")
RESULTS = os.environ.get("RESULTS", os.path.join(LAAT, "results"))
OUTDIR  = os.environ.get("OUTDIR", os.path.join(LAAT, "classified"))
MODEL   = os.environ.get("MODEL", "/data/debora1628/models/R1-Distill-Qwen-1.5B")
MINL    = int(os.environ.get("MINL", 2))
MAXL    = int(os.environ.get("MAXL", 30))
REPS    = int(os.environ.get("REPS", 5))
RUN_GAP = int(os.environ.get("RUN_GAP", 2))
TRANS_MIN = int(os.environ.get("TRANS_MIN", 3))  # 루프 전 진입 run 이 이 이상이면 전이형
CUTOFF  = int(os.environ.get("CUTOFF", 0))   # >0 이면 그 토큰 수에서 절단해 재판정
if not os.path.isabs(RESULTS):
    RESULTS = os.path.join(LAAT, RESULTS)
if not os.path.isabs(OUTDIR):
    OUTDIR = os.path.join(LAAT, OUTDIR)

# ----- 공유 정의 (로짓 분석에 전달한 것과 동일) -----
ENTRY_WORDS  = ["Wait", "Maybe", "Hmm", "Actually", "Alternatively",
                "Perhaps", "Suppose", "Or", "Oh", "Hold", "But"]
BOUNDARY_END = (".", "?", "!", "\n", ":")


# ----------------------------------------------------------------------
def loop_start(ids):
    """h3_measure.py 와 동일. 길이 MINL..MAXL 단위가 REPS 회 연속 반복되는 가장 이른 위치."""
    a = np.asarray(ids); n = len(a); best = None
    for L in range(MINL, MAXL + 1):
        if n < REPS * L:
            continue
        eq = (a[:-L] == a[L:]).astype(np.int32)
        w = (REPS - 1) * L
        if len(eq) < w:
            continue
        cs = np.concatenate([[0], np.cumsum(eq)])
        hit = np.flatnonzero((cs[w:] - cs[:-w]) == w)
        if hit.size:
            i = int(hit[0]); best = i if best is None else min(best, i)
    return best


def build_sets(tok):
    """어휘 전체를 한 번 디코드 -> (경계로 끝나는 토큰 id 집합, 진입 토큰 id 집합)"""
    boundary = set()
    for i in range(len(tok)):
        try:
            s = tok.decode([i])
        except Exception:
            continue
        if s and s.rstrip().endswith(BOUNDARY_END):
            boundary.add(i)
    entry = set()
    for w in ENTRY_WORDS:
        for form in (w, "Ġ" + w):
            i = tok.convert_tokens_to_ids(form)
            if i is not None and i != tok.unk_token_id:
                entry.add(i)
    return boundary, entry


def entries(ids, boundary, entry, upto=None):
    """경계 직후 진입 토큰 위치(토큰 단위)와 run 단위 개수. upto 가 있으면 그 위치 이전만."""
    n = len(ids) if upto is None else min(len(ids), upto)
    raw = [i for i in range(1, n) if ids[i - 1] in boundary and ids[i] in entry]
    if n > 0 and ids[0] in entry:
        raw.insert(0, 0)
    runs = 0; last = None
    for p in raw:
        if last is None or p - last > RUN_GAP:
            runs += 1
        last = p
    return raw, runs


def classify_row(r, boundary, entry):
    ids = r.get("gen_ids") or []
    out = dict(type=None, n_entries=0, n_entries_raw=0, first_entry=None,
               loop_start=None, n_entries_before_loop=None)
    raw, runs = entries(ids, boundary, entry)
    out["n_entries_raw"] = len(raw); out["n_entries"] = runs
    out["first_entry"] = raw[0] if raw else None
    if r.get("finished") is True:
        out["type"] = "finished"; return out
    ls = loop_start(ids)
    out["loop_start"] = ls
    if ls is not None:
        _, before = entries(ids, boundary, entry, upto=ls)
        out["n_entries_before_loop"] = before
        out["type"] = "rereason_collapse" if before >= TRANS_MIN else "collapse_early"
    elif runs >= 1:
        out["type"] = "rereason"
    else:
        out["type"] = "other"
    return out

def cell_key(r):
    return (str(r.get("method")), int(r.get("budget", -1)),
            int(r.get("recent", -1)), r.get("penalty_lambda", 0))


# ----------------------------------------------------------------------
def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    boundary, entry = build_sets(tok)
    print(f"경계 토큰 {len(boundary)}개 / 진입 토큰 {len(entry)}개  "
          f"(MINL={MINL} MAXL={MAXL} REPS={REPS} RUN_GAP={RUN_GAP})")

    files = sorted(f for f in glob.glob(os.path.join(RESULTS, "*.jsonl")) if not f.endswith(".partial.jsonl"))
    if not files:
        print("jsonl 없음:", RESULTS); return
    os.makedirs(OUTDIR, exist_ok=True)

    cells = {}
    for p in files:
        name = os.path.basename(p)
        out_p = os.path.join(OUTDIR, "classified_" + name)
        n = 0
        with open(p) as f, open(out_p, "w") as g:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if CUTOFF > 0:
                    r["gen_ids"] = (r.get("gen_ids") or [])[:CUTOFF]
                    r["finished"] = bool(r.get("finished")) and r.get("n_gen", 0) <= CUTOFF
                c = classify_row(r, boundary, entry)
                slim = {k: r.get(k) for k in ("unique_id", "finished", "n_gen", "level",
                                              "method", "budget", "recent", "penalty_lambda",
                                              "eviction_start_gen")}
                slim.update(c)
                g.write(json.dumps(slim, ensure_ascii=False) + "\n")
                cells.setdefault(cell_key(r), []).append(c)
                n += 1
        print(f"  {name:<48} {n:4d}행 -> {os.path.basename(out_p)}")

    # ---------------- 셀별 요약 (= H2 표) ----------------
    print("\n" + "=" * 100)
    print("셀별 양상  (재추론형 비율 = rereason / 미종료)")
    print("=" * 100)
    print(f"{'기법':>8} {'예산':>7} {'recent':>7} {'λ':>5} {'n':>4} {'종료':>5} "
          f"{'조기붕괴':>6} {'전이':>5} {'재추론':>6} {'기타':>5} {'미종료':>6} {'재추론%':>7} {'붕괴%':>6} {'진입med':>7}")
    rows_out = []
    for k in sorted(cells, key=lambda x: (x[0], x[3], x[1], x[2])):
        cs = cells[k]
        n = len(cs)
        fin = sum(1 for c in cs if c["type"] == "finished")
        ce  = sum(1 for c in cs if c["type"] == "collapse_early")
        rc_ = sum(1 for c in cs if c["type"] == "rereason_collapse")
        rer = sum(1 for c in cs if c["type"] == "rereason")
        oth = sum(1 for c in cs if c["type"] == "other")
        non = ce + rc_ + rer + oth
        col = ce + rc_
        pct = (rer + rc_) / non if non else float("nan")
        pcol = col / non if non else float("nan")
        med = float(np.median([c["n_entries"] for c in cs if c["type"] != "finished"])) if non else float("nan")
        m, b, rc, lam = k
        print(f"{m:>8} {b:>7} {rc:>7} {lam!s:>5} {n:>4} {fin:>5} {ce:>6} {rc_:>5} {rer:>6} {oth:>5} "
              f"{non:>6} {pct:>7.0%} {pcol:>6.0%} {med:>7.0f}")
        rows_out.append(dict(method=m, budget=b, recent=rc, penalty_lambda=lam, n=n,
                             finished=fin, collapse_early=ce, rereason_collapse=rc_, rereason=rer, other=oth,
                             nonterm=non, rereason_frac=pct, collapse_frac=pcol, entries_median=med))

    with open(os.path.join(OUTDIR, "h2_table.json"), "w") as f:
        json.dump(rows_out, f, ensure_ascii=False, indent=1)
    print(f"\n저장: {OUTDIR}/h2_table.json")
    print("[읽는 법] 재추론% = (재추론+전이)/미종료 : 재추론으로 시작한 비율. 붕괴% = (조기붕괴+전이)/미종료 : 붕괴로 끝난 비율. 무압축 행은 대조.")


if __name__ == "__main__":
    main()