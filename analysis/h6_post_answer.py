"""재검토가 실제로 줄었는지 보는 지표 (망설임 단어를 세지 않음).

classify.py 의 재추론 진입 횟수는 페널티 대상 단어로 세므로, λ가 커지면 결과와 상관없이 저절로 준다.
대신 "생각 부분(</think> 앞)에서 정답 문자열이 처음 나온 위치 이후에 더 생각한 글자 수"를 본다.
정답을 찾은 뒤 다시 검토하는 양이므로, 재추론이 줄면 이 값이 준다.

비교: 같은 조건·같은 문항의 λ0 와 λ. 정답 문자열(2글자 이상)이 두 생성 모두의 생각 부분에 나온 문항만 쓴다.
검정: 줄어든 문항 수 vs 늘어난 문항 수, 단측 부호 검정.
실행: python h6_post_answer.py            (RES=<결과 폴더> 로 jsonl 위치 변경, 기본 ../results)
출력: ../results/h6/post_answer.csv
"""
import csv, glob, json, math, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("RES", os.path.join(HERE, "..", "results"))
SETS = [("seed42", "nonterm", "lam", 42, [1, 2, 4, 8, 16]), ("seed43", "lam_seed43", "lam_seed43", 43, [2])]
CONDS = [("full", "__full__"), ("h2o_b128", "h2o_b128_r64"), ("random_b128", "random_b128_r64")]


def load(p): return {json.loads(l)["unique_id"]: json.loads(l) for l in open(p)}


def find(d, pat, lam, seed):
    fs = [f for f in glob.glob(f"{RES}/{d}/nonterm__*{pat}*seed{seed}.jsonl")
          if "partial" not in f and ((f"__lam{lam:g}__" in f) if lam else "__lam" not in f)]
    return load(fs[0]) if fs else None


def post(o):
    th = o["gen_text"].split("</think>", 1)[0]
    i = th.find(str(o["gt_answer"]).strip())
    return None if i < 0 else len(th) - i


def sign_p(down, up):
    n = down + up
    return sum(math.comb(n, k) for k in range(down, n + 1)) / 2 ** n if n else float("nan")


rows = []
for name, d0, dl, seed, lams in SETS:
    for cond, pat in CONDS:
        B = find(d0, pat, 0, seed)
        if B is None: continue
        for lam in lams:
            L = find(dl, pat, lam, seed)
            if L is None: continue
            pr = [(post(B[u]), post(L[u])) for u in B if len(str(B[u]["gt_answer"]).strip()) >= 2]
            pr = [(x, y) for x, y in pr if x is not None and y is not None]
            if not pr: continue
            down = sum(y < x for x, y in pr); up = sum(y > x for x, y in pr)
            rows.append(dict(seed=name, cond=cond, lam=lam, items=len(pr),
                             post_chars_lam0_median=int(st.median(x for x, _ in pr)),
                             post_chars_lam_median=int(st.median(y for _, y in pr)),
                             items_down=down, items_up=up, p_one_sided=round(sign_p(down, up), 6)))
            r = rows[-1]
            print(f"{name} {cond:<12} λ{lam:<3g} 문항 {r['items']:>3}: {r['post_chars_lam0_median']:>6} → {r['post_chars_lam_median']:>6}자, 줄어든/늘어난 {down}/{up}, p={r['p_one_sided']:.2g}")
out = os.path.join(HERE, "..", "results", "h6", "post_answer.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("저장:", os.path.normpath(out))
