"""답 단계 미종료를 첫 \\boxed{}에서 끊는 모의 실험 (박예림).

답 단계 미종료 = 생각을 닫고(</think>) 답을 쓰다가 상한(8192)에 걸린 문항. 대부분 같은 답을 반복한다.
이런 문항에서 </think> 뒤 첫 번째로 완성된 \\boxed{...} 바로 뒤에서 생성을 멈췄다면 어땠을지 계산한다.
생성된 글을 자르기만 하므로, 실제로 "답 단계에서 \\boxed{} 가 닫히면 멈추는" 규칙을 넣고 다시 생성한 결과와 같다
(자른 지점까지의 토큰은 같은 seed 에서 똑같이 생성되기 때문).

· 미종료 → 첫 \\boxed{} 가 있으면 끝난 것으로 바꾸고 그 답을 math_verify 로 채점
· \\boxed{} 가 없으면 그대로 미종료
· 다른 문항(생각 단계 미종료, 끝난 문항)은 그대로
· 줄어든 토큰 수는 글자 비율로 추정 (토크나이저를 쓰지 않음, master 에서 실행 가능)

실행: RES=<결과 루트> python answer_stage_cut.py <폴더1> <폴더2> ...   (폴더는 RES 기준)
  박예림 서버 예: RES=/data/debora1628/h2kv python answer_stage_cut.py base7 results/nonterm results/supp \\
                  results/schedule_margin results/schedule_prob
출력: ../results/answer_cut/answer_stage_cut.csv
"""
import csv, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from acc_paired import ok  # noqa: E402  (기존 정답 판정과 같게)
from math_verify import parse as mvp, verify as mvv  # noqa: E402

RES = os.environ.get("RES", os.path.join(HERE, "..", "results"))
NAME = re.compile(r"nonterm__.+?__(full|(?:h2o|random)_b\d+_r\d+)__max(\d+)__t[\d.]+p[\d.]+(?:__lam([\d.]+|inf))?__seed(\d+)\.jsonl$")


def first_boxed(s):
    """s 안의 첫 번째 완성된 \\boxed{...} 의 (내용, 끝 위치). 중괄호 짝을 맞춘다."""
    i = s.find("\\boxed{")
    while i != -1:
        j, depth = i + len("\\boxed{"), 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
        if depth == 0:
            return s[i + len("\\boxed{"):j - 1], j
        i = s.find("\\boxed{", i + 1)
    return None, None


def grade(gt, ans):
    try:
        return bool(mvv(mvp(f"${gt}$"), mvp(f"${ans}$")))
    except Exception:
        return False


def main():
    dirs = sys.argv[1:] or ["nonterm", "lam"]
    out = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(RES, d, "nonterm__*.jsonl"))):
            m = NAME.search(os.path.basename(p))
            if not m or "partial" in p:
                continue
            cond, cap, lam, seed = m.group(1), int(m.group(2)), m.group(3) or "0", int(m.group(4))
            rows = [json.loads(l) for l in open(p) if l.strip()]
            nt0 = acc0 = nt1 = acc1 = ans_nt = cut = cut_ok = no_box = 0
            tok0 = tok1 = 0.0
            for r in rows:
                o = ok(r); n = r["n_gen"]
                nt0 += bool(r["nonterm"]); acc0 += o; tok0 += n
                if r["nonterm"] and r["think_closed"] and "</think>" in r.get("gen_text", ""):
                    ans_nt += 1
                    head, tail = r["gen_text"].split("</think>", 1)
                    a, end = first_boxed(tail)
                    if a is None:
                        no_box += 1; nt1 += 1; acc1 += o; tok1 += n; continue
                    g = grade(r["gt_answer"], a)
                    cut += 1; cut_ok += g; acc1 += g
                    tok1 += n * (len(head) + len("</think>") + end) / max(len(r["gen_text"]), 1)
                else:
                    nt1 += bool(r["nonterm"]); acc1 += o; tok1 += n
            k = len(rows)
            out.append(dict(folder=d, cond=cond, cap=cap, lam=lam, seed=seed, n=k,
                            nonterm=nt0, answer_stage_nonterm=ans_nt, cut=cut, cut_correct=cut_ok, no_boxed=no_box,
                            nonterm_after=nt1, acc=acc0, acc_after=acc1,
                            mean_len=round(tok0 / k), mean_len_after_est=round(tok1 / k)))
            print(f"{d:24s} {cond:16s} cap{cap} λ={lam:>4} s{seed} | 미종료 {nt0:3d} → {nt1:3d} "
                  f"(답 단계 {ans_nt}, 끊음 {cut}, 그중 정답 {cut_ok}, boxed 없음 {no_box}) | 정답 {acc0} → {acc1} "
                  f"| 길이 {tok0 / k:.0f} → {tok1 / k:.0f}(추정)")
    if out:
        od = os.path.join(HERE, "..", "results", "answer_cut"); os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "answer_stage_cut.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        print("→ results/answer_cut/answer_stage_cut.csv")


if __name__ == "__main__":
    main()