"""H3 예측 검증: 재생 기반 예측(other@λ) vs λ 셀 실측 재추론 진입 감소

재추론 진입: 문장 경계(직전 토큰이 '.', '?', '!', 줄바꿈으로 끝남, 첫 스텝 포함)에서 망설임 토큰 선택
망설임 토큰: 재생 jsonl의 hes_ids (replay_logits.py와 동일)
실측 감소: 1 − (λ 셀 1천 토큰당 진입 / λ=0 1천 토큰당 진입), 문항 짝 부호검정 단측
--check: 기준선 7셀 재계산 진입 수와 재생 진입 수 일치 확인
실행: python h3_penalty_check.py --results <results 폴더> --tokenizer <tokenizer.json> --margin <logit_margin.csv> [--check]
출력: penalty_check.csv (--out_dir, 기본 results/h3)
"""
import argparse
import csv
import glob
import json
import math
import os

from tokenizers import Tokenizer

BOUNDARY_END = (".", "?", "!", "\n")
EOS = 151643
CONDS = (("full", "full"), ("h2o_b128_r64", "h2o_b128"), ("random_b128_r64", "random_b128"))
LAMS = ("0.5", "1", "2", "4", "8", "16")


def count_entries(ids, hes, boundary):
    n, prev_b = 0, True
    for t in ids:
        if prev_b and t in hes:
            n += 1
        if t == EOS:
            break
        prev_b = t in boundary
    return n


def load(path, hes, boundary):
    out = {}
    for line in open(path):
        o = json.loads(line)
        out[o["unique_id"]] = (count_entries(o["gen_ids"], hes, boundary), o["n_gen"])
    return out


def sign_p(k, n):
    """P(X>=k), X~Bin(n, 0.5)"""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="nonterm/, lam/, h3/ 를 가진 폴더")
    ap.add_argument("--tokenizer", required=True, help="R1-Distill-Qwen-1.5B tokenizer.json")
    ap.add_argument("--margin", help="h3_logit_margin.py 출력 logit_margin.csv")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "h3"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    boundary = {i for i in range(tok.get_vocab_size(with_added_tokens=True))
                if tok.decode([i], skip_special_tokens=False).endswith(BOUNDARY_END)}
    hes = set(json.loads(open(os.path.join(a.results, "h3", "h3__full__all.jsonl")).readline())["hes_ids"])

    if a.check:
        for f in sorted(glob.glob(os.path.join(a.results, "nonterm", "nonterm__*seed42.jsonl"))):
            if "partial" in f:
                continue
            cond = os.path.basename(f).split("__")[2]
            rep = os.path.join(a.results, "h3", f"h3__{cond}__all.jsonl")
            r = sum(sum(1 for p in json.loads(l)["probes"] if p["chosen"] in hes) for l in open(rep))
            c = sum(e for e, _ in load(f, hes, boundary).values())
            print(f"{cond:<18} 재생 {r:>6}  재계산 {c:>6}  {'일치' if r == c else '불일치'}")
        return

    pred = {}
    if a.margin:
        pred = {r["cond"]: r for r in csv.DictReader(open(a.margin)) if r["group"] == "all"}
    rows = []
    for cond, key in CONDS:
        base = load(glob.glob(os.path.join(a.results, "nonterm", f"nonterm__*__{cond}__max8192__*__seed42.jsonl"))[0], hes, boundary)
        rate0 = 1000 * sum(e for e, _ in base.values()) / sum(n for _, n in base.values())
        for lam in LAMS:
            cur = load(glob.glob(os.path.join(a.results, "lam", f"nonterm__*__{cond}__max8192__*__lam{lam}__seed42.jsonl"))[0], hes, boundary)
            ids = sorted(set(base) & set(cur))
            rate = 1000 * sum(cur[u][0] for u in ids) / sum(cur[u][1] for u in ids)
            down = sum(cur[u][0] / cur[u][1] < base[u][0] / base[u][1] for u in ids)
            up = sum(cur[u][0] / cur[u][1] > base[u][0] / base[u][1] for u in ids)
            pkey = f"other@{lam}" if lam == "0.5" else f"other@{int(lam)}"
            rows.append({"cond": key, "lambda": lam, "n": len(ids),
                         "entries_per_1k_lam0": round(rate0, 2), "entries_per_1k": round(rate, 2),
                         "observed_drop": round(1 - rate / rate0, 3), "predicted_other": pred.get(key, {}).get(pkey, ""),
                         "items_down": down, "items_up": up, "p_sign_1s": f"{sign_p(down, down + up):.2e}"})
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "penalty_check.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['cond']:<12} λ{r['lambda']:<4} 진입/1k {r['entries_per_1k_lam0']:>6} → {r['entries_per_1k']:>6}  "
              f"실측 감소 {r['observed_drop']:.3f}  예측 {r['predicted_other'] or '-':>6}  줄어든/늘어난 {r['items_down']}/{r['items_up']}  p {r['p_sign_1s']}")
    print("저장:", os.path.normpath(out))


if __name__ == "__main__":
    main()
