#!/usr/bin/env python
"""무압축 기준선을 vLLM으로 다시 생성해, 우리 생성 코드와 정답률이 같은지 확인.

같은 pilot 100문항, temperature 0.6, top-p 0.95, chat template(<think>\n 자동 추가).
문항마다 n개 샘플을 뽑아 pass@1(샘플 평균 정답률)과 미종료율을 낸다.
채점: 마지막 \\boxed{} 답을 math_verify로 비교(우리 방식) + 답 부분 전체를 math_verify로 파싱(lighteval 방식).
실행: python check_vllm.py --prompt deepseek --max_new_tokens 32768 --n 4
"""
import argparse, json, os, re, time
from vllm import LLM, SamplingParams
from math_verify import parse as mvp, verify as mvv

PROMPTS = {
    "ours": "\n\nSolve the problem step by step. Wrap your final answer in \\boxed{}",
    "deepseek": "\nPlease reason step by step, and put your final answer within \\boxed{}.",
}


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def grade(gt, text):
    ans_part = text.split("</think>")[-1]
    box = last_boxed(ans_part)
    mv_box = None
    if box:
        try:
            mv_box = bool(mvv(mvp(f"${gt}$"), mvp(f"${box}$")))
        except Exception:
            mv_box = False
    try:
        mv_full = bool(mvv(mvp(f"${gt}$"), mvp(ans_part)))
    except Exception:
        mv_full = False
    return box, bool(mv_box), mv_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="deepseek", choices=list(PROMPTS))
    ap.add_argument("--max_new_tokens", type=int, default=32768)
    ap.add_argument("--n", type=int, default=4, help="문항당 샘플 수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="/data/nay1023/models/R1-Distill-Qwen-1.5B")
    ap.add_argument("--data", default="/data/nay1023/datasets/math500.jsonl")
    ap.add_argument("--ids", default="/data/nay1023/h2kv/math500_pilot100.json")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out_dir", default="/data/nay1023/repos/kvpress/reason/results/check")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    keep = set(json.load(open(a.ids)))
    rows = [r for r in rows if r["unique_id"] in keep]
    assert len(rows) == len(keep), f"ids {len(keep)}개 중 {len(rows)}개만 찾음"

    llm = LLM(model=a.model, dtype=a.dtype, seed=a.seed, max_model_len=a.max_new_tokens + 1024,
              gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["problem"] + PROMPTS[a.prompt]}],
                                       tokenize=False, add_generation_prompt=True) for r in rows]
    assert prompts[0].endswith("<think>\n"), "chat template이 <think>\\n로 끝나지 않음"
    params = [SamplingParams(temperature=0.6, top_p=0.95, max_tokens=a.max_new_tokens, n=a.n,
                             seed=a.seed * 1000 + i) for i in range(len(rows))]
    t0 = time.time()
    outs = llm.generate(prompts, params)
    print(f"[GEN] {len(rows)}문항 × {a.n}샘플 {time.time() - t0:.0f}s", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"check__vllm__{a.prompt}__max{a.max_new_tokens}__n{a.n}__seed{a.seed}.jsonl")
    tot_nt = tot_box = tot_full = 0
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            for s_i, c in enumerate(o.outputs):
                nonterm = c.finish_reason == "length"
                box, ok_box, ok_full = grade(r["answer"], c.text)
                tot_nt += nonterm; tot_box += ok_box; tot_full += ok_full
                f.write(json.dumps({
                    "unique_id": r["unique_id"], "level": r.get("level"), "gt_answer": r["answer"],
                    "sample": s_i, "n_gen": len(c.token_ids), "nonterm": nonterm,
                    "think_closed": "</think>" in c.text, "extracted_answer": box,
                    "correct_mv": ok_box, "correct_mv_full": ok_full,
                    "check_mode": "vllm", "prompt_variant": a.prompt, "max_new_tokens": a.max_new_tokens,
                    "gen_text": c.text}, ensure_ascii=False) + "\n")
    n = len(rows) * a.n
    print(f"[RESULT] 미종료 {100 * tot_nt / n:.1f}%  pass@1(boxed) {100 * tot_box / n:.1f}%  "
          f"pass@1(답 전체 파싱) {100 * tot_full / n:.1f}%  ({n}샘플)", flush=True)
    print(f"[DONE] {path}", flush=True)


if __name__ == "__main__":
    main()
