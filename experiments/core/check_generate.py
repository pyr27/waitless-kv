"""Full 기준선 점검 (무압축 49% 미종료 / 45% 정답이 공개 수치보다 낮은 원인 찾기).

모드 (--mode)
  greedy_eq : 우리 디코딩 루프(kv_evict.generate, full, greedy)와 HF model.generate(greedy)를
              같은 프롬프트로 N문항 × M토큰 돌려 토큰이 하나도 안 틀리고 같은지 본다.
              같으면 "우리 루프는 표준 생성과 같다"가 증명된다. (샘플링은 난수 흐름이 달라 토큰 비교 불가)
  ours      : 우리 루프로 샘플링 생성 (t0.6/p0.95). --prompt 와 --max_new_tokens 를 바꿔 원인을 하나씩 본다.
  hf        : HF model.generate 로 샘플링 생성 (top_k=0 으로 끄고 t0.6/p0.95). 결과 분포(미종료율·정답률)를 ours 와 비교.

프롬프트 (--prompt)
  ours      : {문제}\\n\\nSolve the problem step by step. Wrap your final answer in \\boxed{}   (지금까지 쓴 것)
  deepseek  : {문제}\\nPlease reason step by step, and put your final answer within \\boxed{}.  (DeepSeek 권장)
  두 경우 모두 채팅 템플릿(끝에 <｜Assistant｜><think>\\n 자동 추가)을 쓴다.

출력: --out_dir/check__{mode}__{prompt}__max{M}__seed{S}.jsonl  (문항마다 한 줄, 끊기면 이어서 돈다)
      run_nonterm.py 결과와 같은 필드라 h6_analyze.py / stage_split.py 로 그대로 분석된다.
kv_evict.py·run_nonterm.py 는 고치지 않는다(가져다 쓰기만 함) → code_hash 유지.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
import kv_evict  # noqa: E402
import run_nonterm as rn  # noqa: E402  (load_rows, is_correct, default_extractor 재사용)

PROMPTS = {
    "ours": "\n\nSolve the problem step by step. Wrap your final answer in \\boxed{}",
    "deepseek": "\nPlease reason step by step, and put your final answer within \\boxed{}.",
}


def build(tok, ex, prompt):
    msgs = [{"role": "user", "content": ex["problem"] + PROMPTS[prompt]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def hf_generate(model, ids, eos_id, max_new, greedy, seed):
    if not greedy:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=0)
    t0 = time.time()
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, eos_token_id=eos_id,
                         pad_token_id=eos_id, repetition_penalty=1.0, **kw)
    gen = out[0, ids.shape[1]:].tolist()
    if eos_id in gen:
        gen = gen[: gen.index(eos_id) + 1]
    return gen, (len(gen) > 0 and gen[-1] == eos_id), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["greedy_eq", "ours", "hf"])
    ap.add_argument("--prompt", default="ours", choices=list(PROMPTS))
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=0, help=">0 이면 앞 N문항만 (greedy_eq 기본 10)")
    ap.add_argument("--model", default="/data/nay1023/models/R1-Distill-Qwen-1.5B")
    ap.add_argument("--data", default="/data/nay1023/datasets/math500.jsonl")
    ap.add_argument("--ids", default="/data/nay1023/h2kv/math500_pilot100.json")
    ap.add_argument("--out_dir", default=str(HERE.parent / "results" / "check"))
    a = ap.parse_args()
    if a.mode == "greedy_eq":
        a.n = a.n or 10
        a.max_new_tokens = min(a.max_new_tokens, 1024)

    rows = rn.load_rows(argparse.Namespace(data=a.data, ids=a.ids, limit=a.n))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                                 attn_implementation="eager").eval()
    eos, think = tok.eos_token_id, tok.convert_tokens_to_ids("</think>")
    chash = hashlib.md5(b"".join((HERE / f).read_bytes() for f in ("kv_evict.py", "run_nonterm.py", "check_generate.py"))).hexdigest()[:10]
    print(f"[CHECK] mode={a.mode} prompt={a.prompt} max={a.max_new_tokens} seed={a.seed} n={len(rows)} hash={chash}", flush=True)
    print(f"[PROMPT 예시] {build(tok, rows[0], a.prompt)!r}", flush=True)
    cfg = kv_evict.EvictConfig(method="full", budget=0)

    if a.mode == "greedy_eq":
        same = 0
        for i, ex in enumerate(rows):
            ids = tok(build(tok, ex, a.prompt), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
            ours = kv_evict.generate(model, ids, cfg, eos_id=eos, max_new_tokens=a.max_new_tokens, greedy=True).gen_ids
            hf, _, _ = hf_generate(model, ids, eos, a.max_new_tokens, True, 0)
            k = next((j for j, (x, y) in enumerate(zip(ours, hf)) if x != y), None)
            ok = k is None and len(ours) == len(hf)
            same += ok
            print(f"[{i + 1}/{len(rows)}] {'같음' if ok else '다름'} 우리 {len(ours)}토큰 / HF {len(hf)}토큰"
                  + ("" if ok else f" / 처음 갈라진 위치 {k if k is not None else min(len(ours), len(hf))}"), flush=True)
        print(f"[RESULT] greedy 토큰 완전 일치 {same}/{len(rows)}  (bf16에서 수백 토큰 뒤 1~2문항 갈라지는 건 연산 순서 차이로 흔함)", flush=True)
        return

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"check__{a.mode}__{a.prompt}__max{a.max_new_tokens}__seed{a.seed}"
    final, part = out_dir / f"{stem}.jsonl", out_dir / f"{stem}.partial.jsonl"
    if final.exists():
        print(f"[SKIP] {final.name}"); return
    done = set()
    if part.exists():
        good = []
        for l in open(part):
            try: good.append(json.loads(l))
            except json.JSONDecodeError: pass
        with open(part, "w") as f:
            for o in good: f.write(json.dumps(o, ensure_ascii=False) + "\n")
        done = {o["unique_id"] for o in good}
        print(f"[RESUME] {len(done)}문항부터", flush=True)
    with open(part, "a") as fout:
        for i, ex in enumerate(rows):
            if ex["unique_id"] in done: continue
            ids = tok(build(tok, ex, a.prompt), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
            s = a.seed * 1000 + i
            if a.mode == "ours":
                g = kv_evict.generate(model, ids, cfg, eos_id=eos, max_new_tokens=a.max_new_tokens, seed=s)
                gen, fin, sec = g.gen_ids, g.finished, g.sec
            else:
                gen, fin, sec = hf_generate(model, ids, eos, a.max_new_tokens, False, s)
            text = tok.decode(gen, skip_special_tokens=True)
            ans = rn.default_extractor(text)
            em, mv = rn.is_correct(ex["answer"], ans)
            tp = gen.index(think) if think in gen else None
            rec = {"unique_id": ex["unique_id"], "level": ex.get("level"), "subject": ex.get("subject"),
                   "gt_answer": ex["answer"], "extracted_answer": ans, "correct_em": em, "correct_mv": mv,
                   "model": Path(a.model).name, "method": "full", "budget": 0, "recent": 64,
                   "seed": a.seed, "decoding": "t0.6p0.95", "max_new_tokens": a.max_new_tokens,
                   "check_mode": a.mode, "prompt_variant": a.prompt,
                   "prompt_len": ids.shape[1], "n_gen": len(gen), "finished": fin, "nonterm": not fin,
                   "think_closed": tp is not None, "think_close_pos": tp, "boxed": "\\boxed{" in text,
                   "eviction_start_gen": None, "n_evict_steps": 0, "penalty_lambda": 0.0, "code_hash": chash,
                   "sec": round(sec, 1), "gen_text": text, "gen_ids": gen}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush(); os.fsync(fout.fileno())
            print(f"[{i + 1}/{len(rows)}] {a.mode}/{a.prompt} tok={len(gen)} eos={fin} ans={ans!r} {sec:.0f}s", flush=True)
    os.replace(part, final)
    print(f"[DONE] {final}", flush=True)


if __name__ == "__main__":
    main()
