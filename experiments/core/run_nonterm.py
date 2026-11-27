"""미종료율 실험 (H1): R1-Distill-Qwen-1.5B에서 KV cache eviction(Random/H2O)이 무압축(full) 대비 미종료율을 높이는가.

- eviction은 kv_evict.py (프롬프트 전체 고정 + recent 64, 예산은 생성 토큰 칸에만 적용)
- 한 프로세스에서 모델을 한 번만 올리고 --tasks 의 (seed, method, budget) 조건을 차례로 푼다.
- 문항마다 결과를 한 줄씩 바로 기록(.partial.jsonl) → 시간 초과로 잘려도 같은 명령으로 이어서 돌린다.

미종료(nonterm) 정의: max_new_tokens 안에 EOS를 내지 못함 (반복 정지 장치 없음).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REASON = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REASON))  # utils.py(\boxed 추출)를 그대로 쓴다

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import kv_evict  # noqa: E402
from utils import default_extractor  # noqa: E402

try:
    from math_verify import parse as mv_parse, verify as mv_verify
except ImportError:  # math_verify가 없으면 문자열 일치로만 채점
    mv_parse = mv_verify = None

METHODS = ("full", "random", "h2o")
PROMPT_SUFFIX = "\n\nSolve the problem step by step. Wrap your final answer in \\boxed{}"


def build_prompt(tok, ex):
    """설계 문서 v2 규약: {문제} + 지시문을 user 메시지로 넣고 채팅 템플릿을 씌운다 (프롬프트는 이 함수 하나만 사용)."""
    msgs = [{"role": "user", "content": ex["problem"] + PROMPT_SUFFIX}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


PENALTY_WORDS = ["Wait", "Maybe", "Hmm", "Actually", "Alternatively", "Perhaps", "But",
                 "Suppose", "Or", "Oh", "Hold",
                 "perhaps", "maybe", "actually", "hold", "wait", "check"]

def build_penalty_ids(tok):
    ids = set()
    for w in PENALTY_WORDS:
        for form in (w, "Ġ" + w):
            i = tok.convert_tokens_to_ids(form)
            if i is not None and i != tok.unk_token_id:
                ids.add(int(i))
    return sorted(ids)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/data/debora1628/models/R1-Distill-Qwen-1.5B")
    p.add_argument("--tasks", required=True, help="seed:method:budget 를 쉼표로, 예) 42:full:0,42:random:128")
    p.add_argument("--data", default="/data/debora1628/datasets/math500.jsonl", help="없으면 HF HuggingFaceH4/MATH-500 사용")
    p.add_argument("--ids", default="/data/debora1628/h2kv/math500_pilot100.json")
    p.add_argument("--max_new_tokens", type=int, default=8192)
    p.add_argument("--greedy", action="store_true", help="기본은 샘플링(t=0.6, p=0.95)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--penalty_lambda", type=float, default=0.0, help="망설임 토큰 로짓에서 뺄 값. 0 이면 끔")
    p.add_argument("--recent", type=int, default=64)
    p.add_argument("--h2o_norm", default="sum", choices=["sum", "mean"])
    p.add_argument("--attn", default="eager", help="모든 조건을 같은 attention 구현으로 (H2O는 eager 필수)")
    p.add_argument("--limit", type=int, default=0, help=">0 이면 앞에서 N문항만 (sanity)")
    p.add_argument("--out_dir", default=str(REASON / "results" / "nonterm"))
    return p.parse_args()


def load_rows(args):
    if os.path.exists(args.data):
        rows = [json.loads(l) for l in open(args.data) if l.strip()]
    else:
        from datasets import load_dataset
        rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    if args.ids and os.path.exists(args.ids):
        keep = set(json.load(open(args.ids)))
        rows = [r for r in rows if r["unique_id"] in keep]
        assert len(rows) == len(keep), f"ids {len(keep)}개 중 {len(rows)}개만 찾음"
    if args.limit > 0:
        rows = rows[: args.limit]
    return rows


def is_correct(gt, ans):
    em = ans is not None and ans.strip() == str(gt).strip()
    if mv_verify is None or not ans:
        return em, None
    try:
        mv = bool(mv_verify(mv_parse(f"${gt}$"), mv_parse(f"${ans}$")))
    except Exception:
        mv = None
    return em, mv


def code_hash():
    h = hashlib.md5()
    for f in ("kv_evict.py", "run_nonterm.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:10]


def run_condition(model, tok, rows, args, seed, method, budget, think_end_id, chash):
    dec = "greedy" if args.greedy else f"t{args.temperature}p{args.top_p}"
    cond = "full" if method == "full" else f"{method}_b{budget}_r{args.recent}"
    lam = args.penalty_lambda
    pen_ids = build_penalty_ids(tok) if lam > 0 else None
    lam_tag = f"__lam{lam:g}" if lam > 0 else ""
    stem = f"nonterm__{Path(args.model).name}__{cond}__max{args.max_new_tokens}__{dec}{lam_tag}__seed{seed}"
    out_dir = Path(args.out_dir)
    final_path = out_dir / f"{stem}.jsonl"
    part_path = out_dir / f"{stem}.partial.jsonl"
    if final_path.exists():
        print(f"[SKIP] 이미 끝남: {final_path.name}", flush=True)
        return

    done = set()
    if part_path.exists():  # 이어서 돌리기: 마지막 줄이 깨졌으면 버린다
        good = []
        for line in open(part_path):
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        with open(part_path, "w") as f:
            for o in good:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        done = {o["unique_id"] for o in good}
        print(f"[RESUME] {stem}: {len(done)}문항 완료분부터", flush=True)

    cfg = kv_evict.EvictConfig(method=method, budget=budget, recent=args.recent, pin_prompt=True, h2o_norm=args.h2o_norm)
    json.dump(
        dict(vars(args), prompt_suffix=PROMPT_SUFFIX, chat_template=True, seed=seed, method=method, budget=budget,
             pin_prompt=True, decoding=dec, code_hash=chash, n_penalty_ids=len(pen_ids) if pen_ids else 0, torch=torch.__version__,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        open(out_dir / f"{stem}__config.json", "w"), indent=1, ensure_ascii=False,
    )

    print(f"[COND] {stem}  ({len(rows) - len(done)}문항 남음)", flush=True)
    with open(part_path, "a") as fout:
        for i, ex in enumerate(rows):
            if ex["unique_id"] in done:
                continue
            prompt, gt = build_prompt(tok, ex), ex["answer"]
            # 템플릿에 BOS가 이미 들어 있으므로 토크나이저가 한 번 더 붙이지 않게 한다
            input_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
            plen = input_ids.shape[1]
            g = kv_evict.generate(model, input_ids, cfg, eos_id=tok.eos_token_id, max_new_tokens=args.max_new_tokens,
                                  greedy=args.greedy, temperature=args.temperature, top_p=args.top_p,
                                  seed=seed * 1000 + i, penalty_ids=pen_ids, penalty_lambda=lam)  # 문항마다 시드 고정 → 이어 돌려도 같은 결과

            gen_ids = g.gen_ids
            response = tok.decode(gen_ids, skip_special_tokens=True)
            think_pos = gen_ids.index(think_end_id) if think_end_id in gen_ids else None
            ans = default_extractor(response)
            em, mv = is_correct(gt, ans)
            rec = {
                "unique_id": ex["unique_id"], "level": ex.get("level"), "subject": ex.get("subject"),
                "gt_answer": gt, "extracted_answer": ans, "correct_em": em, "correct_mv": mv,
                "model": Path(args.model).name, "method": method, "budget": budget,
                "recent": args.recent, "pin_prompt": True, "h2o_norm": args.h2o_norm if method == "h2o" else None,
                "seed": seed, "decoding": dec, "max_new_tokens": args.max_new_tokens,
                "prompt_len": plen, "n_gen": len(gen_ids),
                "finished": g.finished, "nonterm": not g.finished,
                "think_closed": think_pos is not None, "think_close_pos": think_pos,
                "boxed": "\\boxed{" in response,
                "eviction_start_gen": g.eviction_start_gen, "n_evict_steps": g.n_evict_steps,
                "penalty_lambda": lam, "code_hash": chash,
                "sec": round(g.sec, 1), "gen_text": response, "gen_ids": gen_ids,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            print(f"[{i + 1}/{len(rows)}] {cond} seed{seed} tok={len(gen_ids)} eos={g.finished} "
                  f"think={think_pos is not None} evict={g.n_evict_steps} ans={ans!r} "
                  f"{g.sec:.0f}s ({len(gen_ids) / max(g.sec, 1e-6):.1f} tok/s)", flush=True)

    os.replace(part_path, final_path)
    print(f"[DONE] {final_path}", flush=True)


def main():
    args = get_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    tasks = []
    for t in args.tasks.split(","):
        s, m, b = t.strip().split(":")
        assert m in METHODS, m
        tasks.append((int(s), m, int(b)))
    rows = load_rows(args)
    print(f"[DATA] {len(rows)}문항, tasks={tasks}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation=args.attn)
    model.eval()
    think_end_id = tok.convert_tokens_to_ids("</think>")
    chash = code_hash()
    print(f"[MODEL] {args.model} attn={args.attn} eos={tok.eos_token_id} </think>={think_end_id} code_hash={chash}", flush=True)
    print(f"[PROMPT 예시] {build_prompt(tok, rows[0])!r}", flush=True)

    for seed, m, b in tasks:
        run_condition(model, tok, rows, args, seed, m, b, think_end_id, chash)


if __name__ == "__main__":
    main()