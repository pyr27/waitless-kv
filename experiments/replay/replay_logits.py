"""H3 로짓 재생: 저장된 gen_ids 강제 입력 + 동일 eviction 반복, 문장 경계별 로짓 기록

재생 방식: teacher forcing, Random 제거 난수(seed+7919)·H2O 점수 생성 시 순서 그대로
일치 검증: 매 스텝 강제 토큰의 top-p(0.95) 후보 포함 여부 → out_of_nucleus (greedy는 argmax 일치)
기록 항목 (문장 경계: 직전 토큰이 '.', '?', '!', 줄바꿈)
  step, 고른 토큰, </think> 로짓·순위, 망설임 토큰 최대 로짓·id, top-5 (id, 로짓)
kv_evict.py 미수정 (code_hash 유지), 디코딩 루프만 강제 입력 + 로짓 기록으로 교체
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REASON = HERE.parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import kv_evict  # noqa: E402
from kv_evict import EvictConfig, _drop_one, _kv, _set_kv  # noqa: E402

HES_WORDS = ["Wait", "Hmm", "Alternatively", "Actually", "Hold", "Oh", "But wait", "No, wait", "Let me check", "Let me verify"]
BOUNDARY_END = (".", "?", "!", "\n")


def hes_token_ids(tok, words):
    ids = {}
    for w in words:
        for s in (w, " " + w):
            t = tok.encode(s, add_special_tokens=False)
            if t:
                ids.setdefault(t[0], tok.decode([t[0]]))
    # 첫 토큰이 But/Let/No인 표현 제외
    bad = {i for i, s in ids.items() if s.strip() in ("But", "Let", "No")}
    return {i: s for i, s in ids.items() if i not in bad}


@torch.no_grad()
def replay(model, input_ids, cfg: EvictConfig, gen_ids, eos_id, think_id, hes_ids, boundary_ids,
           temperature=0.6, top_p=0.95, greedy=False, seed=0, topk=5):
    """kv_evict.generate와 같은 순서의 캐시 구성, gen_ids 강제 입력, 경계별 로짓 기록"""
    from transformers import DynamicCache

    dev = input_ids.device
    P = input_ids.shape[1]
    need_attn = cfg.method == "h2o"
    g_evict = torch.Generator(device=dev).manual_seed(seed + 7919)  # 생성 시와 같은 random eviction 난수
    hes_t = torch.tensor(sorted(hes_ids), device=dev)

    cache = DynamicCache()
    out = model(input_ids=input_ids, past_key_values=cache, use_cache=True, output_attentions=False)
    cache = out.past_key_values
    n_layers = len(cache.key_cache)
    n_kv = cache.key_cache[0].shape[1]
    logits = out.logits[0, -1]
    acc = [torch.zeros(n_kv, 0, device=dev) for _ in range(n_layers)] if need_attn else None
    ins = [torch.zeros(n_kv, 0, device=dev) for _ in range(n_layers)] if need_attn else None

    probes, out_of_nucleus = [], 0
    prev_is_boundary = False
    true_pos = P
    for step, tok in enumerate(gen_ids):
        lg = logits.float()
        # 강제 토큰의 후보 포함 여부
        if greedy:
            out_of_nucleus += int(int(torch.argmax(lg)) != tok)
        else:
            probs = torch.softmax(lg / temperature, -1)
            sp, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp, -1)
            nucleus = si[(cum - sp) <= top_p]
            out_of_nucleus += int(not bool((nucleus == tok).any()))
        # 문장 경계(첫 스텝 포함)만 기록
        if step == 0 or prev_is_boundary:
            tv, ti = torch.topk(lg, topk)
            hl = lg[hes_t]
            hmax = int(torch.argmax(hl))
            probes.append({
                "step": step, "chosen": tok,
                "think_logit": round(float(lg[think_id]), 3),
                "think_rank": int((lg > lg[think_id]).sum()) + 1,
                "hes_max_logit": round(float(hl[hmax]), 3), "hes_max_id": int(hes_t[hmax]),
                "chosen_logit": round(float(lg[tok]), 3),
                "top": [[int(i), round(float(v), 3)] for v, i in zip(tv, ti)],
            })
        prev_is_boundary = tok in boundary_ids
        if tok == eos_id or step == len(gen_ids) - 1:
            break

        cache_len = cache.key_cache[0].shape[2]
        out = model(input_ids=torch.tensor([[tok]], device=dev), past_key_values=cache,
                    position_ids=torch.tensor([[true_pos]], device=dev),
                    cache_position=torch.tensor([cache_len], device=dev),
                    use_cache=True, output_attentions=need_attn)
        cache = out.past_key_values
        logits = out.logits[0, -1]
        true_pos += 1

        n_gen_cached = cache.key_cache[0].shape[2] - P
        if need_attn:
            for i, a in enumerate(out.attentions):
                hq = a.shape[1]
                a = a[0, :, 0, P:].float().view(n_kv, hq // n_kv, -1).sum(1)
                acc[i] = torch.cat([acc[i], torch.zeros(n_kv, 1, device=dev)], 1) + a
                ins[i] = torch.cat([ins[i], torch.full((n_kv, 1), float(step), device=dev)], 1)
        if cfg.method == "full" or n_gen_cached <= cfg.budget:
            continue
        n_cand = n_gen_cached - cfg.recent
        for i in range(n_layers):
            if cfg.method == "h2o":
                sc = acc[i][:, :n_cand]
                if cfg.h2o_norm == "mean":
                    sc = sc / (step - ins[i][:, :n_cand] + 1)
                idx = torch.argmin(sc, dim=1)
            else:
                idx = torch.randint(0, n_cand, (n_kv,), device=dev, generator=g_evict)
            k, v = _kv(cache, i)
            _set_kv(cache, i, _drop_one(k, idx + P), _drop_one(v, idx + P))
            if need_attn:
                acc[i] = _drop_one(acc[i][None, :, :, None], idx)[0, :, :, 0]
                ins[i] = _drop_one(ins[i][None, :, :, None], idx)[0, :, :, 0]
    return probes, out_of_nucleus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/nay1023/models/R1-Distill-Qwen-1.5B")
    ap.add_argument("--results", default=str(REASON / "results" / "nonterm"), help="H1 기준선 jsonl 폴더")
    ap.add_argument("--conds", required=True, help="method:budget 를 쉼표로, 예) full:0,h2o:128")
    ap.add_argument("--items", default="all", choices=["all", "nonterm"], help="nonterm 이면 미종료 문항만 (시간 절약)")
    ap.add_argument("--data", default="/data/nay1023/datasets/math500.jsonl")
    ap.add_argument("--ids", default="/data/nay1023/h2kv/math500_pilot100.json")
    ap.add_argument("--limit", type=int, default=0, help=">0 이면 조건마다 앞에서 N문항만 (sanity)")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--out_dir", default=str(REASON / "results" / "h3"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_nonterm as R  # 생성 시와 같은 프롬프트·문항 순서

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                                 attn_implementation=args.attn).eval()
    think_id = tok.convert_tokens_to_ids("</think>")
    hes = hes_token_ids(tok, HES_WORDS)
    boundary_ids = {i for i in range(len(tok)) if tok.decode([i]).endswith(BOUNDARY_END)}
    print(f"[TOK] </think>={think_id} 망설임 토큰 {len(hes)}개 {sorted(set(hes.values()))}, 경계 토큰 {len(boundary_ids)}개", flush=True)

    # 문항 i의 seed: 42*1000 + i
    rows = R.load_rows(argparse.Namespace(data=args.data, ids=args.ids, limit=0))
    by_id = {r["unique_id"]: (i, r) for i, r in enumerate(rows)}

    for c in args.conds.split(","):
        method, budget = c.strip().split(":")
        budget = int(budget)
        cond = "full" if method == "full" else f"{method}_b{budget}_r64"
        src = [s for s in Path(args.results).glob(f"nonterm__*__{cond}__max8192__*__seed42.jsonl")
               if not s.name.endswith(".partial.jsonl")]
        assert len(src) == 1, f"{cond}: 원본 jsonl이 하나여야 하는데 {len(src)}개"
        recs = [json.loads(l) for l in open(src[0])]
        if args.items == "nonterm":
            recs = [r for r in recs if r["nonterm"]]
        if args.limit:
            recs = recs[: args.limit]
        r0 = recs[0]
        cfg = EvictConfig(method=method, budget=budget, recent=r0["recent"], h2o_norm=r0.get("h2o_norm") or "sum")
        greedy = r0["decoding"] == "greedy"
        out_path = out_dir / f"h3__{cond}__{args.items}{'__limit' + str(args.limit) if args.limit else ''}.jsonl"
        done = set()
        if out_path.exists():  # 이어 돌리기
            for l in open(out_path):
                try:
                    done.add(json.loads(l)["unique_id"])
                except json.JSONDecodeError:
                    pass
        print(f"[COND] {cond}: {len(recs) - len(done)}문항 남음 → {out_path.name}", flush=True)
        with open(out_path, "a") as f:
            for r in recs:
                if r["unique_id"] in done:
                    continue
                i, ex = by_id[r["unique_id"]]
                prompt = R.build_prompt(tok, ex)
                input_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
                assert input_ids.shape[1] == r["prompt_len"], "프롬프트 길이가 생성 때와 다름"
                t0 = time.time()
                probes, oon = replay(model, input_ids, cfg, r["gen_ids"], tok.eos_token_id, think_id, set(hes),
                                     boundary_ids, temperature=0.6, top_p=0.95, greedy=greedy, seed=42 * 1000 + i)
                rec = {"unique_id": r["unique_id"], "level": r.get("level"), "method": method, "budget": budget,
                       "finished": r["finished"], "n_gen": r["n_gen"], "out_of_nucleus": oon,
                       "hes_ids": sorted(hes), "think_id": think_id, "probes": probes, "sec": round(time.time() - t0, 1)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
                n_re = sum(1 for p in probes if p["chosen"] in hes)
                print(f"  {cond} {r['unique_id']} n_gen={r['n_gen']} 경계={len(probes)} 재진입={n_re} "
                      f"out_of_nucleus={oon} {rec['sec']:.0f}s", flush=True)
        print(f"[DONE] {out_path}", flush=True)


if __name__ == "__main__":
    main()
