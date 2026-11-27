"""KV cache eviction (H2O / Random) + 직접 짠 디코딩 루프.

규약 (설계 문서 v2 기준, 2026-11-07 확정)
- 캐시 구조:  [ 프롬프트 P칸 (항상 고정) | 생성 토큰 칸 ]
- 예산 budget 은 "생성 토큰 칸"에만 적용한다. 프롬프트 칸은 예산 밖이며 절대 지우지 않는다.
- 생성 토큰 칸 중 가장 최근 recent(=64)칸도 지우지 않는다.
- 생성 칸이 budget+1 이 되는 순간마다 1칸을 지워 budget 으로 되돌린다.
  지울 후보 = 생성 칸 중 최근 recent칸을 뻐 나머지 (budget+1-recent 칸).
    * h2o   : 후보 중 누적 어텐션 점수가 가장 낮은 칸 (층·KV헤드마다 따로)
    * random: 후보 중 무작위 1칸 (층·KV헤드마다 따로, 전용 난수 생성기 사용)
    * full  : 지우지 않음
- RoPE 위치: 키는 캐시에 들어갈 때 이미 회전돼 있으므로 그대로 두고,
  새 토큰에는 "실제 위치"(지운 칸 수와 무관한 원래 순번)를 position_ids 로 준다.

예) budget=128, recent=64, 프롬프트 100토큰
    생성 128번째 토큰까지는 지우지 않는다 (캐시 228칸).
    129번째 토큰이 들어오면 생성 칸이 129칸 → 앞쪽 65칸 중 1칸을 지워 128칸으로.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


@dataclass
class EvictConfig:
    method: str = "full"  # full | h2o | random
    budget: int = 0  # 생성 토큰 칸 수 (full 이면 무시)
    recent: int = 64
    pin_prompt: bool = True
    h2o_norm: str = "sum"  # sum: 원래 H2O(누적합) | mean: 받은 쿼리 수로 나눈 평균

    def __post_init__(self):
        assert self.method in ("full", "h2o", "random"), self.method
        if self.method != "full":
            assert self.budget > self.recent, f"budget({self.budget})는 recent({self.recent})보다 커야 한다"
        assert self.pin_prompt, "현재 규약은 프롬프트 전체 고정만 지원"
        assert self.h2o_norm in ("sum", "mean")


@dataclass
class GenOutput:
    gen_ids: list
    finished: bool  # EOS로 끝났는가
    n_evict_steps: int
    eviction_start_gen: int | None  # 처음 지운 시점의 생성 토큰 순번(0부터), 안 지웠으면 None
    sec: float
    kept_positions: list | None = field(default=None)  # debug=True 일 때 0층 0헤드에 남은 원래 위치


def _kv(cache, i):
    return cache.key_cache[i], cache.value_cache[i]


def _set_kv(cache, i, k, v):
    cache.key_cache[i] = k
    cache.value_cache[i] = v


def _drop_one(t, idx):
    """t: (1, H, L, ...) 에서 헤드마다 idx[h] 위치 1칸을 뺀다. idx: (H,)"""
    H, L = t.shape[1], t.shape[2]
    keep = torch.ones(H, L, dtype=torch.bool, device=t.device)
    keep[torch.arange(H, device=t.device), idx] = False
    rest = t.shape[3:]
    return t[0][keep].view(1, H, L - 1, *rest)


def _sample(logits, greedy, temperature, top_p, gen):
    if greedy:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    sp, si = torch.sort(probs, descending=True)
    cum = torch.cumsum(sp, dim=-1)
    sp[(cum - sp) > top_p] = 0.0  # top-p: 누적확률이 top_p 를 넘기 전까지만 남긴다 (1위는 항상 남음)
    sp = sp / sp.sum()
    j = torch.multinomial(sp, 1, generator=gen)
    return int(si[j])


@torch.no_grad()
def generate(model, input_ids, cfg: EvictConfig, eos_id: int, max_new_tokens: int,
             greedy=False, temperature=0.6, top_p=0.95, seed=0, debug=False,
             penalty_ids=None, penalty_lambda=0.0) -> GenOutput:
    """배치 1 전용. input_ids: (1, P)"""
    from transformers import DynamicCache

    dev = input_ids.device
    P = input_ids.shape[1]
    need_attn = cfg.method == "h2o"
    g_sample = torch.Generator(device=dev).manual_seed(seed)  # 샘플링 전용 (조건끼리 같은 흐름)
    g_evict = torch.Generator(device=dev).manual_seed(seed + 7919)  # random eviction 전용
    pen = torch.as_tensor(sorted(penalty_ids), device=dev, dtype=torch.long) \
          if (penalty_lambda > 0 and penalty_ids) else None

    t0 = time.time()
    cache = DynamicCache()
    out = model(input_ids=input_ids, past_key_values=cache, use_cache=True, output_attentions=False)
    cache = out.past_key_values
    n_layers = len(cache.key_cache)
    n_kv = cache.key_cache[0].shape[1]
    logits = out.logits[0, -1]

    # H2O 점수: 층마다 (KV헤드, 생성칸) — 프롬프트 칸은 고정이라 점수가 필요 없다
    acc = [torch.zeros(n_kv, 0, device=dev, dtype=torch.float32) for _ in range(n_layers)] if need_attn else None
    # 각 생성칸이 들어온 시점(step). mean 정규화에서 "받은 쿼리 수 = 현재 step - 들어온 step + 1"
    ins = [torch.zeros(n_kv, 0, device=dev, dtype=torch.float32) for _ in range(n_layers)] if need_attn else None
    pos = [torch.arange(P, device=dev).repeat(n_kv, 1) for _ in range(n_layers)] if debug else None

    gen_ids, n_evict, evict_start = [], 0, None
    finished = False
    true_pos = P  # 다음에 넣을 토큰의 실제 위치
    for step in range(max_new_tokens):
        if pen is not None:
            logits = logits.clone(); logits[pen] -= penalty_lambda
        tok = _sample(logits, greedy, temperature, top_p, g_sample)
        gen_ids.append(tok)
        if tok == eos_id:
            finished = True
            break
        if step == max_new_tokens - 1:
            break  # 마지막 토큰은 더 넣을 필요 없음

        cache_len = cache.key_cache[0].shape[2]
        out = model(
            input_ids=torch.tensor([[tok]], device=dev),
            past_key_values=cache,
            position_ids=torch.tensor([[true_pos]], device=dev),
            cache_position=torch.tensor([cache_len], device=dev),
            use_cache=True,
            output_attentions=need_attn,
        )
        cache = out.past_key_values
        logits = out.logits[0, -1]
        true_pos += 1
        if debug:
            for i in range(n_layers):
                pos[i] = torch.cat([pos[i], torch.full((n_kv, 1), true_pos - 1, device=dev)], 1)

        n_gen_cached = cache.key_cache[0].shape[2] - P
        if need_attn:
            for i, a in enumerate(out.attentions):  # a: (1, Hq, 1, L)
                hq = a.shape[1]
                a = a[0, :, 0, P:].float().view(n_kv, hq // n_kv, -1).sum(1)  # GQA: 같은 KV헤드의 쿼리헤드 합
                acc[i] = torch.cat([acc[i], torch.zeros(n_kv, 1, device=dev)], 1) + a
                ins[i] = torch.cat([ins[i], torch.full((n_kv, 1), float(step), device=dev)], 1)

        if cfg.method == "full" or n_gen_cached <= cfg.budget:
            continue

        # ---- eviction: 생성칸 [0, n_gen_cached - recent) 중 1칸 ----
        n_cand = n_gen_cached - cfg.recent
        if evict_start is None:
            evict_start = step  # 생성 순번 step(0부터) 토큰이 캐시에 들어오며 첫 eviction (= budget)
        n_evict += 1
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
            if debug:
                pos[i] = _drop_one(pos[i][None, :, :, None], idx + P)[0, :, :, 0]

    return GenOutput(gen_ids=gen_ids, finished=finished, n_evict_steps=n_evict,
                     eviction_start_gen=evict_start, sec=time.time() - t0,
                     kept_positions=pos[0][0].tolist() if debug else None)