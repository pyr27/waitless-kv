#!/usr/bin/env python
"""
run_schedule.py — 망설임 토큰 페널티를 고정값 대신 '규칙'에 따라 거는 실행 파일 (추가 실험 B·C·D, 박예림).
run_nonterm.py 와 같은 폴더(서버의 run/, 저장소의 experiments/core/)에 둔다.
실험 A(linear)는 A_run_schedule.py 로 돌렸다. 이 파일의 linear 는 같은 규칙이지만 A 결과에는 쓰지 않았다.

kv_evict.py·run_nonterm.py 는 고치지 않는다. 불러온 뒤 kv_evict._sample(샘플링 직전)과
kv_evict.generate(문항 시작)만 감싼다 → code_hash(51bd4ac1d8) 그대로.

규칙 (SCHEDULE 환경변수)
  linear : 이 문항에서 지금까지 나온 망설임 토큰 수 k 에 따라 λ = min(SCH_STEP × k, SCH_MAX)
           기본 SCH_STEP=0.25, SCH_MAX=8 → 첫 망설임은 λ=0, 8번째 λ=2, 16번째 λ=4, 32번째부터 λ=8
  margin : 망설임 토큰이 1등 후보일 때만 λ = min(1등 − (망설임 아닌 토큰 중 1등) + SCH_DELTA, SCH_MAX)
           기본 SCH_DELTA=0.5, SCH_MAX=8 → 망설임 토큰이 2등 아래로 딱 밀려날 만큼만 뺀다
  prob   : 망설임 토큰 33개의 확률 합 P(temperature 적용 후)가 SCH_TAU 를 넘을 때만,
           P 를 정확히 SCH_TAU 로 낮추는 최소 λ 를 뺀다: λ = T · ln( P(1−τ) / (τ(1−P)) )
           기본 SCH_TAU=0.1, 상한 없음(SCH_MAX 를 주면 그 값으로 자름)
  lowprob: 반대 방향 대조(Self-affirmation 억제 방식). 망설임 토큰 중 확률(temperature 적용 후)이
           SCH_TAU 보다 '낮은' 토큰만 확률을 0 으로 만든다(로짓 −inf). 높은 확률의 망설임은 그대로 둔다.
           기본 SCH_TAU=0.3. 통계의 lam 값 자리에는 λ 대신 '지운 확률 합'을 기록한다.
  두 규칙 모두 λ 를 망설임 토큰 33개 전체에 똑같이 뺀다(고정 λ 셀과 같은 방식).

사용 (--penalty_lambda 는 주지 않는다. 0 이라야 원래 고정 페널티가 꺼진다)
  SCHEDULE=linear python run_schedule.py <run_nonterm.py 인자 그대로> --out_dir .../results/schedule_linear
  SCHEDULE=margin python run_schedule.py <run_nonterm.py 인자 그대로> --out_dir .../results/schedule_margin
  SCHEDULE=prob SCH_TAU=0.1 python run_schedule.py <run_nonterm.py 인자 그대로> --out_dir .../results/schedule_prob
  SCHEDULE=lowprob SCH_TAU=0.3 python run_schedule.py <run_nonterm.py 인자 그대로> --out_dir .../results/schedule_lowprob

출력
  <out_dir>/nonterm__...jsonl        : 원래와 같은 형식 (파일 이름에 lam 표시가 없으므로 폴더로 구분)
  <out_dir>/schedule_config.json      : 어떤 규칙·값을 썼는지
  <out_dir>/schedule_stats.jsonl      : 문항마다 망설임 토큰 수, 페널티를 건 스텝 수, λ 평균·최대
"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import kv_evict  # noqa: E402
import run_nonterm  # noqa: E402

MODE = os.environ.get("SCHEDULE", "")
STEP = float(os.environ.get("SCH_STEP", 0.25))
DELTA = float(os.environ.get("SCH_DELTA", 0.5))
TAU = float(os.environ.get("SCH_TAU", 0.3 if MODE == "lowprob" else 0.1))
LMAX = float(os.environ.get("SCH_MAX", 1e9 if MODE == "prob" else 8))
if MODE not in ("linear", "margin", "prob", "lowprob"):
    sys.exit("SCHEDULE=linear, margin, prob, lowprob 중 하나를 주세요")
if MODE in ("prob", "lowprob") and not (0 < TAU < 1):
    sys.exit("SCH_TAU 는 0 과 1 사이여야 합니다")
if "--penalty_lambda" in sys.argv:
    sys.exit("--penalty_lambda 는 빼 주세요. 페널티는 이 파일이 규칙대로 겁니다")
if "--out_dir" not in sys.argv:
    sys.exit("--out_dir 를 별도 폴더로 지정해야 합니다 (파일 이름이 λ=0 셀과 같음)")
OUT = Path(os.path.abspath(sys.argv[sys.argv.index("--out_dir") + 1]))
if "schedule" not in OUT.name:
    sys.exit("--out_dir 폴더 이름에 'schedule' 을 넣어 주세요 (λ=0 결과와 섞이지 않게)")
OUT.mkdir(parents=True, exist_ok=True)

PEN_LIST = None      # 망설임 토큰 id (run_condition 에서 토크나이저로 만든다)
PEN_SET = set()
PEN_T = None         # GPU 텐서 (첫 샘플링 때 만든다)
ST = {}              # 문항 하나 동안의 상태

# ---- 1) 토크나이저가 생기는 곳에서 망설임 토큰 id 를 원래 함수로 만든다 ----
_orig_run_condition = run_nonterm.run_condition


def run_condition(model, tok, rows, args, *a, **kw):
    global PEN_LIST, PEN_SET, PEN_T
    PEN_LIST = sorted(run_nonterm.build_penalty_ids(tok))
    PEN_SET, PEN_T = set(PEN_LIST), None
    assert len(PEN_LIST) == 33, len(PEN_LIST)
    json.dump({"schedule": MODE, "step": STEP, "delta": DELTA, "tau": TAU, "max": LMAX, "n_penalty_ids": len(PEN_LIST),
               "code_hash": run_nonterm.code_hash()},
              open(OUT / "schedule_config.json", "w"), indent=1)
    return _orig_run_condition(model, tok, rows, args, *a, **kw)


run_nonterm.run_condition = run_condition

# ---- 2) 문항이 시작될 때마다 상태를 비우고, 끝나면 통계를 남긴다 ----
_orig_generate = kv_evict.generate


def generate(*a, **kw):
    ST.clear()
    ST.update(k=0, steps=0, pen_steps=0, lam_sum=0.0, lam_max=0.0)
    g = _orig_generate(*a, **kw)
    with open(OUT / "schedule_stats.jsonl", "a") as f:
        f.write(json.dumps({"seed_arg": kw.get("seed"), "n_gen": len(g.gen_ids), "n_hesitation": ST["k"],
                            "pen_steps": ST["pen_steps"],
                            "lam_mean_when_on": round(ST["lam_sum"] / max(ST["pen_steps"], 1), 3),
                            "lam_max": round(ST["lam_max"], 3)}) + "\n")
    return g


kv_evict.generate = generate

# ---- 3) 샘플링 직전에 규칙대로 λ 를 뺀다 ----
_orig_sample = kv_evict._sample


def _sample(logits, greedy, temperature, top_p, gen):
    global PEN_T
    if PEN_T is None or PEN_T.device != logits.device:
        PEN_T = torch.tensor(PEN_LIST, device=logits.device, dtype=torch.long)
    ST["steps"] += 1
    lam = 0.0
    if MODE == "lowprob":
        T = 1.0 if greedy else temperature
        sub = torch.softmax(logits.float() / T, dim=-1)[PEN_T]
        low = sub < TAU
        mass = float(sub[low].sum())
        if bool(low.any()):
            logits = logits.clone()
            logits[PEN_T[low]] = float("-inf")
        if mass > 0.01:  # 실제로 뽑힐 만했던 망설임을 지운 스텝만 센다
            ST["pen_steps"] += 1
            ST["lam_sum"] += mass
            ST["lam_max"] = max(ST["lam_max"], mass)
        tok = _orig_sample(logits, greedy, temperature, top_p, gen)
        if tok in PEN_SET:
            ST["k"] += 1
        return tok
    if MODE == "linear":
        lam = min(STEP * ST["k"], LMAX)
    elif MODE == "prob":
        T = 1.0 if greedy else temperature
        P = float(torch.softmax(logits.float() / T, dim=-1)[PEN_T].sum())
        if P > TAU:
            P = min(P, 1 - 1e-7)
            lam = min(T * math.log(P * (1 - TAU) / (TAU * (1 - P))), LMAX)
    else:  # margin
        top = int(torch.argmax(logits))
        if top in PEN_SET:
            rest = logits.clone()
            rest[PEN_T] = float("-inf")
            lam = min(float(logits[top] - rest.max()) + DELTA, LMAX)
    if lam > 0:
        logits = logits.clone()
        logits[PEN_T] -= lam
        ST["pen_steps"] += 1
        ST["lam_sum"] += lam
        ST["lam_max"] = max(ST["lam_max"], lam)
    tok = _orig_sample(logits, greedy, temperature, top_p, gen)
    if tok in PEN_SET:
        ST["k"] += 1
    return tok


kv_evict._sample = _sample

print(f"[SCHEDULE] {MODE} step={STEP} delta={DELTA} tau={TAU} max={LMAX} → {OUT}", flush=True)
run_nonterm.main()
