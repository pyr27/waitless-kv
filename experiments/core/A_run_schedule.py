import json
import os
import sys
from pathlib import Path

import torch

import kv_evict
import run_nonterm

SCHEDULE = os.environ.get("SCHEDULE", "linear")
STEP = float(os.environ.get("SCH_STEP", "0.25"))
LMAX = float(os.environ.get("SCH_MAX", "8"))
assert SCHEDULE == "linear", "이 파일은 실험 A(linear)만 지원"

argv = sys.argv[1:]
assert "--penalty_lambda" not in argv, "schedule 실행에는 --penalty_lambda 를 주지 않는다"
out_dir = argv[argv.index("--out_dir") + 1] if "--out_dir" in argv else ""
assert "schedule" in out_dir, "--out_dir 이름에 schedule 이 들어가야 한다"

PEN_LIST = None
PEN_SET = None
PEN_T = None
STATE = {"k": 0, "lam_sum": 0.0, "lam_max": 0.0, "steps": 0}
STATS_PATH = None

_orig_run_condition = run_nonterm.run_condition
_orig_generate = kv_evict.generate
_orig_sample = kv_evict._sample


def current_lambda(logits):
    return min(STEP * STATE["k"], LMAX)


def sched_sample(logits, greedy, temperature, top_p, gen):
    global PEN_T
    if PEN_T is None or PEN_T.device != logits.device:
        PEN_T = torch.as_tensor(PEN_LIST, device=logits.device, dtype=torch.long)
    lam = current_lambda(logits)
    if lam > 0:
        logits = logits.clone()
        logits[..., PEN_T] -= lam
    tok = _orig_sample(logits, greedy, temperature, top_p, gen)
    STATE["steps"] += 1
    STATE["lam_sum"] += lam
    STATE["lam_max"] = max(STATE["lam_max"], lam)
    if tok in PEN_SET:
        STATE["k"] += 1
    return tok


def sched_generate(*a, **kw):
    STATE.update(k=0, lam_sum=0.0, lam_max=0.0, steps=0)
    g = _orig_generate(*a, **kw)
    with open(STATS_PATH, "a") as f:
        f.write(json.dumps({"seed": kw.get("seed"), "n_gen": len(g.gen_ids), "finished": g.finished,
                            "n_pen_tokens": STATE["k"], "lam_max": STATE["lam_max"],
                            "lam_mean": STATE["lam_sum"] / max(STATE["steps"], 1)}) + "\n")
    return g


def sched_run_condition(model, tok, rows, args, seed, method, budget, think_end_id, chash):
    global PEN_LIST, PEN_SET, STATS_PATH
    PEN_LIST = run_nonterm.build_penalty_ids(tok)
    assert len(PEN_LIST) == 33, len(PEN_LIST)
    PEN_SET = set(PEN_LIST)
    cond = "full" if method == "full" else f"{method}_b{budget}_r{args.recent}"
    STATS_PATH = Path(args.out_dir) / f"schedule_stats__{cond}__seed{seed}.jsonl"
    json.dump({"schedule": SCHEDULE, "step": STEP, "max": LMAX, "n_penalty_ids": len(PEN_LIST),
               "code_hash": chash, "method": method, "budget": budget, "seed": seed},
              open(Path(args.out_dir) / f"schedule_config__{cond}__seed{seed}.json", "w"), indent=1)
    return _orig_run_condition(model, tok, rows, args, seed, method, budget, think_end_id, chash)


kv_evict._sample = sched_sample
kv_evict.generate = sched_generate
run_nonterm.run_condition = sched_run_condition

if __name__ == "__main__":
    run_nonterm.main()
