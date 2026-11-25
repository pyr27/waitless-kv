#!/usr/bin/env python
"""
run_placebo.py — 위약 대조 실행 (A2). /data/debora1628/h2kv/run/ 에 둔다.

run_nonterm.py 를 고치지 않고 import 한 뒤 build_penalty_ids 만 위약 토큰으로 바꿔 끼운다.
→ kv_evict.py·run_nonterm.py 가 그대로라 code_hash(51bd4ac1d8)가 같다.
파일명이 진짜 λ 셀과 똑같이 나오므로 --out_dir 는 반드시 별도 폴더로 준다(아니면 멈춘다).

사용:
  PLACEBO_IDS=/data/debora1628/h2kv/placebo_ids.json python run_placebo.py \
      <run_nonterm.py 인자 그대로> --out_dir /data/debora1628/h2kv/results/placebo --penalty_lambda 2
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_nonterm  # noqa: E402

ids_path = os.environ.get("PLACEBO_IDS")
if not ids_path or not os.path.exists(ids_path):
    sys.exit("PLACEBO_IDS 환경변수로 placebo_ids.json 경로를 주세요")
if "--out_dir" not in sys.argv:
    sys.exit("--out_dir 를 별도 폴더로 지정해야 합니다 (진짜 λ 셀과 파일명이 같음)")
out = os.path.abspath(sys.argv[sys.argv.index("--out_dir") + 1])
if out == os.path.abspath(str(run_nonterm.REASON / "results" / "nonterm")):
    sys.exit("--out_dir 가 진짜 결과 폴더와 같습니다. 별도 폴더로 바꾸세요")

IDS = sorted(int(i) for i in json.load(open(ids_path))["placebo_ids"])
assert len(IDS) == 33, len(IDS)
run_nonterm.build_penalty_ids = lambda tok: IDS

Path(out).mkdir(parents=True, exist_ok=True)
shutil.copy(ids_path, os.path.join(out, "placebo_ids.json"))  # 어떤 토큰을 눌렀는지 결과 옆에 남긴다
print(f"[PLACEBO] 위약 토큰 {len(IDS)}개로 실행, 출력 {out}", flush=True)
run_nonterm.main()