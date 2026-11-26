#!/bin/bash
#SBATCH -J lam
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 1-00:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8],moana-y4
#SBATCH -o logs/%x_%A_%a.out
# 페널티 λ 셀 생성 (code_hash 51bd4ac1d8), 셀 1개 = 배열 작업 1개
#   기본    : sbatch --array=0-2%1 submit_penalty.sh
#   셀 지정 : sbatch --array=0-1%1 --export=ALL,CELLS="h2o:512:1 h2o:512:2" submit_penalty.sh
#   sanity  : sbatch --export=ALL,MODE=sanity submit_penalty.sh
#   seed    : sbatch --array=0-5%1 --export=ALL,SEED=43,CELLS="full:0:0 h2o:128:0 random:128:0 full:0:2 h2o:128:2 random:128:2" submit_penalty.sh
#   500문항 : sbatch --array=0-5%1 --export=ALL,CHUNK=1,CELLS="full:0:0 full:0:2 h2o:128:2 random:128:2 random:128:0 h2o:128:0" submit_penalty.sh
#             (CHUNK=1~4, pilot100 제외 400문항 100문항 단위)
#   재제출 시 완료 셀 건너뜀, 진행분부터 이어 돌림
set -eo pipefail

source /data/nay1023/anaconda3/etc/profile.d/conda.sh && conda activate h2kv
export HF_HOME=/data/nay1023/hf_cache PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
cd /data/nay1023/repos/kvpress/reason/lam

EXPECT=${EXPECT:-51bd4ac1d8}
HASH=$(cat kv_evict.py run_nonterm.py | md5sum | cut -c1-10)
if [ "$HASH" != "$EXPECT" ]; then
  echo "code_hash 불일치: $HASH (기대 $EXPECT). kv_evict.py·run_nonterm.py를 파일째로 다시 받아야 한다. 실행 중단"; exit 1
fi

MODE=${MODE:-main}
CELLS=${CELLS:-"full:0:8 h2o:128:8 random:128:8"}     # method:budget:lambda
SEED=${SEED:-42}
OUT=/data/nay1023/repos/kvpress/reason/results/lam
if [ "$SEED" != "42" ]; then OUT=${OUT}_seed$SEED; fi
IDS=/data/nay1023/h2kv/math500_pilot100.json
CHUNK=${CHUNK:-0}
if [ "$CHUNK" != "0" ]; then
  OUT=/data/nay1023/repos/kvpress/reason/results/lam_n500/c$CHUNK
  IDS=/data/nay1023/h2kv/math500_rest400_c$CHUNK.json
  if [ ! -f "$IDS" ]; then
    python - <<'PYEOF'
import json
rows = [json.loads(l) for l in open("/data/nay1023/datasets/math500.jsonl") if l.strip()]
pilot = set(json.load(open("/data/nay1023/h2kv/math500_pilot100.json")))
rest = [r["unique_id"] for r in rows if r["unique_id"] not in pilot]
assert len(rows) == 500 and len(rest) == 400, (len(rows), len(rest))
for k in range(4):
    json.dump(rest[k * 100:(k + 1) * 100], open(f"/data/nay1023/h2kv/math500_rest400_c{k + 1}.json", "w"))
print("묶음 4개 생성: 각 100문항")
PYEOF
  fi
fi
LIMIT=0
read -r -a ARR <<< "$CELLS"
if [ "$MODE" = "sanity" ]; then ARR=(h2o:128:2); LIMIT=5; OUT=$OUT/sanity; fi

ID=${SLURM_ARRAY_TASK_ID:-0}
CELL=${ARR[$ID]}
if [ -z "$CELL" ]; then echo "task=$ID: 할 셀 없음 (전체 ${#ARR[@]}개)"; exit 0; fi
IFS=: read -r METHOD BUDGET LAM <<< "$CELL"

echo "task=$ID mode=$MODE seed=$SEED chunk=$CHUNK cell=$METHOD:$BUDGET lambda=$LAM code_hash=$HASH node=$(hostname) start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import math_verify" 2>/dev/null || echo "[주의] math_verify 없음 → correct_mv 가 비어 기록됨 (h6_lambda_sweep.py 가 다시 채점하므로 분석에는 지장 없음)"

python -u run_nonterm.py \
  --model /data/nay1023/models/R1-Distill-Qwen-1.5B \
  --data  /data/nay1023/datasets/math500.jsonl \
  --ids   "$IDS" \
  --tasks "$SEED:$METHOD:$BUDGET" --penalty_lambda "$LAM" --limit $LIMIT --out_dir "$OUT"
echo "끝 task=$ID end=$(date '+%F %T')"
