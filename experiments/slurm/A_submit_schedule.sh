#!/bin/bash
#SBATCH -J sched
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 1-00:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8],moana-y[4-5]
#SBATCH -o logs/%x_%A_%a.out
# 실험 A: 선형 스케줄 λ = min(0.25 × k, 8), k = 그 문항에서 지금까지 나온 망설임 토큰 수
#   실행: sbatch --array=0-1%1 A_submit_schedule.sh        (셀 0 = full, 셀 1 = H2O 128, seed 42, pilot 100)
#   seed 43   : sbatch --array=0-1%1 --export=ALL,SEED=43 A_submit_schedule.sh            → results/schedule_linear_seed43/
#   새 100문항: sbatch --array=0-1%1 --export=ALL,CHUNK=1 A_submit_schedule.sh            → results/schedule_linear_n500/c1/
#              (CHUNK=1~4 = pilot을 뺀 400문항의 100문항 묶음, 묶음 목록은 run_lam.sh 가 이미 만들어 둠)
#   증가 폭 변경: sbatch --array=0-1%1 --export=ALL,STEP=0.5 A_submit_schedule.sh     → results/schedule_linear_step0.5/ (탐색용)
#   끊기면 같은 명령을 다시 낸다. 끝난 셀은 건너뛰고 진행분부터 이어서 한다.
set -eo pipefail

source /data/nay1023/anaconda3/etc/profile.d/conda.sh && conda activate h2kv
export HF_HOME=/data/nay1023/hf_cache PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
cd /data/nay1023/repos/kvpress/reason/lam

EXPECT=${EXPECT:-51bd4ac1d8}
HASH=$(cat kv_evict.py run_nonterm.py | md5sum | cut -c1-10)
if [ "$HASH" != "$EXPECT" ]; then
  echo "code_hash 불일치: $HASH (기대 $EXPECT). 실행 중단"; exit 1
fi

CELLS=${CELLS:-"full:0 h2o:128"}
SEED=${SEED:-42}
CHUNK=${CHUNK:-0}
STEP=${STEP:-0.25}
OUT=/data/nay1023/repos/kvpress/reason/results/schedule_linear
if [ "$STEP" != "0.25" ]; then OUT=${OUT}_step$STEP; fi
IDS=/data/nay1023/h2kv/math500_pilot100.json
if [ "$SEED" != "42" ]; then OUT=${OUT}_seed$SEED; fi
if [ "$CHUNK" != "0" ]; then
  OUT=/data/nay1023/repos/kvpress/reason/results/schedule_linear_n500/c$CHUNK
  if [ "$STEP" != "0.25" ]; then OUT=/data/nay1023/repos/kvpress/reason/results/schedule_linear_step${STEP}_n500/c$CHUNK; fi
  IDS=/data/nay1023/h2kv/math500_rest400_c$CHUNK.json
  if [ ! -f "$IDS" ]; then echo "묶음 목록 없음: $IDS (run_lam.sh CHUNK 실행으로 먼저 만든다)"; exit 1; fi
fi
read -r -a ARR <<< "$CELLS"
ID=${SLURM_ARRAY_TASK_ID:-0}
CELL=${ARR[$ID]}
if [ -z "$CELL" ]; then echo "task=$ID: 할 셀 없음"; exit 0; fi
IFS=: read -r METHOD BUDGET <<< "$CELL"

echo "task=$ID seed=$SEED chunk=$CHUNK cell=$METHOD:$BUDGET schedule=linear step=$STEP code_hash=$HASH node=$(hostname) start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

SCHEDULE=linear SCH_STEP=$STEP SCH_MAX=8 python -u A_run_schedule.py \
  --model /data/nay1023/models/R1-Distill-Qwen-1.5B \
  --data  /data/nay1023/datasets/math500.jsonl \
  --ids   "$IDS" \
  --tasks "$SEED:$METHOD:$BUDGET" --out_dir "$OUT"
echo "끝 task=$ID end=$(date '+%F %T')"
