#!/bin/bash
#SBATCH -J nonterm
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 1-00:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8]
#SBATCH -o logs/%x_%A_%a.out
# λ=0 기준선 7조건 생성 (full, Random·H2O × 128/256/512, seed 42)
#   본 실행 : sbatch --array=0-3%1 submit_baseline.sh   (2조건씩 4작업)
#   sanity  : sbatch --export=ALL,MODE=sanity submit_baseline.sh
#   재제출 시 완료 조건 건너뜀, 진행분부터 이어 돌림
set -eo pipefail

source /data/nay1023/anaconda3/etc/profile.d/conda.sh && conda activate h2kv
export HF_HOME=/data/nay1023/hf_cache PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
cd /data/nay1023/repos/kvpress/reason/nonterm

MODEL=${MODEL:-/data/nay1023/models/R1-Distill-Qwen-1.5B}
MODE=${MODE:-main}
CHUNK=${CHUNK:-2}
SEEDS=(42)
# 한 작업에 H2O 2개가 겹치지 않는 순서
CONDS=(full:0 random:128 h2o:128 random:256 h2o:256 random:512 h2o:512)

TASKS=()
for s in "${SEEDS[@]}"; do for c in "${CONDS[@]}"; do TASKS+=("$s:$c"); done; done
LIMIT=0
OUT=/data/nay1023/repos/kvpress/reason/results/nonterm
if [ "$MODE" = "sanity" ]; then
  TASKS=(42:full:0 42:random:128); CHUNK=2; LIMIT=5; OUT=$OUT/sanity
fi

ID=${SLURM_ARRAY_TASK_ID:-0}
SLICE=("${TASKS[@]:$((ID*CHUNK)):$CHUNK}")
if [ ${#SLICE[@]} -eq 0 ]; then echo "task=$ID: 할 조건 없음 (전체 ${#TASKS[@]}개)"; exit 0; fi
LIST=$(IFS=,; echo "${SLICE[*]}")

echo "task=$ID mode=$MODE node=$(hostname) start=$(date '+%F %T')"
echo "conds=$LIST"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

python -u run_nonterm.py --model "$MODEL" --tasks "$LIST" --limit $LIMIT --out_dir "$OUT"
echo "끝 task=$ID end=$(date '+%F %T')"
