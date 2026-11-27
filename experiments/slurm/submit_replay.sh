#!/bin/bash
#SBATCH -J h3
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 1-00:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8]
#SBATCH -o logs/%x_%A_%a.out
# H3 로짓 재생 (기준선 gen_ids 대상)
#   sanity  : sbatch --export=ALL,MODE=sanity submit_replay.sh   (full·H2O 128 각 3문항)
#   본 실행 : sbatch --array=0-6%1 submit_replay.sh              (조건 1개 = 작업 1개)
#   재제출 시 완료 문항 건너뜀
set -eo pipefail

source /data/nay1023/anaconda3/etc/profile.d/conda.sh && conda activate h2kv
export HF_HOME=/data/nay1023/hf_cache PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
cd /data/nay1023/repos/kvpress/reason/nonterm

MODE=${MODE:-main}
ITEMS=${ITEMS:-all}          # nonterm: 미종료 문항만
CONDS=(full:0 h2o:128 random:128 h2o:512 random:256 h2o:256 random:512)
OUT=/data/nay1023/repos/kvpress/reason/results/h3

if [ "$MODE" = "sanity" ]; then
  LIST="full:0,h2o:128"; EXTRA="--limit 3"; OUT=$OUT/sanity
else
  ID=${SLURM_ARRAY_TASK_ID:-0}
  LIST=${CONDS[$ID]}; EXTRA=""
fi

echo "mode=$MODE conds=$LIST items=$ITEMS node=$(hostname) start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u replay_logits.py --conds "$LIST" --items "$ITEMS" --out_dir "$OUT" $EXTRA
echo "끝 end=$(date '+%F %T')"
