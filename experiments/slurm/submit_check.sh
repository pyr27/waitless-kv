#!/bin/bash
#SBATCH -J check
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 1-00:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8],moana-y4
#SBATCH -o logs/%x_%A_%a.out
# Full 기준선 점검 (check_generate.py). 점검 1개 = 배열 작업 1개, 한 번에 1개씩(%1).
#   기본: sbatch --array=0-3%1 run_check.sh
#     0 greedy_eq:ours:1024     우리 루프 vs HF generate, greedy 10문항 × 1024토큰 토큰 일치 (수 분)
#     1 ours:deepseek:8192      DeepSeek 권장 프롬프트로 바꾸면 미종료·정답률이 달라지나 (약 5시간)
#     2 hf:ours:8192            HF generate 샘플링으로 같은 조건 → 미종료·정답률 분포가 같나 (약 5시간)
#     3 ours:ours:32768         생성 상한을 공개 수치 조건(32k)으로 → 미종료가 사라지고 정답률이 80%대가 되나 (약 15~20시간)
#   하나만: sbatch --array=0 --export=ALL,CHECKS="ours:deepseek:32768" run_check.sh
#   끊기면 같은 명령을 다시 낸다(끝난 문항은 건너뜀).
set -eo pipefail
source /data/nay1023/anaconda3/etc/profile.d/conda.sh && conda activate h2kv
export HF_HOME=/data/nay1023/hf_cache PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
cd /data/nay1023/repos/kvpress/reason/lam

CHECKS=${CHECKS:-"greedy_eq:ours:1024 ours:deepseek:8192 hf:ours:8192 ours:ours:32768"}
read -r -a ARR <<< "$CHECKS"
ID=${SLURM_ARRAY_TASK_ID:-0}
C=${ARR[$ID]}
if [ -z "$C" ]; then echo "task=$ID: 할 점검 없음"; exit 0; fi
IFS=: read -r MODE PROMPT MAXT <<< "$C"
echo "task=$ID check=$MODE prompt=$PROMPT max=$MAXT node=$(hostname) start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u check_generate.py --mode "$MODE" --prompt "$PROMPT" --max_new_tokens "$MAXT" --seed 42 \
  --out_dir /data/nay1023/repos/kvpress/reason/results/check
echo "끝 task=$ID end=$(date '+%F %T')"
