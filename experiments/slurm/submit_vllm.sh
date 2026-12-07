#!/bin/bash
#SBATCH -J vllm
#SBATCH -p batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -t 1-00:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8],moana-y4
#SBATCH -o logs/%x_%A_%a.out
# 무압축 기준선을 vLLM으로 다시 생성 (check_vllm.py). 점검 1개 = 배열 작업 1개, 한 번에 1개씩(%1).
#   처음 한 번: sbatch setup_vllm.sh   (vllm 환경 설치, GPU 없이 CPU 1개)
#   본 실행:   sbatch --array=0-1%1 run_vllm.sh
#     0 deepseek:32768:4   DeepSeek 권장 프롬프트, 상한 32k, 문항당 4샘플 (공개 수치와 같은 조건)
#     1 ours:8192:4        우리 프롬프트, 상한 8k, 문항당 4샘플 (우리 기준선 49 / 45와 비교)
set -eo pipefail
source /data/nay1023/anaconda3/etc/profile.d/conda.sh
export HF_HOME=/data/nay1023/hf_cache PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
conda activate vllm
cd /data/nay1023/repos/kvpress/reason/lam

CHECKS=${CHECKS:-"deepseek:32768:4 ours:8192:4"}
read -r -a ARR <<< "$CHECKS"
ID=${SLURM_ARRAY_TASK_ID:-0}
C=${ARR[$ID]}
if [ -z "$C" ]; then echo "task=$ID: 할 점검 없음"; exit 0; fi
IFS=: read -r PROMPT MAXT N <<< "$C"
echo "task=$ID prompt=$PROMPT max=$MAXT n=$N node=$(hostname) start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u check_vllm.py --prompt "$PROMPT" --max_new_tokens "$MAXT" --n "$N" --seed 42
echo "끝 task=$ID end=$(date '+%F %T')"
