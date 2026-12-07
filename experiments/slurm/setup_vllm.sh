#!/bin/bash
#SBATCH -J vllm_setup
#SBATCH -p batch_ce_ugrad
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 0-04:00:00
#SBATCH -x moana-r[1-5],moana-u[1-4,8],moana-y4
#SBATCH -o logs/%x_%j.out
# vllm 전용 conda 환경 설치. GPU 없이 CPU 1개로 한 번만 돌린다.
# 서버 드라이버가 CUDA 12.2라서 최신 vllm(CUDA 13)은 못 쓴다. CUDA 12.1용 torch 2.4를 쓰는 vllm 0.6.3.post1로 고정.
#   sbatch setup_vllm.sh
set -eo pipefail
source /data/nay1023/anaconda3/etc/profile.d/conda.sh
export PIP_CACHE_DIR=/data/nay1023/.cache/pip TMPDIR=/data/nay1023/tmp
conda env remove -y -n vllm || true
conda create -y -n vllm python=3.10
conda activate vllm
pip install "vllm==0.6.3.post1" math-verify
python -c "import torch, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
