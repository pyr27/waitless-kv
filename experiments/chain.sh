#!/bin/bash
#SBATCH -p debug_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --exclude=moana-u1,moana-u2,moana-u3,moana-u4,moana-u8,moana-y6,moana-y4,moana-r5
#SBATCH -o /data/debora1628/h2kv/logs/%x_%j.out
# ------------------------------------------------------------------
# 이어 돌리기 체인 (공용). /data/debora1628/h2kv/chain.sh 에 둔다.
# 사용:  sbatch -J placebo --export=ALL,JOB=placebo /data/debora1628/h2kv/chain.sh
#        sbatch -J seed43  --export=ALL,JOB=seed43  /data/debora1628/h2kv/chain.sh
#        sbatch -J h5      --export=ALL,JOB=h5      /data/debora1628/h2kv/chain.sh
# 안전장치: 30회 상한 / 10분 안에 죽으면 그 노드를 빼고 재시도(최대 3개) /
#          재제출 때도 기본 제외 목록 + 나쁜 노드 목록을 항상 함께 넘김
# ------------------------------------------------------------------
H=/data/debora1628/h2kv
BASE_EX="moana-u1,moana-u2,moana-u3,moana-u4,moana-u8,moana-y6,moana-y4,moana-r5"
source /data/debora1628/anaconda3/etc/profile.d/conda.sh && conda activate laat153
export HF_HUB_OFFLINE=1
cd $H/run

COMMON="--model /data/debora1628/models/R1-Distill-Qwen-1.5B --data /data/debora1628/datasets/math500.jsonl --ids $H/math500_pilot100.json"
STEM=nonterm__R1-Distill-Qwen-1.5B
DEC=max8192__t0.6p0.95
EXPECT=()
case "${JOB:-}" in
  placebo)   # A2: 위약 토큰 33개에 λ=2, full + H2O b128
    [ -f $H/placebo_ids.json ] || { echo "[CHAIN] placebo_ids.json 없음 — placebo_ids.py 먼저"; exit 1; }
    OUT=$H/results/placebo
    RUN="PLACEBO_IDS=$H/placebo_ids.json python run_placebo.py $COMMON --out_dir $OUT --tasks 42:full:0,42:h2o:128 --penalty_lambda 2"
    for c in full h2o_b128_r64; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__lam2__seed42.jsonl"); done ;;
  seed43)    # A1: seed 43으로 full·H2O b128 × λ 0·2
    OUT=$H/results/seed43
    RUN="python run_nonterm.py $COMMON --out_dir $OUT --tasks 43:full:0,43:h2o:128 && python run_nonterm.py $COMMON --out_dir $OUT --tasks 43:full:0,43:h2o:128 --penalty_lambda 2"
    for c in full h2o_b128_r64; do
      EXPECT+=("$OUT/${STEM}__${c}__${DEC}__seed43.jsonl" "$OUT/${STEM}__${c}__${DEC}__lam2__seed43.jsonl")
    done ;;
  h5)        # H5: H2O·Random × 예산 256·512 × λ 1·2 (λ=0은 base7 재사용)
    OUT=$H/results/nonterm
    RUN="for L in 2 1; do python run_nonterm.py $COMMON --out_dir $OUT --tasks 42:h2o:256,42:h2o:512,42:random:256,42:random:512 --penalty_lambda \$L || exit 1; done"
    for c in h2o_b256_r64 h2o_b512_r64 random_b256_r64 random_b512_r64; do
      for L in 1 2; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__lam${L}__seed42.jsonl"); done
    done ;;
  supp)      # 보완 1: full 32k λ=2 (100문항) → seed 43으로 H5 b256·b512 × λ 0·2
    OUT=$H/results/supp
    RUN="python run_nonterm.py $COMMON --out_dir $OUT --tasks 42:full:0 --max_new_tokens 32768 --penalty_lambda 2 || exit 1; for T in 43:random:256 43:h2o:256 43:random:512 43:h2o:512; do python run_nonterm.py $COMMON --out_dir $OUT --tasks \$T || exit 1; python run_nonterm.py $COMMON --out_dir $OUT --tasks \$T --penalty_lambda 2 || exit 1; done"
    EXPECT+=("$OUT/${STEM}__full__max32768__t0.6p0.95__lam2__seed42.jsonl")
    for c in h2o_b256_r64 h2o_b512_r64 random_b256_r64 random_b512_r64; do
      EXPECT+=("$OUT/${STEM}__${c}__${DEC}__seed43.jsonl" "$OUT/${STEM}__${c}__${DEC}__lam2__seed43.jsonl")
    done ;;
  h6s43)     # 보완 2: seed 43으로 full·H2O b128·Random b128 × λ 4·8·16
    OUT=$H/results/supp
    RUN="for L in 4 8 16; do python run_nonterm.py $COMMON --out_dir $OUT --tasks 43:full:0,43:h2o:128,43:random:128 --penalty_lambda \$L || exit 1; done"
    for c in full h2o_b128_r64 random_b128_r64; do
      for L in 4 8 16; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__lam${L}__seed43.jsonl"); done
    done ;;
  ban)       # 보완 3: 망설임 토큰 사실상 금지(λ=1000), seed 42, full·H2O b128·Random b128
    OUT=$H/results/supp
    RUN="python run_nonterm.py $COMMON --out_dir $OUT --tasks 42:full:0,42:h2o:128,42:random:128 --penalty_lambda 1000"
    for c in full h2o_b128_r64 random_b128_r64; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__lam1000__seed42.jsonl"); done ;;
  schedA)    # 점증 페널티 A: λ = min(0.25 × 지금까지 나온 망설임 수, 8), seed 42, 무압축·H2O b128
    OUT=$H/results/schedule_linear
    RUN="SCHEDULE=linear python run_schedule.py $COMMON --out_dir $OUT --tasks 42:full:0,42:h2o:128"
    for c in full h2o_b128_r64; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__seed42.jsonl"); done ;;
  schedB)    # 적응 페널티 B: 망설임이 1등일 때만 λ = min(1등 − 2등 + 0.5, 8), seed 42, 무압축·H2O b128
    OUT=$H/results/schedule_margin
    RUN="SCHEDULE=margin python run_schedule.py $COMMON --out_dir $OUT --tasks 42:full:0,42:h2o:128"
    for c in full h2o_b128_r64; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__seed42.jsonl"); done ;;
  schedC)    # 적응 페널티 C: 망설임 확률 합 P > 0.1 일 때만 P 를 0.1 로 낮추는 최소 λ, seed 42, 무압축·H2O b128
    OUT=$H/results/schedule_prob
    RUN="SCHEDULE=prob SCH_TAU=0.1 python run_schedule.py $COMMON --out_dir $OUT --tasks 42:full:0,42:h2o:128"
    for c in full h2o_b128_r64; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__seed42.jsonl"); done ;;
  schedD)    # 반대 방향 대조: 확률 0.3 미만인 망설임 토큰만 지움(Self-affirmation 억제 방식), seed 42, 무압축·H2O b128
    OUT=$H/results/schedule_lowprob
    RUN="SCHEDULE=lowprob SCH_TAU=0.3 python run_schedule.py $COMMON --out_dir $OUT --tasks 42:full:0,42:h2o:128"
    for c in full h2o_b128_r64; do EXPECT+=("$OUT/${STEM}__${c}__${DEC}__seed42.jsonl"); done ;;
  *) echo "[CHAIN] JOB 을 placebo | seed43 | h5 | supp | h6s43 | ban | schedA | schedB | schedC 중 하나로 주세요"; exit 1 ;;
esac
mkdir -p "$OUT"

if [ "${ITER:-0}" -ge 30 ]; then echo "[CHAIN] 반복 30회 초과 — 중단"; exit 0; fi
echo "[NODE] $SLURMD_NODENAME  JOB=$JOB  ITER=${ITER:-0}  BADNODES=${BADNODES:-}"
START=$(date +%s)
timeout 225m bash -c "$RUN"

DONE=0; for f in "${EXPECT[@]}"; do [ -f "$f" ] && DONE=$((DONE + 1)); done
TOTAL=${#EXPECT[@]}
ELAPSED=$(( $(date +%s) - START ))
NEXT=$(( ${ITER:-0} + 1 ))
echo "[CHAIN] $JOB 완료 ${DONE}/${TOTAL}, 이번 실행 ${ELAPSED}s"

if [ "$DONE" -ge "$TOTAL" ]; then
  echo "[CHAIN] 전부 완료"
elif [ "$ELAPSED" -ge 600 ]; then
  echo "[CHAIN] 재제출"
  sbatch -J "$SLURM_JOB_NAME" --exclude="${BASE_EX}${BADNODES:+,$BADNODES}" \
         --export=ALL,JOB=$JOB,ITER=$NEXT,BADNODES=${BADNODES:-} $H/chain.sh
else
  BAD="${BADNODES:+$BADNODES,}$SLURMD_NODENAME"
  if [ "$(echo "$BAD" | tr ',' '\n' | wc -l)" -le 3 ]; then
    echo "[CHAIN] 10분 안에 종료 — $SLURMD_NODENAME 제외하고 재제출 (제외: $BAD)"
    sbatch -J "$SLURM_JOB_NAME" --exclude="$BASE_EX,$BAD" \
           --export=ALL,JOB=$JOB,ITER=$NEXT,BADNODES=$BAD $H/chain.sh
  else
    echo "[CHAIN] 나쁜 노드 3개 이상 — 중단. 로그 확인"
  fi
fi