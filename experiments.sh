#!/usr/bin/env bash
# README 성능 비교표와 결과표를 다시 만듭니다: (SRGNN 설정 3개 + 비교 모델 3개) × seed 0–9 = 60런을 표와 같은 설정(CPU)으로
# 학습합니다(CPU에서 10분 안팎).
# 저장소 루트에서:  bash experiments.sh
# - 결과: $OUT/valid/SRGNN/run_<seed>/ (기본값: 튜닝한 학습률, 검증 셋으로 epoch 선택),
#   $OUT/valid/{GRU4Rec,ItemKNN,BPRMF}/run_<seed>/ (비교 모델, 기본 평가 방식, config/models/<모델>.yaml),
#   $OUT/notebook_lr/SRGNN/run_<seed>/ (노트북 학습률, 검증 셋으로 epoch 선택),
#   $OUT/notebook_protocol/SRGNN/run_<seed>/ (노트북 학습률, 노트북 방식: 시험 셋으로 epoch 선택)
#   각 실험 폴더의 summary.csv에 모델별로 seed별 값과 평균(mean)·표준편차(std)·중앙값(median)이 모입니다(utils/results.py).
# - 끝난 런(metrics.json이 있는 폴더)은 'metrics.json exists' 메시지만 내고 넘어가므로, 중간에 멈췄으면 같은 명령으로
#   이어서 돌립니다. 처음부터 다시: OUT=results/main2 bash experiments.sh, seed 일부만: SEEDS="0 1 2" bash experiments.sh
# - 기본 학습률을 고른 탐색은 lr_sweep.sh입니다.
# 고칠 곳은 아래 세 줄입니다.

PYTHON=${PYTHON:-python}
OUT=${OUT:-results/main}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}

NOTEBOOK_LR="--lr 0.001 --lr_dc 0.1 --lr_dc_step 3"     # 정리 전 노트북의 학습률 스케줄

for SEED in $SEEDS; do
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name valid                                            # 기본값
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name valid --model GRU4Rec                            # 비교 모델
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name valid --model ItemKNN                            # 비교 모델
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name valid --model BPRMF                              # 비교 모델
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name notebook_lr $NOTEBOOK_LR                         # 노트북 학습률
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name notebook_protocol --valid_portion 0 $NOTEBOOK_LR  # 노트북 방식
done
