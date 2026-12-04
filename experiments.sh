#!/usr/bin/env bash
# README 결과표를 다시 만듭니다: 평가 방식 2개 × seed 0–9 = 20런을 표와 같은 설정(CPU)으로 학습합니다(CPU에서 5분 안팎).
# 저장소 루트에서:  bash experiments.sh
# - 결과: $OUT/valid/SRGNN/run_<seed>/ (기본값: 검증 셋으로 epoch 선택), $OUT/notebook_protocol/SRGNN/run_<seed>/ (노트북 방식)
#   각 실험 폴더의 summary.csv에 seed별 값과 평균(mean)·표준편차(std)·중앙값(median)이 모입니다(utils/results.py).
# - 끝난 런(metrics.json이 있는 폴더)은 'metrics.json exists' 메시지만 내고 넘어가므로, 중간에 멈췄으면 같은 명령으로
#   이어서 돌립니다. 처음부터 다시: OUT=results/main2 bash experiments.sh, seed 일부만: SEEDS="0 1 2" bash experiments.sh
# 고칠 곳은 아래 세 줄입니다.

PYTHON=${PYTHON:-python}
OUT=${OUT:-results/main}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}

for SEED in $SEEDS; do
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name valid                               # 기본값
  $PYTHON -B run.py --cpu --seed $SEED --output_dir $OUT --exp_name notebook_protocol --valid_portion 0 # 노트북 방식
done
