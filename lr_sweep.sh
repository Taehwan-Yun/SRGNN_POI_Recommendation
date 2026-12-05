#!/usr/bin/env bash
# 기본 학습률 스케줄(--lr 0.007 --lr_dc 0.5 --lr_dc_step 3)을 고른 탐색을 다시 돌립니다: 96개 설정 × seed 0–9 = 960런.
# 저장소 루트에서:  bash lr_sweep.sh   (CPU 4코어에서 JOBS=4로 1시간 15분 안팎)
# 비교 모델 GRU4Rec의 학습률(config/models/GRU4Rec.yaml)도 같은 설정·규칙으로 골랐습니다:  MODEL=GRU4Rec bash lr_sweep.sh
#   (결과 results/lr_sweep_GRU4Rec/, 표 tables/lr_sweep_GRU4Rec.csv)
# - 학습률 lr의 epoch e(1부터) 값 = lr * lr_dc ** (e // lr_dc_step). 설정마다 실험 폴더 $OUT/<설정 이름>/에 seed 10개.
#   1단계 lr 0.001–0.01 × (lr_dc 0.1·0.3·0.5 × lr_dc_step 3·5·10, 고정 lr) 50개,
#   2단계 lr 0.007–0.05 × (lr_dc 0.1·0.3·0.5 × lr_dc_step 3·5, 고정 lr) 35개,
#   3단계 처음 1–2 epoch만 크게: lr 0.02–0.05 × lr_dc 0.1·0.2·0.3 × lr_dc_step 2와 3 등 11개.
# - 선택 기준: 각 런의 검증 Recall@20(metrics.json의 valid_recall@20)을 seed 10개로 평균한 값이 가장 큰 설정.
#   시험 셋 값은 고르는 데 쓰지 않습니다. 나머지 인자는 기본값(검증 셋 10%, epochs 30, patience 10)입니다.
# - 끝나면 tables/lr_sweep.py가 설정별 표를 tables/lr_sweep.csv에 쓰고 상위 설정을 출력합니다.
# - 런 하나는 스레드 수와 상관없이 같은 값을 내므로(확인함), 런마다 스레드 1개로 JOBS개를 동시에 돌립니다.
#   끝난 런은 건너뛰므로 멈췄으면 같은 명령으로 이어서 돌립니다.
# 고칠 곳은 아래 네 줄입니다.

PYTHON=${PYTHON:-python}
MODEL=${MODEL:-SRGNN}
if [ "$MODEL" = "SRGNN" ]; then SUFFIX=""; else SUFFIX="_$MODEL"; fi
OUT=${OUT:-results/lr_sweep$SUFFIX}
JOBS=${JOBS:-4}

configs() {                                   # 한 줄에 "lr lr_dc lr_dc_step" 하나
  for LR in 0.001 0.002 0.003 0.005 0.01; do
    for DC in 0.1 0.3 0.5; do for ST in 3 5 10; do echo "$LR $DC $ST"; done; done
    echo "$LR 1.0 3"
  done
  for LR in 0.007 0.015 0.02 0.03 0.05; do
    for DC in 0.1 0.3 0.5; do for ST in 3 5; do echo "$LR $DC $ST"; done; done
    echo "$LR 1.0 3"
  done
  for LR in 0.02 0.03 0.05; do for DC in 0.1 0.2 0.3; do echo "$LR $DC 2"; done; done
  echo "0.03 0.2 3"; echo "0.05 0.2 3"
}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
configs | while read -r LR DC ST; do
  if [ "$DC" = "1.0" ]; then NAME="lr${LR}_const"; else NAME="lr${LR}_dc${DC}_st${ST}"; fi
  for SEED in 0 1 2 3 4 5 6 7 8 9; do
    echo "--lr $LR --lr_dc $DC --lr_dc_step $ST --seed $SEED --exp_name $NAME"
  done
done | xargs -P "$JOBS" -I{} sh -c "$PYTHON -B run.py --cpu --model $MODEL --output_dir $OUT {} > /dev/null 2>&1 || echo 'failed or already finished: {}'"

$PYTHON -B tables/lr_sweep.py "$OUT" "tables/lr_sweep$SUFFIX.csv"
