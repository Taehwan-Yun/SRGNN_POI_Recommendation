#!/usr/bin/env bash
# 학습률 밖의 하이퍼파라미터(배치 크기, L2, hidden 크기, SRGNN의 GNN step·hybrid)와 학습률을 함께 고른 탐색을 다시 돌립니다.
# 저장소 루트에서:  bash hp_sweep.sh   (SRGNN 약 1,100런, CPU 4코어에서 JOBS=4로 1시간 30분 안팎)
# 비교 모델도 같은 후보·규칙으로:  MODEL=GRU4Rec bash hp_sweep.sh  (결과 results/hp_sweep_GRU4Rec/, 표 tables/hp_sweep_GRU4Rec.csv)
# - 출발점은 모델의 현재 설정(config/config.yaml, config/models/<모델>.yaml)이고, 단계마다 바꾸는 값만 명령줄로 줍니다.
#   1단계 (s1_)    하나씩만 바꿈: l2 0·1e-6·3e-5·1e-4·3e-4·1e-3, hidden_size 32·48·64·100·128·160·200,
#                  batch_size 8·32·64·100, SRGNN이면 step 2·3과 --hybrid (그리고 현재 설정 s1_base)
#   2-1단계 (s21_) batch_size 48·64·100·128 × lr 0.007·0.01·0.015·0.02·0.03 (lr_dc, lr_dc_step은 현재 값)
#   2-2단계 (s22_) 2-1단계 1등의 batch_size·lr에서 hidden_size 64·80·100·128·160·200 × l2 1e-5·1e-4·1e-3·3e-3·1e-2·3e-2·1e-1
#   2-3단계 (s23_) 2-2단계 1등의 hidden_size·l2에서 다시 batch_size 48·64·100·128 × lr 0.007·0.01·0.015·0.02·0.03
#   3단계          1·2단계 전체의 상위 5개를 seed 10–19로 더 돌림
#   1·2단계는 seed 0–9이고, 순위는 검증 Recall@20(metrics.json의 valid_recall@20)의 seed 평균입니다. 최종 선택은 3단계
#   5개 중 seed 0–19 평균이 가장 큰 설정입니다. 시험 셋 값은 고르는 데 쓰지 않습니다.
#   확인           최종 설정과 현재 설정을 탐색에 쓰지 않은 seed 20–29로 돌려 시험 값만 봅니다(${OUT}_holdout/).
# - 표: tables/hp_sweep.py가 tables/hp_sweep<_모델>.csv에 쓰고 최종 선택을 출력합니다.
# - 런 하나는 스레드 수와 상관없이 같은 값을 내므로, 런마다 스레드 1개로 JOBS개를 동시에 돌립니다.
#   끝난 런은 건너뛰므로 멈췄으면 같은 명령으로 이어서 돌립니다.
# 고칠 곳은 아래 네 줄입니다.

PYTHON=${PYTHON:-python}
MODEL=${MODEL:-SRGNN}
if [ "$MODEL" = "SRGNN" ]; then SUFFIX=""; else SUFFIX="_$MODEL"; fi
OUT=${OUT:-results/hp_sweep$SUFFIX}
JOBS=${JOBS:-4}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
TABLE="tables/hp_sweep$SUFFIX.csv"
SEEDS0="0 1 2 3 4 5 6 7 8 9"

run_all() {   # 표준 입력의 줄 "설정 이름|run.py 인자"마다 seed들을 돌림. $1 = 결과 폴더, 나머지 인자 = seed
  local dir=$1; shift
  while IFS='|' read -r NAME OPTS; do
    for SEED in "$@"; do echo "$OPTS --seed $SEED --exp_name $NAME"; done
  done | xargs -P "$JOBS" -I{} sh -c "$PYTHON -B run.py --cpu --model $MODEL --output_dir $dir {} > /dev/null 2>&1 || echo 'failed or already finished: {}'"
}
best() {      # 이름이 $1(쉼표로 여러 개)로 시작하는 설정 중 상위 $2개, "이름|인자"
  $PYTHON -B tables/hp_sweep.py best "$OUT" "$1" "$2"
}
pick() {      # "이름|인자"에서 인자 중 $2, $3에 해당하는 것만 꺼냄
  echo "$1" | cut -d'|' -f2 | tr -s ' ' '\n' | paste - - | grep -E "^--($2|$3)	" | tr '\n\t' '  '
}

stage1() {
  echo "s1_base|"
  for V in 0 1e-6 3e-5 1e-4 3e-4 1e-3; do echo "s1_l2_$V|--l2 $V"; done
  for V in 32 48 64 100 128 160 200; do echo "s1_hid_$V|--hidden_size $V"; done
  for V in 8 32 64 100; do echo "s1_bs_$V|--batch_size $V"; done
  if [ "$MODEL" = "SRGNN" ]; then
    for V in 2 3; do echo "s1_step_$V|--step $V"; done
    echo "s1_hybrid|--hybrid"
  fi
}
batch_lr() {  # $1 = 이름 앞부분, $2 = 함께 줄 인자
  for BS in 48 64 100 128; do for LR in 0.007 0.01 0.015 0.02 0.03; do
    echo "${1}_bs${BS}_lr${LR}|$2 --batch_size $BS --lr $LR"
  done; done
}
hidden_l2() { # $1 = 이름 앞부분, $2 = 함께 줄 인자
  for H in 64 80 100 128 160 200; do for L in 1e-5 1e-4 1e-3 3e-3 1e-2 3e-2 1e-1; do
    echo "${1}_hid${H}_l2_${L}|$2 --hidden_size $H --l2 $L"
  done; done
}

stage1 | run_all "$OUT" $SEEDS0
batch_lr s21 "" | run_all "$OUT" $SEEDS0
B21=$(best s21_ 1); echo "2-1단계 1등: $B21"
hidden_l2 "s22_$(echo "${B21%%|*}" | sed 's/^s21_//')" "$(pick "$B21" batch_size lr)" | run_all "$OUT" $SEEDS0
B22=$(best s22_ 1); echo "2-2단계 1등: $B22"
batch_lr "s23_$(echo "${B22%%|*}" | sed -E 's/^s22_bs[^_]+_lr[^_]+_//')" "$(pick "$B22" hidden_size l2)" | run_all "$OUT" $SEEDS0
best s1_,s21_,s22_,s23_ 5 | run_all "$OUT" 10 11 12 13 14 15 16 17 18 19
$PYTHON -B tables/hp_sweep.py table "$OUT" "$TABLE"

{ $PYTHON -B tables/hp_sweep.py choice "$OUT"; echo "s1_base|"; } | run_all "${OUT}_holdout" 20 21 22 23 24 25 26 27 28 29
echo "확인(seed 20–29, 시험 값): ${OUT}_holdout/<설정>/summary.csv"
