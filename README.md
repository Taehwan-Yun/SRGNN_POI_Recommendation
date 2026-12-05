# SRGNN POI Recommendation — 세션 그래프 신경망 기반 다음 방문 장소 추천

사용자가 지금까지 방문한 장소(POI, Point of Interest) 순서를 하나의 세션 그래프로 보고, 다음에 방문할 장소를 추천하는 SR-GNN(Wu et al., AAAI 2019) 실험 코드입니다. 하나은행 앱 MAU를 늘리기 위한 생활 밀착형 디지털 서비스 개발 프로젝트(DigitalHana)에서, 모임 관리 서비스에 붙일 장소 추천 기능으로 만들었습니다.

![SR-GNN 기반 POI 추천 모델](https://github.com/user-attachments/assets/d9f654bb-c63e-4d2d-81bc-2c0bc426bdc3)

- 데이터 설명: [data/README.md](data/README.md)

## 목차

1. [환경 설치](#환경-설치)
2. [디렉토리 구조](#디렉토리-구조)
3. [실행 방법](#실행-방법)
4. [성능 비교](#성능-비교)
5. [평가 방식과 결과](#평가-방식과-결과)
6. [참고문헌](#참고문헌)

## 환경 설치

Python 3.10 이상이 필요합니다. 데이터가 작아(세션 2천여 개) CPU에서도 한 번 학습이 1분 안에 끝납니다.

```bash
conda create -n srgnn python=3.11
conda activate srgnn
pip install -r requirements.txt
```

- GPU를 쓰려면 [PyTorch 설치 안내](https://pytorch.org)에서 CUDA 버전에 맞는 torch를 먼저 설치한 뒤 위 명령을 실행합니다.
- 설치 확인: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`

## 디렉토리 구조

```
SRGNN_POI_Recommendation/
├── README.md
├── requirements.txt
├── run.py                  실행 진입점(한 번의 학습·평가)
├── experiments.sh          README 성능 비교표·결과표(70런)를 다시 만드는 스크립트
├── lr_sweep.sh             학습률을 고른 첫 탐색(960런)을 다시 돌리는 스크립트(MODEL=GRU4Rec 등이면 그 비교 모델)
├── hp_sweep.sh             SRGNN의 배치 크기·L2·hidden 크기 등과 학습률을 함께 고른 탐색(약 1,100런)을 다시 돌리는 스크립트(MODEL 변수 같음)
├── config/                 config.yaml(학습 설정), models/<모델>.yaml(모델별 설정: SRGNN, GRU4Rec, ItemKNN, BPRMF)
├── data/                   dataset.py(데이터 읽기·검증 분할·세션 그래프), train.pkl, test.pkl, all_train_seq.pkl
├── models/                 srgnn.py(SR-GNN 모델), 비교 모델 gru4rec.py(GRU4Rec), itemknn.py(Item-KNN), bprmf.py(BPR-MF)
├── exp/                    exp_recommendation.py(학습·검증·시험 루프)
├── utils/                  인자 정의(args.py), 설정 읽기(setup.py), 지표(metrics.py), 결과 파일·seed 요약(results.py)
├── tables/                 lr_sweep.py·hp_sweep.py(탐색 결과표 만들기), lr_sweep.csv·hp_sweep.csv(그 결과), *_<비교 모델>.csv(비교 모델)
└── results/                실행 결과(git에 올리지 않음)
```

## 실행 방법

저장소 루트에서 실행합니다.

```bash
python -B run.py [인자 ...]
```

- 모든 인자와 설명: `python -B run.py --help`, 자주 쓰는 인자는 아래 [인자 설명](#인자-설명)에 있습니다.
- 값의 우선순위는 **명령줄 인자 > 모델 설정(`config/models/<모델>.yaml`) > 기본 설정(`config/config.yaml`) > 코드 기본값(`utils/args.py`)** 순입니다. `config/config.yaml`에는 모든 모델이 함께 쓰는 코드 기본값(원래 노트북의 batch 16, hidden 80, epoch 30, L2 1e-5, patience 10에 학습률만 0.007에서 시작해 epoch 3, 6, 9, …마다 0.5배로 바꾼 값)이 들어 있고, 모델별 설정 파일이 그 모델에만 값을 덮어씁니다.
  - **SR-GNN**(`config/models/SRGNN.yaml`): 검증 셋으로 고른 **batch 64, lr 0.015(epoch 3, 6, 9, …마다 0.5배), L2 0.01, hidden 80**, GNN step 1, nonhybrid([하이퍼파라미터 설정](#하이퍼파라미터-설정) 참고).
  - 비교 모델: `config/models/GRU4Rec.yaml`, `config/models/BPRMF.yaml`(학습률 등 포함), `config/models/ItemKNN.yaml`.
  - `--config none`이면 설정 파일을 읽지 않고 코드 기본값만 씁니다(SR-GNN은 이번 튜닝 전 설정). 모든 실행에 쓸 값은 설정 파일에서 바꿉니다.
- 결과는 `<output_dir>/<exp_name>/<model>/run_<seed>/`에 생깁니다.
  - `config.json`: 쓰인 모든 인자와 데이터 크기
  - `training.csv`: epoch별 학습률, 학습 손실(배치 평균), 검증(또는 시험) 지표
  - `checkpoint.pth`: 고른 epoch의 가중치
  - `metrics.json`: 최종 지표. 이 파일이 있는 폴더(끝난 런)에는 다시 쓰지 않고 멈춥니다.
  - 실험 폴더 `<output_dir>/<exp_name>/summary.csv`: 그 실험의 끝난 런을 seed별 한 줄씩 모으고 평균(mean)·표준편차(std)·중앙값(median)을 붙인 표로, 런이 끝날 때마다 다시 만듭니다. 한 `exp_name`에는 설정 하나를 seed만 바꿔 돌립니다. 설정이 다른 런이 섞이면 경고를 내고, 다른 설정을 열로 보여 주며, 평균·표준편차·중앙값 줄은 붙이지 않습니다.
- epoch 번호는 1부터 셉니다.

### 실행 예시

```bash
# 1) 기본 설정: 학습 세션의 10%를 검증용으로 떼어 epoch를 고르고, 시험 셋은 마지막에 한 번 평가
python -B run.py
# → results/basic/SRGNN/run_0/

# 2) README 성능 비교표·결과표 다시 만들기(seed 0–9 × SRGNN 설정 4개와 비교 모델 3개, CPU에서 10분 안팎)
bash experiments.sh
# → results/main/valid/summary.csv(SRGNN, GRU4Rec, ItemKNN, BPRMF), results/main/lr_only/summary.csv,
#   results/main/notebook/summary.csv, results/main/notebook_protocol/summary.csv
#   중간에 멈췄으면 같은 명령으로 이어서 돌립니다. 끝난 런은 'metrics.json exists' 메시지만 내고 건너뜁니다.
#   처음부터 다시: OUT=results/main2 bash experiments.sh, seed 일부만: SEEDS="0 1 2" bash experiments.sh

# 3) 설정 하나를 seed 여러 개로(결과는 results/hybrid/summary.csv에 모임)
for s in 0 1 2 3 4; do python -B run.py --hybrid --seed $s --exp_name hybrid; done

# 4) 원래 노트북과 같은 학습 설정과 평가 방식(검증 셋 없음, 아래 설명 참고)
python -B run.py --valid_portion 0 --batch_size 16 --lr 0.001 --lr_dc 0.1 --l2 1e-5 --exp_name notebook_protocol

# 5) 빠른 동작 확인(2 epoch, 배치 5개)
python -B run.py --epochs 2 --max_batches 5 --output_dir /tmp/srgnn_smoke

# 6) 학습률을 고른 첫 탐색 다시 돌리기(96개 설정 × seed 10개, CPU 4코어에서 1시간 15분 안팎)
bash lr_sweep.sh
# → results/lr_sweep/<설정>/summary.csv, tables/lr_sweep.csv(설정별 표, 검증 Recall@20 평균 순)
#   비교 모델의 학습률 탐색: MODEL=GRU4Rec bash lr_sweep.sh → tables/lr_sweep_GRU4Rec.csv (BPRMF도 같음)

# 7) SR-GNN 설정(배치 크기, L2, hidden 크기 등과 학습률)을 고른 탐색 다시 돌리기(약 1,100런, CPU 4코어에서 1시간 30분 안팎)
bash hp_sweep.sh
# → results/hp_sweep/<설정>/summary.csv, tables/hp_sweep.csv(설정별 표), 확인용 results/hp_sweep_holdout/
#   비교 모델에도 같은 후보·규칙으로: MODEL=GRU4Rec bash hp_sweep.sh → tables/hp_sweep_GRU4Rec.csv (BPRMF도 같음)

# 8) 비교 모델(설정은 config/models/<모델>.yaml)
python -B run.py --model GRU4Rec
python -B run.py --model ItemKNN
python -B run.py --model BPRMF
```

### 인자 설명

| 인자 | 설명 | 기본값 |
|---|---|---|
| `--model` | 모델: `SRGNN`, 비교 모델 `GRU4Rec`, `ItemKNN`, `BPRMF` | SRGNN |
| `--valid_portion` | 검증용으로 떼는 학습 세션 비율(0과 1 사이). `0`이면 노트북 방식 | 0.1 |
| `--select_metric` | epoch를 고르는 지표(`recall`, `mrr`, `ndcg`, 가장 큰 `--topk`에서) | recall |
| `--seed` | 초기 가중치·배치 순서·검증 분할의 seed | 0 |
| `--epochs`, `--patience` | 최대 epoch 수, 나아지지 않으면 멈출 때까지의 epoch 수 | 30, 10 |
| `--lr`, `--lr_dc`, `--lr_dc_step`, `--l2` | 학습률, 감쇠 배율, 감쇠 간격(epoch), L2 가중치 감쇠. epoch e(1부터)의 학습률은 `lr × lr_dc^(e // lr_dc_step)` | 0.007, 0.5, 3, 1e-5 (SR-GNN은 `SRGNN.yaml`의 0.015, 0.5, 3, 0.01) |
| `--batch_size` | 배치 크기 | 16 (SR-GNN은 `SRGNN.yaml`의 64) |
| `--hidden_size`, `--step` | 임베딩 크기, GNN 메시지 전달 횟수 | 80, 1 |
| `--hybrid` | 논문의 hybrid 세션 임베딩(attention 요약에 마지막 위치의 벡터를 이어 붙임). 없으면 nonhybrid(attention 요약만) | nonhybrid |
| `--topk` | Recall@K, MRR@K, NDCG@K의 K(여러 개) | 5 10 20 |
| `--num_layers`, `--dropout` | GRU4Rec의 GRU 층 수, 임베딩 dropout | 1, 0 |
| `--knn_lambda`, `--knn_alpha` | Item-KNN 유사도의 축소 항, 정규화 지수(0.5 = 코사인) | 50, 0.5 |
| `--output_dir`, `--exp_name` | 결과 폴더 `<output_dir>/<exp_name>/` | results, basic |
| `--cpu`, `--gpu N` | CPU로만 실행, N번 GPU로 실행(없으면 GPU가 있을 때 GPU) | |
| `--max_batches N` | 빠른 동작 확인용: epoch마다 배치 N개만 사용 | |
| `--config` | 설정 파일(`none`이면 코드 기본값만) | config/config.yaml |

## 성능 비교

네 모델을 같은 평가 방식(학습 세션의 10%로 epoch를 고르고 시험 셋 514개로 한 번 평가, [평가 방식과 결과](#평가-방식과-결과))으로 seed 0–9씩 돌린 시험 셋 결과의 평균 ± 표준편차(%)입니다(`bash experiments.sh`의 `results/main/valid/summary.csv`). 굵은 글씨가 가장 높은 값입니다.

| 지표 | SR-GNN | GRU4Rec | Item-KNN | BPR-MF |
|---|---|---|---|---|
| Recall@5 | **41.09 ± 1.14** | 35.18 ± 1.56 | 37.14 ± 0.68 | 39.12 ± 1.55 |
| Recall@10 | **54.53 ± 1.25** | 47.80 ± 1.84 | 45.45 ± 0.76 | 53.58 ± 0.57 |
| Recall@20 | **68.11 ± 1.27** | 60.60 ± 1.83 | 51.36 ± 0.48 | 66.28 ± 0.92 |
| MRR@5 | **23.79 ± 0.81** | 21.22 ± 1.04 | 23.07 ± 0.70 | 23.25 ± 0.95 |
| MRR@10 | **25.57 ± 0.80** | 22.90 ± 1.03 | 24.18 ± 0.68 | 25.17 ± 0.86 |
| MRR@20 | **26.52 ± 0.78** | 23.78 ± 0.95 | 24.59 ± 0.67 | 26.09 ± 0.87 |
| NDCG@5 | **28.08 ± 0.82** | 24.68 ± 1.08 | 26.57 ± 0.64 | 27.17 ± 1.00 |
| NDCG@10 | **32.42 ± 0.80** | 28.76 ± 1.10 | 29.27 ± 0.62 | 31.84 ± 0.72 |
| NDCG@20 | **35.85 ± 0.74** | 31.98 ± 0.85 | 30.76 ± 0.57 | 35.10 ± 0.73 |

- 비교 모델: **GRU4Rec**(`models/gru4rec.py`)은 방문 순서를 GRU로 읽는 RNN 모델, **Item-KNN**(`models/itemknn.py`)은 학습 없이 마지막으로 방문한 POI와 같은 방문 기록에 자주 함께 나온 POI를 추천하는 이웃 기반 협업 필터링, **BPR-MF**(`models/bprmf.py`)는 행렬 분해 협업 필터링입니다. 세션에 사용자 ID가 없으므로 BPR-MF는 세션에서 방문한 POI 벡터의 평균을 사용자 벡터로 씁니다(방문 순서는 쓰지 않음).
- 학습하는 모델(SR-GNN, GRU4Rec, BPR-MF)은 모두 같은 후보와 규칙(검증 Recall@20)으로 학습률(`lr_sweep.sh`)과 배치 크기·L2·hidden 크기(`hp_sweep.sh`)를 골랐습니다(`MODEL=<모델>`, 표는 `tables/*_<모델>.csv`). Item-KNN의 축소 항 λ도 검증 셋으로 골랐습니다.
- SR-GNN이 9개 지표 모두에서 가장 높고, 순서를 쓰지 않는 BPR-MF가 근소한 차이로 뒤따릅니다(Recall@20 1.8점 차이).

## 평가 방식과 결과

지표는 Recall@K(정답 POI가 상위 K개 안에 든 비율), MRR@K(정답 순위의 역수 평균, K위 밖은 0), NDCG@K(정답 순위 r에 1/log2(r+1)을 주는 평균, K위 밖은 0)이고 K는 5, 10, 20이며, 백분율로 적습니다. 세션 추천에서 가장 흔히 쓰는 지표와 K입니다. 아래 학습률 표와 결과표는 Recall@20 / MRR@20만 적었고, 나머지는 각 실험의 `summary.csv`에 있습니다.

- **기본값(검증 셋으로 epoch 선택)**: 학습 세션의 10%(158개)를 검증 셋으로 떼어 그 Recall@20으로 epoch를 고르고(같은 값이면 앞 epoch), 시험 셋(514개)은 그 epoch의 가중치로 한 번만 평가합니다.
- **노트북 방식(`--valid_portion 0`)**: 정리 전 노트북(`code/main.ipynb`)처럼 검증 셋 없이 매 epoch 시험 셋을 평가하고, 지표마다 가장 좋았던 epoch의 값을 보고합니다. 시험 셋으로 epoch를 고르므로 원칙적으로 낙관적인 값입니다. 노트북은 지금 git 기록에만 있습니다([0f1dda0의 code/main.ipynb](https://github.com/Taehwan-Yun/SRGNN_POI_Recommendation/blob/0f1dda0/code/main.ipynb), 또는 `git show 0f1dda0:code/main.ipynb > main.ipynb`). 노트북에 저장된 결과는 Recall@20 55.45, MRR@20 21.06입니다(epoch 번호는 노트북 출력에서 0부터 세어 각각 29와 11, 이 저장소처럼 1부터 세면 30과 12이며, 동점이면 뒤 epoch를 적었습니다). 노트북은 seed를 고정하지 않아 이 값을 그대로 다시 낼 수는 없습니다. 아래 표에서 seed 0의 Recall@20이 55.45로 같은 것은 우연입니다(MRR@20은 다름).

### 학습률 설정

첫 단계로 학습률만 다시 골라 **0.007에서 시작해 epoch 3, 6, 9, …마다 0.5배**로 바꿨습니다(`--lr 0.007 --lr_dc 0.5 --lr_dc_step 3`, 지금 `config/config.yaml`의 공통 기본값). 노트북은 0.001에서 시작해 0.1배씩 줄였는데(`--lr 0.001 --lr_dc 0.1`), 그러면 seed 10개 중 3개가 학습 초반에 정체했습니다(아래 결과표의 "노트북 설정" 열). 이 절은 그 첫 탐색의 기록입니다. 그 뒤 배치 크기·L2와 함께 다시 골라, 지금 SR-GNN은 배치 64에서 lr 0.015를 씁니다([하이퍼파라미터 설정](#하이퍼파라미터-설정)).

- **고른 방법**: `lr_sweep.sh`로 학습률 스케줄 96개(lr 0.001–0.05, 감쇠 배율 0.1–0.5와 고정, 감쇠 간격 2–10 epoch)를 각각 seed 0–9로 학습했습니다(960런, 나머지 인자는 기본값). 각 런의 검증 Recall@20(고른 epoch의 값)을 seed 10개로 평균해 가장 높은 설정을 골랐고, **시험 셋 값은 고르는 데 쓰지 않았습니다.** 설정 96개의 표는 [tables/lr_sweep.csv](tables/lr_sweep.csv)(검증 Recall@20 평균 순)에 있습니다.
- 학습률마다 가장 좋았던 설정(검증 Recall@20 평균 순위)입니다. 검증 값으로 골랐고, 시험 값은 참고로만 적었습니다.

| 학습률 | 가장 좋았던 스케줄 | 순위 (96개 중) | 검증 Recall@20 / MRR@20 (seed 평균) | 검증 Recall@20이 가장 낮은 seed | 시험 Recall@20 / MRR@20 (참고) |
|---|---|---|---|---|---|
| 0.001 (노트북 스케줄) | 3 epoch마다 0.1배 | 94 | 40.63 / 14.82 | 15.19 | 41.85 / 14.78 |
| 0.001 | 고정 | 68 | 55.25 / 20.48 | 35.44 | 55.95 / 22.37 |
| 0.002 | 10 epoch마다 0.1배 | 42 | 58.04 / 21.91 | 36.71 | 58.93 / 23.43 |
| 0.003 | 고정 | 39 | 58.16 / 21.63 | 36.08 | 60.06 / 23.30 |
| 0.005 | 고정 | 31 | 58.54 / 22.09 | 34.81 | 60.18 / 23.22 |
| **0.007** | **3 epoch마다 0.5배 (기본값)** | **1** | **61.33 / 22.94** | 34.18 | 63.33 / 24.94 |
| 0.01 | 3 epoch마다 0.5배 | 2 | 61.01 / 21.72 | 32.28 | 62.41 / 24.18 |
| 0.015 | 5 epoch마다 0.5배 | 15 | 60.25 / 21.06 | 30.38 | 62.96 / 23.10 |
| 0.02 | 3 epoch마다 0.5배 | 16 | 60.25 / 21.41 | 29.75 | 63.35 / 23.41 |
| 0.03 | 3 epoch마다 0.5배 | 29 | 58.92 / 20.88 | 29.75 | 59.84 / 22.62 |
| 0.05 | 3 epoch마다 0.5배 | 65 | 56.01 / 19.44 | 51.90 | 58.87 / 22.57 |

- 노트북의 학습률 0.001은 작습니다. 감쇠를 없애도(고정) seed 3개가 다른 seed보다 크게 낮습니다. 0.007–0.01에서 가장 좋고, 0.03부터 다시 나빠집니다.
- 상위 설정끼리의 차이는 작습니다. 1–5위가 검증 Recall@20 60.8–61.3이고, 검증 셋 158개에서 세션 하나는 0.63점입니다. 학습률이 0.007–0.01이고 처음 몇 epoch 동안 크게 줄이지 않으면 결과가 비슷합니다.
- 처음 1–2 epoch만 학습률을 크게(0.02–0.05) 하고 빨리 줄이는 스케줄 11개(lr_dc_step 2 등)도 봤지만 더 좋지 않았습니다(가장 좋은 것이 51위). 정체는 초반 학습률이 너무 작아서 생기므로, 초반 학습률을 더 낮추는 warmup은 후보에 넣지 않았습니다.
- 고른 설정이 seed 0–9에만 잘 맞았는지 보려고, 탐색에 쓰지 않은 seed 10–19로도 돌렸습니다. 시험 Recall@20 / MRR@20 평균이 새 기본값 61.11 ± 11.60 / 24.22 ± 3.25(중앙값 66.44 / 25.69), 노트북 학습률 39.40 ± 13.10 / 14.06 ± 6.27(중앙값 46.50 / 17.55)로, seed 0–9와 같은 차이가 났습니다.

### 하이퍼파라미터 설정

SR-GNN의 기본값은 **batch 64, lr 0.015(epoch 3, 6, 9, …마다 0.5배), L2 0.01, hidden 80, GNN step 1, nonhybrid**입니다(`config/models/SRGNN.yaml`). 학습률만 튜닝한 이전 기본값은 batch 16, lr 0.007, L2 1e-5였고, seed에 따라 결과가 크게 흔들렸습니다(아래 결과표의 "학습률만 튜닝" 열).

- **고른 방법**: `hp_sweep.sh`로 약 1,100런을 돌렸습니다. 1·2단계는 seed 0–9이고, 각 설정의 순위는 검증 Recall@20의 seed 평균입니다. **시험 셋 값은 고르는 데 쓰지 않았습니다.** 설정 103개의 표는 [tables/hp_sweep.csv](tables/hp_sweep.csv)에 있습니다.
  1. 1단계: 이전 기본값에서 하나씩만 바꿈. L2 7개(0–1e-3), hidden 크기 8개(32–200), 배치 크기 5개(8–100), GNN step 1–3, hybrid
  2. 2-1단계: 배치 크기 48·64·100·128 × 학습률 0.007–0.03 (20개)
  3. 2-2단계: 2-1단계 1등(배치 64, lr 0.015)에서 hidden 크기 6개(64–200) × L2 7개(1e-5–1e-1) (42개)
  4. 2-3단계: 2-2단계 1등(hidden 80, L2 0.01)에서 다시 배치 크기 × 학습률 (20개)
  5. 3단계: 전체 상위 5개를 seed 10–19로 더 돌려, seed 0–19 검증 평균이 가장 높은 설정을 고름
- 1단계(하나씩 바꿈)의 주요 결과입니다. 검증 값으로 골랐고, 시험 값은 참고로만 적었습니다.

| 바꾼 값 (나머지는 이전 기본값) | 검증 Recall@20 (seed 평균) | 검증 Recall@20이 가장 낮은 seed | 시험 Recall@20 평균 ± 표준편차 (참고) |
|---|---|---|---|
| 없음 (이전 기본값) | 61.33 | 34.18 | 63.33 ± 8.98 |
| L2 1e-3 | 62.15 | 35.44 | 65.43 ± 7.60 |
| 배치 64 | 61.27 | 55.70 | 63.77 ± 0.93 |
| 배치 100 | 60.25 | 54.43 | 62.98 ± 1.19 |
| 배치 8, 32 | 61.01, 60.32 | 38.61, 32.28 | 63.31 ± 8.84, 62.67 ± 8.92 |
| hidden 160 | 64.18 | 59.49 | 66.11 ± 2.47 |
| hidden 128, 200 | 59.11, 60.06 | 36.71, 35.44 | 60.33 ± 12.96, 63.40 ± 9.63 |
| hidden 32 | 54.56 | 31.01 | 55.43 ± 15.83 |
| GNN step 2, 3 | 53.61, 50.44 | 29.75, 32.28 | 55.16 ± 14.82, 50.49 ± 14.93 |
| hybrid | 55.06 | 47.47 | 56.87 ± 1.69 |

- 2단계에서 배치 64, lr 0.015, hidden 80일 때 L2에 따른 검증 Recall@20(seed 0–9 평균)은 1e-5 62.53, 1e-4 63.35, 1e-3 63.16, 3e-3 64.37, **1e-2 65.44**, 3e-2 59.75, 1e-1 21.65였습니다. L2 0.01에서 hidden 크기는 64–200 사이에서 64.87–65.44로 차이가 작았습니다.
- 3단계 상위 5개의 검증 Recall@20(seed 0–9 → seed 0–19 평균): 배치 100·lr 0.03·hidden 80 65.70 → 64.62, **배치 64·lr 0.015·hidden 80 65.44 → 64.78**, hidden 100 65.25 → 64.34, hidden 64 65.13 → 62.37, hidden 128 65.06 → 64.43(뒤 셋은 배치 64·lr 0.015, 모두 L2 0.01). seed 0–19 평균이 가장 높은 둘째 설정을 골랐습니다. 상위 설정끼리의 차이는 1점 안쪽이라, 무엇을 고르는지보다 L2와 배치 크기를 바꾼 효과가 훨씬 큽니다.
- **가장 큰 원인은 L2였습니다.** 학습 세션 1,419개, POI 380개의 작은 데이터에 노트북의 L2 1e-5는 너무 약했습니다. 이전 기본값에서 낮게 나온 런(seed 9 등)은 학습 손실이 0.8까지 내려가는데 검증 성능은 오르지 않는, 학습 데이터를 외워 버린 경우였고, L2 0.01이 이를 막습니다. 3e-2부터는 너무 강해 나빠지고, 1e-1에서는 가장 자주 나온 POI를 추천하는 수준(Recall@20 20 안팎)으로 떨어집니다.
- **배치 크기도 seed 편차를 줄입니다.** L2 1e-5에서도 배치 64·100에서는 낮은 seed가 없었습니다(시험 Recall@20 표준편차 0.93, 1.19). 배치가 커지면 epoch당 학습 횟수가 줄어서 학습률은 0.015로 두 배쯤이 좋았습니다.
- hidden 160은 1단계에서 좋았지만 128과 200은 그렇지 않아, seed 10개로는 운이 섞인 결과로 보입니다(L2 0.01에서는 hidden 64–200의 차이가 작음). GNN step을 늘리거나 hybrid를 켜면 나빠져서 노트북의 값(step 1, nonhybrid)을 그대로 둡니다.
- **탐색에 쓰지 않은 seed 20–29로 확인**했습니다. 시험 Recall@20 / MRR@20이 새 기본값 67.63 ± 1.01 / 25.82 ± 1.25(가장 낮은 seed 66.15), 이전 기본값 63.05 ± 9.37 / 24.25 ± 2.49(가장 낮은 seed 37.16)였습니다. 새 기본값은 seed 0–29 서른 개 모두 시험 Recall@20이 64.98 이상이었습니다.
- L2 0.01에서는 고른 epoch가 평균 10 안팎(seed 0–29 중 최대 19)으로 늦어졌지만, epoch 상한 30에 걸린 런은 없었습니다(가장 긴 런 29 epoch, patience 10).

### 결과표

`bash experiments.sh`로 CPU에서 돌린 결과(`--cpu`)입니다. 값은 시험 셋의 Recall@20 / MRR@20입니다. 오른쪽 두 열은 노트북의 학습 설정(batch 16, lr 0.001에서 3 epoch마다 0.1배, L2 1e-5)입니다.

| seed | 기본값 (검증 셋으로 epoch 선택) | 학습률만 튜닝한 이전 기본값 (batch 16, lr 0.007, L2 1e-5) | 노트북 설정, 검증 셋으로 epoch 선택 | 노트북 방식 (노트북 설정, `--valid_portion 0`) |
|---|---|---|---|---|
| 0 | 70.43 / 27.01 | 68.48 / 25.99 | 52.33 / 18.48 | 55.45 / 19.62 |
| 1 | 67.32 / 26.88 | 66.34 / 24.92 | 50.39 / 19.02 | 55.06 / 20.29 |
| 2 | 69.07 / 27.73 | 65.95 / 27.23 | 51.36 / 18.53 | 54.67 / 19.24 |
| 3 | 68.48 / 26.00 | 61.48 / 23.39 | 51.56 / 19.56 | 54.86 / 21.26 |
| 4 | 65.95 / 26.32 | 66.73 / 25.45 | 22.37 / 5.89 (정체) | 55.64 / 21.39 |
| 5 | 68.87 / 27.38 | 65.76 / 25.32 | 48.05 / 16.95 | 50.97 / 19.02 |
| 6 | 67.51 / 25.62 | 65.56 / 27.03 | 21.79 / 6.29 (정체) | 53.11 / 20.00 |
| 7 | 67.12 / 25.65 | 68.09 / 26.72 | 51.56 / 19.95 | 57.98 / 22.39 |
| 8 | 68.87 / 25.60 | 66.54 / 26.30 | 47.86 / 18.20 | 51.95 / 20.08 |
| 9 | 67.51 / 26.97 | 38.33 / 17.03 (낮음) | 21.21 / 4.96 (정체) | 52.33 / 20.62 |
| 평균 ± 표준편차 | 68.11 ± 1.27 / 26.52 ± 0.78 | 63.33 ± 8.98 / 24.94 ± 3.00 | 41.85 ± 13.92 / 14.78 ± 6.32 | 54.20 ± 2.09 / 20.39 ± 1.05 |
| 중앙값 | 68.00 / 26.60 | 66.15 / 25.72 | 49.22 / 18.34 | 54.77 / 20.18 |

- **지금 기본값은 Recall@20 평균 68.11, 표준편차 1.27입니다.** 학습률만 튜닝한 이전 기본값(63.33 ± 8.98)보다 평균이 4.8점 높고, seed 사이 편차는 7분의 1로 줄었습니다. 노트북 설정(41.85 ± 13.92)보다는 26점 높습니다.
- **노트북 설정에서 "정체"한 런**은 lr 0.001로 학습하는 것이 처음 두 epoch뿐이라, 손실이 거의 줄지 않은 채 학습률이 작아져 버린 경우입니다. Recall@20 21–22는 학습 셋에서 가장 자주 나온 POI 20개를 늘 추천하는 것(시험 Recall@20 20.23)과 비슷합니다. `training.csv`의 `train_loss`가 epoch 3 이후에도 5.2보다 크게 머무는 것으로 알아볼 수 있습니다. 학습률을 키워 이 문제를 고쳤습니다([학습률 설정](#학습률-설정)).
- **이전 기본값의 seed 9(38.33)는 다른 문제였습니다.** 학습 손실은 0.8까지 잘 내려가지만 검증·시험 성능이 오르지 않는, 학습 데이터를 외워 버린 런입니다(탐색에 쓰지 않은 seed 10–19 중 10, 19, seed 20–29 중 21도 이랬습니다). 학습률만으로는 없애지 못했고, L2를 0.01로 키우고 배치를 64로 늘려 없앴습니다([하이퍼파라미터 설정](#하이퍼파라미터-설정)).
- **같은 노트북 설정에서 두 평가 방식의 차이(오른쪽 두 열, Recall@20 41.85 대 54.20)는 대부분 검증 셋 쪽에서만 정체한 seed 3개 때문입니다.** 정체한 seed를 빼면 차이는 4점쯤(50.44 대 54.42)이고, 이는 주로 학습 데이터 양에서 오는 것으로 보입니다. 검증 셋을 쓰면 10%를 떼어 1,419개 세션으로, 노트북 방식은 1,577개 전부로 학습합니다. 시험 셋으로 epoch를 고른 효과는 작습니다. 노트북 방식에서 가장 좋은 값과 마지막 epoch 값의 차이가 seed 10개 모두 Recall@20 0.2점, MRR@20 0.12점 이하였습니다(학습률이 빨리 작아져 뒤쪽 epoch에서는 값이 거의 바뀌지 않음).
- 설정을 비교할 때는 seed를 여러 개 돌려 평균과 함께 중앙값과 seed별 값을 봅니다(`summary.csv`). 낮은 seed 하나가 평균을 크게 끌어내릴 수 있습니다.
- 표의 값은 x86 CPU에서 requirements.txt 주석의 버전(Python 3.13, torch 2.15.0, numpy 2.5.5)으로 `--cpu`를 붙여 돌린 결과입니다. 같은 CPU에서는 torch 스레드 수를 바꿔도 값이 같았습니다(`lr_sweep.sh`, `hp_sweep.sh`는 런마다 스레드 1개). GPU나 다른 버전·CPU에서는 부동소수점 연산 결과가 조금 달라질 수 있고, 그 때문에 고르는 epoch가 바뀌면 값이 표와 달라질 수 있습니다.

## 참고문헌

- Wu, Shu, et al. "Session-based recommendation with graph neural networks." Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 33. No. 01. 2019.
- Hidasi, Balázs, et al. "Session-based recommendations with recurrent neural networks." ICLR 2016. (GRU4Rec, Item-KNN)
- Rendle, Steffen, et al. "BPR: Bayesian personalized ranking from implicit feedback." UAI 2009. (BPR-MF)
- 원 코드: [CRIPAC-DIG/SR-GNN pytorch_code](https://github.com/CRIPAC-DIG/SR-GNN/tree/e21cfa431f74c25ae6e4ae9261deefe11d1cb488/pytorch_code)
