# SRGNN POI Recommendation — 세션 그래프 신경망 기반 다음 방문 장소 추천

사용자가 지금까지 방문한 장소(POI, Point of Interest) 순서를 하나의 세션 그래프로 보고, 다음에 방문할 장소를 추천하는 SR-GNN(Wu et al., AAAI 2019) 실험 코드입니다. 하나은행 앱 MAU를 늘리기 위한 생활 밀착형 디지털 서비스 개발 프로젝트(DigitalHana)에서, 모임 관리 서비스에 붙일 장소 추천 기능으로 만들었습니다.

![SR-GNN 기반 POI 추천 모델](https://github.com/user-attachments/assets/d9f654bb-c63e-4d2d-81bc-2c0bc426bdc3)

- 데이터 설명: [data/README.md](data/README.md)

## 목차

1. [환경 설치](#환경-설치)
2. [디렉토리 구조](#디렉토리-구조)
3. [실행 방법](#실행-방법)
4. [평가 방식과 결과](#평가-방식과-결과)
5. [참고문헌](#참고문헌)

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
├── experiments.sh          README 결과표(20런)를 다시 만드는 스크립트
├── config/                 config.yaml(학습 설정), models/SRGNN.yaml(모델 크기)
├── data/                   dataset.py(데이터 읽기·검증 분할·세션 그래프), train.pkl, test.pkl, all_train_seq.pkl
├── models/                 srgnn.py(SR-GNN 모델)
├── exp/                    exp_recommendation.py(학습·검증·시험 루프)
├── utils/                  인자 정의(args.py), 설정 읽기(setup.py), 지표(metrics.py), 결과 파일·seed 요약(results.py)
└── results/                실행 결과(git에 올리지 않음)
```

## 실행 방법

저장소 루트에서 실행합니다.

```bash
python -B run.py [인자 ...]
```

- 모든 인자와 설명: `python -B run.py --help`, 자주 쓰는 인자는 아래 [인자 설명](#인자-설명)에 있습니다.
- 값의 우선순위는 **명령줄 인자 > 모델 설정(`config/models/SRGNN.yaml`) > 기본 설정(`config/config.yaml`) > 코드 기본값(`utils/args.py`)** 순입니다. 두 설정 파일에는 코드 기본값과 같은 값이 들어 있고, 학습·모델 설정은 원래 노트북의 값(batch 16, hidden 80, epoch 30, lr 0.001에서 시작해 epoch 3, 6, 9, …마다 0.1배, L2 1e-5, patience 10, nonhybrid)입니다. 그래서 설정 파일이 있든 없든(`--config none`) 결과가 같고, 설정 파일은 모든 실행에 쓸 값을 한곳에서 바꿀 때 고칩니다.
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

# 2) README 결과표 다시 만들기(seed 0–9 × 평가 방식 2개, CPU에서 5분 안팎)
bash experiments.sh
# → results/main/valid/summary.csv, results/main/notebook_protocol/summary.csv
#   중간에 멈췄으면 같은 명령으로 이어서 돌립니다. 끝난 런은 'metrics.json exists' 메시지만 내고 건너뜁니다.
#   처음부터 다시: OUT=results/main2 bash experiments.sh, seed 일부만: SEEDS="0 1 2" bash experiments.sh

# 3) 설정 하나를 seed 여러 개로(결과는 results/hybrid/summary.csv에 모임)
for s in 0 1 2 3 4; do python -B run.py --hybrid --seed $s --exp_name hybrid; done

# 4) 원래 노트북과 같은 평가 방식(검증 셋 없음, 아래 설명 참고)
python -B run.py --valid_portion 0 --exp_name notebook_protocol

# 5) 빠른 동작 확인(2 epoch, 배치 5개)
python -B run.py --epochs 2 --max_batches 5 --output_dir /tmp/srgnn_smoke
```

### 인자 설명

| 인자 | 설명 | 기본값 |
|---|---|---|
| `--valid_portion` | 검증용으로 떼는 학습 세션 비율(0과 1 사이). `0`이면 노트북 방식 | 0.1 |
| `--select_metric` | epoch를 고르는 지표(`recall` 또는 `mrr`) | recall |
| `--seed` | 초기 가중치·배치 순서·검증 분할의 seed | 0 |
| `--epochs`, `--patience` | 최대 epoch 수, 나아지지 않으면 멈출 때까지의 epoch 수 | 30, 10 |
| `--lr`, `--lr_dc`, `--lr_dc_step`, `--l2` | 학습률, 감쇠 배율, 감쇠 간격(epoch), L2 가중치 감쇠 | 0.001, 0.1, 3, 1e-5 |
| `--batch_size` | 배치 크기 | 16 |
| `--hidden_size`, `--step` | 임베딩 크기, GNN 메시지 전달 횟수 | 80, 1 |
| `--hybrid` | 논문의 hybrid 세션 임베딩(attention 요약에 마지막 위치의 벡터를 이어 붙임). 없으면 nonhybrid(attention 요약만) | nonhybrid |
| `--topk` | Recall@K, MRR@K의 K | 20 |
| `--output_dir`, `--exp_name` | 결과 폴더 `<output_dir>/<exp_name>/` | results, basic |
| `--cpu`, `--gpu N` | CPU로만 실행, N번 GPU로 실행(없으면 GPU가 있을 때 GPU) | |
| `--max_batches N` | 빠른 동작 확인용: epoch마다 배치 N개만 사용 | |
| `--config` | 설정 파일(`none`이면 코드 기본값만) | config/config.yaml |

## 평가 방식과 결과

지표는 Recall@20(정답 POI가 상위 20개 안에 든 비율)과 MRR@20(정답 순위의 역수 평균, 20위 밖은 0)이며 백분율로 적습니다.

- **기본값(검증 셋으로 epoch 선택)**: 학습 세션의 10%(158개)를 검증 셋으로 떼어 그 Recall@20으로 epoch를 고르고(같은 값이면 앞 epoch), 시험 셋(514개)은 그 epoch의 가중치로 한 번만 평가합니다.
- **노트북 방식(`--valid_portion 0`)**: 정리 전 노트북(`code/main.ipynb`)처럼 검증 셋 없이 매 epoch 시험 셋을 평가하고, 지표마다 가장 좋았던 epoch의 값을 보고합니다. 시험 셋으로 epoch를 고르므로 원칙적으로 낙관적인 값입니다. 노트북은 지금 git 기록에만 있습니다([0f1dda0의 code/main.ipynb](https://github.com/Taehwan-Yun/SRGNN_POI_Recommendation/blob/0f1dda0/code/main.ipynb), 또는 `git show 0f1dda0:code/main.ipynb > main.ipynb`). 노트북에 저장된 결과는 Recall@20 55.45, MRR@20 21.06입니다(epoch 번호는 노트북 출력에서 0부터 세어 각각 29와 11, 이 저장소처럼 1부터 세면 30과 12이며, 동점이면 뒤 epoch를 적었습니다). 노트북은 seed를 고정하지 않아 이 값을 그대로 다시 낼 수는 없습니다. 아래 표에서 seed 0의 Recall@20이 55.45로 같은 것은 우연입니다(MRR@20은 다름).

`bash experiments.sh`로 CPU에서 돌린 결과(`--cpu`)입니다. 값은 시험 셋의 Recall@20 / MRR@20입니다.

| seed | 검증 셋으로 epoch 선택 (기본값) | 노트북 방식 (`--valid_portion 0`) |
|---|---|---|
| 0 | 52.33 / 18.48 | 55.45 / 19.62 |
| 1 | 50.39 / 19.02 | 55.06 / 20.29 |
| 2 | 51.36 / 18.53 | 54.67 / 19.24 |
| 3 | 51.56 / 19.56 | 54.86 / 21.26 |
| 4 | 22.37 / 5.89 (정체) | 55.64 / 21.39 |
| 5 | 48.05 / 16.95 | 50.97 / 19.02 |
| 6 | 21.79 / 6.29 (정체) | 53.11 / 20.00 |
| 7 | 51.56 / 19.95 | 57.98 / 22.39 |
| 8 | 47.86 / 18.20 | 51.95 / 20.08 |
| 9 | 21.21 / 4.96 (정체) | 52.33 / 20.62 |
| 평균 ± 표준편차 | 41.85 ± 13.92 / 14.78 ± 6.32 | 54.20 ± 2.09 / 20.39 ± 1.05 |
| 중앙값 | 49.22 / 18.34 | 54.77 / 20.18 |
| 정체한 seed(4, 6, 9)를 두 열에서 모두 뺀 평균 | 50.44 / 18.67 | 54.42 / 20.27 |

- **학습이 초반에 정체하는 seed가 있습니다(표의 "정체").** 노트북의 학습률 스케줄에서는 lr 0.001로 학습하는 것이 처음 두 epoch(배치 178개, 노트북 방식은 198개)뿐이고, epoch 3부터 3 epoch마다 0.1배로 줄어듭니다(epoch 9부터는 1e-6 이하). 그래서 seed(초기 가중치, 배치 순서, 검증 분할)에 따라 손실이 거의 줄지 않은 채 학습률이 작아져, Recall@20이 20% 근처, MRR@20이 5% 근처에 머무는 실행이 생깁니다. 초기 가중치만으로 정해지지는 않아서, seed 4, 6, 9는 노트북 방식에서도 같은 초기 가중치로 시작하지만 그쪽에서는 정체하지 않았습니다. 이런 실행은 `training.csv`의 `train_loss`가 epoch 3 이후에도 5.2보다 크게 머물러(정상 실행은 4.5 아래) 알아볼 수 있습니다. 이런 seed가 섞이면 평균이 크게 내려가므로, 성능을 비교할 때는 seed를 여러 개 돌려 평균과 함께 중앙값과 seed별 값을 봅니다(`summary.csv`).
- **두 평가 방식의 평균 차이(Recall@20 41.85 대 54.20)는 대부분 기본값 쪽에서만 정체한 seed 3개 때문입니다.** 정체한 seed를 빼면 차이는 4점쯤(50.44 대 54.42)이고, 이는 주로 학습 데이터 양에서 오는 것으로 보입니다. 기본값은 검증용 10%를 떼어 1,419개 세션으로, 노트북 방식은 1,577개 전부로 학습합니다. 시험 셋으로 epoch를 고른 효과는 작습니다. 노트북 방식에서 가장 좋은 값과 마지막 epoch 값의 차이가 seed 10개 모두 Recall@20 0.2점, MRR@20 0.12점 이하였습니다(학습률이 빨리 작아져 뒤쪽 epoch에서는 값이 거의 바뀌지 않음). 그러니 두 열끼리 비교하지 말고 같은 방식 안에서 비교합니다.
- 표의 값은 x86 CPU에서 requirements.txt 주석의 버전(Python 3.13, torch 2.15.0, numpy 2.5.5)으로 `--cpu`를 붙여 돌린 결과입니다. GPU나 다른 버전·CPU에서는 부동소수점 연산 결과가 조금 달라질 수 있고, 그 때문에 고르는 epoch가 바뀌면 값이 표와 달라질 수 있습니다.

## 참고문헌

- Wu, Shu, et al. "Session-based recommendation with graph neural networks." Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 33. No. 01. 2019.
- 원 코드: [CRIPAC-DIG/SR-GNN pytorch_code](https://github.com/CRIPAC-DIG/SR-GNN/tree/e21cfa431f74c25ae6e4ae9261deefe11d1cb488/pytorch_code)
