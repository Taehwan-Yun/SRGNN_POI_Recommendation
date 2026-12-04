# SRGNN POI Recommendation — 세션 그래프 신경망 기반 다음 방문 장소 추천

사용자가 지금까지 방문한 장소(POI, Point of Interest) 순서를 하나의 세션 그래프로 보고, 다음에 방문할 장소를 추천하는 SR-GNN(Wu et al., AAAI 2019) 실험 코드입니다. 하나은행 앱 MAU를 늘리기 위한 디지털 서비스 공모(DigitalHana)에서, 모임 관리 서비스에 붙일 장소 추천 기능으로 만들었습니다.

![SR-GNN 기반 POI 추천 모델](https://github.com/user-attachments/assets/d9f654bb-c63e-4d2d-81bc-2c0bc426bdc3)

- 데이터 설명: [data/README.md](data/README.md)
- 원래 노트북: [old/main.ipynb](old/main.ipynb)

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
├── run.py                  실행 진입점
├── config/                 config.yaml(학습 기본값), models/SRGNN.yaml(모델 크기)
├── data/                   dataset.py(데이터 읽기·검증 분할·세션 그래프), train.pkl, test.pkl, all_train_seq.pkl
├── models/                 srgnn.py(SR-GNN 모델)
├── exp/                    exp_recommendation.py(학습·검증·시험 루프)
├── utils/                  인자 정의(args.py), 설정 읽기(setup.py), 지표(metrics.py)
├── old/                    보관함(정리 전 노트북)
└── results/                실행 결과(git에 올리지 않음)
```

## 실행 방법

저장소 루트에서 실행합니다.

```bash
python -B run.py [인자 ...]
```

- 모든 인자와 설명: `python -B run.py --help`
- 값의 우선순위는 **명령줄 인자 > 모델 설정(`config/models/SRGNN.yaml`) > 기본 설정(`config/config.yaml`) > 코드 기본값(`utils/args.py`)**입니다. 설정 파일의 값은 원래 노트북과 같습니다(batch 16, hidden 80, epoch 30, lr 0.001을 3 epoch마다 0.1배, L2 1e-5, patience 10, nonhybrid).
- 결과는 `<output_dir>/<exp_name>/<model>/run_<seed>/`에 생깁니다. 실행 폴더에는 `config.json`(쓰인 모든 인자와 데이터 크기), `training.csv`(epoch별 손실·지표), `checkpoint.pth`(고른 epoch의 가중치), `metrics.json`(최종 지표)이 생깁니다. `metrics.json`이 있는 폴더에는 다시 쓰지 않고 멈춥니다.

### 실행 예시

```bash
# 1) 기본 설정: 학습 세션의 10%를 검증용으로 떼어 epoch를 고르고, 시험 셋은 마지막에 한 번 평가
python -B run.py
# → results/basic/SRGNN/run_0/

# 2) seed 여러 개
for s in 0 1 2 3 4; do python -B run.py --seed $s --exp_name seeds; done

# 3) 원래 노트북과 같은 평가 방식(검증 셋 없음, 아래 설명 참고)
python -B run.py --valid_portion 0 --exp_name notebook_protocol

# 4) 빠른 동작 확인(1 epoch, 배치 5개)
python -B run.py --epochs 1 --max_batches 5 --output_dir /tmp/srgnn_smoke
```

## 평가 방식과 결과

지표는 Recall@20(정답 POI가 상위 20개 안에 든 비율)과 MRR@20(정답 순위의 역수 평균, 20위 밖은 0)이며 백분율로 적습니다.

원래 노트북은 검증 셋 없이 매 epoch 시험 셋을 평가하고, 지표마다 가장 좋았던 epoch의 값을 보고했습니다(저장된 결과 Recall@20 55.45는 25번째, MRR@20 21.06은 11번째 epoch). 시험 셋으로 epoch를 고르기 때문에 실제보다 좋게 나옵니다. 지금 코드의 기본값은 학습 세션의 10%를 검증 셋으로 떼어 그 Recall@20으로 epoch를 고르고, 시험 셋은 그 epoch의 가중치로 한 번만 평가합니다. `--valid_portion 0`이면 노트북 방식으로 돕니다.

CPU에서 돌린 결과(seed 0–2)입니다.

| 평가 방식 | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 검증 셋으로 epoch 선택 (기본값) | 52.33 / 18.48 | 55.06 / 20.29 | 54.67 / 19.24 |
| 노트북 방식 (`--valid_portion 0`) | 55.45 / 19.62 | 50.39 / 19.02 | 51.36 / 18.53 |

값은 Recall@20 / MRR@20입니다. 시험 세션이 514개뿐이라 seed에 따라 Recall@20이 5점 가까이 움직이므로, 성능을 비교할 때는 seed 여러 개의 평균을 씁니다.

## 참고문헌

- Wu, Shu, et al. "Session-based recommendation with graph neural networks." Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 33. No. 01. 2019.
- 원 코드: [CRIPAC-DIG/SR-GNN pytorch_code](https://github.com/CRIPAC-DIG/SR-GNN/tree/e21cfa431f74c25ae6e4ae9261deefe11d1cb488/pytorch_code)
