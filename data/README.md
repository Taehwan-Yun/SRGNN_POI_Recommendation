# 데이터

[AI Hub 데이터셋 71776](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71776)의 방문지 순서를 세션 추천 형식으로 전처리한 파일입니다. 세 파일 모두 Python `pickle`입니다(예전 이름은 `.txt`였지만 텍스트 파일이 아닙니다).

| 파일 | 내용 | 크기 |
|---|---|---|
| `train.pkl` | `(sessions, targets)` 튜플. `sessions[i]`는 지금까지 방문한 POI id 목록, `targets[i]`는 다음 방문 POI id | 1,577개 |
| `test.pkl` | `train.pkl`과 같은 형식 | 514개 |
| `all_train_seq.pkl` | 자르기 전의 학습용 방문 순서 전체(POI id 목록의 리스트). 학습에는 쓰지 않습니다 | 886개 |

- POI id는 1부터 시작하고 0은 패딩입니다. 학습·시험 데이터에 나오는 POI는 380개(id 1–380)이며, 모델의 아이템 수는 코드가 데이터에서 계산합니다(`data/dataset.py` `count_nodes`).
- 세션(다음 방문을 뺀 앞부분) 길이는 학습·시험을 합쳐 평균 1.8, 최대 9입니다(학습만 보면 평균 1.75, 최대 8). 세션의 절반 남짓(학습 886개, 시험 273개로 전체의 55%)은 길이가 1이라 세션 그래프에 간선이 없습니다. 학습 세션은 SR-GNN 원 코드처럼 한 방문 순서를 앞에서부터 잘라 만든 (앞부분, 다음 방문) 쌍입니다.
- 읽는 법:

```python
import pickle
sessions, targets = pickle.load(open("data/train.pkl", "rb"))
```
