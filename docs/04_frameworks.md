# 실제 프레임워크와 비교

직접 만든 코드와 scikit-learn, XGBoost를 같은 데이터로 비교했다. 라이브러리 한 줄 안에서 실제로 무슨 일이 일어나는지 알 수 있다.

[← 이전: 정책과 보너스 과제](03_policy.md) · [README](../README.md) · [다음: 신용 평가의 계보와 후속 방법 →](05_lineage.md)

## 목차

- [비교 방법](#비교-방법)
- [1. 직접 만든 변환기 vs Scikit-learn 내장 변환기](#1-직접-만든-변환기-vs-scikit-learn-내장-변환기)
- [2. 규칙 기반 베이스라인 vs 머신러닝](#2-규칙-기반-베이스라인-vs-머신러닝)
- [3. Pipeline이 fit/transform 때 실제로 하는 일](#3-pipeline이-fittransform-때-실제로-하는-일)
- [4. Scikit-learn의 트리 앙상블 vs XGBoost](#4-scikit-learn의-트리-앙상블-vs-xgboost)
  - [히스토그램 방식 부스팅 (LightGBM, 2017)](#히스토그램-방식-부스팅-lightgbm-2017)
  - [XGBoost (2016, 비교 실험에서만 사용)](#xgboost-2016-비교-실험에서만-사용)
- [5. 딥러닝 프레임워크(PyTorch 등)와의 관계](#5-딥러닝-프레임워크pytorch-등와의-관계)

## 비교 방법

이 저장소에서 직접 만든 것과, 실제로 많이 쓰는 라이브러리를 같은 데이터로 비교했다. 출처: [logs/compare_frameworks.log](../logs/compare_frameworks.log), 코드: [src/experiments/compare_frameworks.py](../src/experiments/compare_frameworks.py)

**실행 방법**: XGBoost는 명세가 허용한 선택 라이브러리다. 핵심 파이프라인에서는 쓰지 않고 이 비교 실험에서만 쓴다. 버전(2.1.4)은 `pyproject.toml`의 선택 그룹 `compare`와 `requirements.txt`에 적었다.

```bash
uv run --extra compare python src/experiments/compare_frameworks.py
```

- `--extra compare` 없이 실행하면 XGBoost 줄만 건너뛴다. pip은 `requirements.txt`에 이미 들어 있다.
- macOS에서 XGBoost는 OpenMP(`libomp`)가 필요하다. Homebrew `libomp`가 없는 이 컴퓨터에서는 스크립트가 scikit-learn 휠에 들어 있는 `libomp`를 쓰도록 한 번 다시 실행한다(`DYLD_LIBRARY_PATH`).
- 최신 XGBoost 3.x는 이 `libomp`와 버전이 맞지 않아, 2.1.4로 고정했다.
- 기존 결과 로그와 수치는 바꾸지 않는다. 이 스크립트는 자기 로그와 `results/compare_frameworks.json`만 쓴다.

## 1. 직접 만든 변환기 vs Scikit-learn 내장 변환기

| | 직접 만든 `FinanceFeatureEngineer` | 내장 `FunctionTransformer(add_features)` |
|---|---|---|
| 출력 | 같다 (열 10개, `equals` True) | 같다 |
| 2,000행 변환 시간 | 6.75 ms | 5.94 ms |
| 하이퍼파라미터 | `add_age_group`을 `get_params`로 노출 → GridSearchCV로 켜고 끌 수 있다 | 함수 인자는 `kw_args`로 넘겨야 한다 |
| 열 이름 (`get_feature_names_out`) | 직접 정의했다 | `feature_names_out`을 따로 주지 않으면 에러(`AttributeError`) |

계산 자체는 똑같고 속도도 비슷하다(1 ms 안팎의 차이는 실행마다 바뀐다). 차이는 "Scikit-learn의 약속"(`get_params`, `fit`이 `self` 반환, 배운 값은 `_`로 끝나는 이름, `get_feature_names_out`)을 얼마나 지키느냐다. 약속을 다 지키면 Pipeline, GridSearchCV, `clone` 안에서 내장 변환기와 똑같이 쓸 수 있다.

## 2. 규칙 기반 베이스라인 vs 머신러닝

| | 규칙 기반 (`src/common/baseline.py`) | 머신러닝 |
|---|---|---|
| 기준값을 누가 정하나 | 사람이 상식으로 (예: 연 소득 < 2,500) | 데이터에서 찾는다 (예: 결정 트리의 연 소득 ≤ 4,310.5, 로지스틱 회귀 계수 −1.99) |
| 출력 | 0/1만 (확률 없음) | 0\~1 연체 확률 → 임계값을 비용에 맞게 조정 가능 |
| 틀린 규칙 | 스스로 못 고친다 (R6 과소비 규칙: 81명 거절, 1명만 맞힘) | 쓸모없는 변수는 계수·중요도가 0 근처가 된다 |
| Test 성능 | F1 0.5125, AUC 0.8419 | 로지스틱 회귀 F1 0.6274, AUC 0.9505 |
| 장점 | 설명이 쉽고, 학습 데이터가 없어도 만든다 | 변수 조합과 기준값을 자동으로 정확하게 찾는다 |

## 3. Pipeline이 fit/transform 때 실제로 하는 일

교차검증 중에 기록용 변환기(`Spy`)를 Pipeline 맨 앞에 끼워, 언제 어떤 크기의 데이터로 불리는지 기록했다.

```
fold 1: fit(6,400행), transform(6,400행), transform(1,600행)
... (5개 fold 모두 같음)
```

| 시점 | Pipeline이 하는 일 | 데이터 누수와의 관계 |
|---|---|---|
| `cross_val_score` 시작 | fold마다 `clone()`으로 새 Pipeline을 만든다 | 이전 fold에서 배운 평균·계수가 남지 않는다 |
| `pipe.fit(학습 fold 6,400행)` | 단계마다 `fit_transform`: Spy → Scaler가 평균·표준편차를 배우고 변환 → 변환된 값으로 모델 `fit` | 배우는 것은 학습 fold뿐이다 |
| `pipe.predict_proba(검증 fold 1,600행)` | 단계마다 `transform`만: 학습 fold에서 배운 평균·표준편차로 변환 → 모델 `predict_proba` | 검증 fold의 평균은 한 번도 계산하지 않는다 |
| SMOTE (imblearn Pipeline) | `fit` 때만 실행, `predict` 때는 건너뛴다 | 가짜 고객이 검증·Test에 들어가지 않는다 |

Pipeline 없이 `StandardScaler().fit(X_train 전체)` 뒤에 교차검증을 하면, 검증 fold의 평균이 Scaler에 섞여 들어간다. Pipeline은 "fit은 학습 부분에서만"을 코드 구조로 강제한다.

## 4. Scikit-learn의 트리 앙상블 vs XGBoost

같은 Train 8,000건(원본 6개 변수), CPU 스레드 1개로 쟀다. 부스팅 3종은 같은 설정(트리 100개, 깊이 2, learning_rate 0.1)이다.

| 구현 | 학습 시간 | 예측 2,000명 | Test AUC | 빈 값(NaN) 입력 |
|---|---|---|---|---|
| sklearn GradientBoosting (정확 분할) | 0.837 s | 18.7 ms | 0.9463 | 에러 (`ValueError`) |
| sklearn HistGradientBoosting (히스토그램) | 1.262 s | 44.0 ms | 0.9450 | 그대로 학습·예측 |
| XGBoost 2.1.4 (`tree_method="hist"`) | 0.049 s | 5.7 ms | 0.9453 | 그대로 학습·예측 |
| sklearn RandomForest (300그루) | 3.828 s | 61.3 ms | 0.9429 | 그대로 학습·예측 |

- **AUC는 사실상 같다**(0.945\~0.946). 데이터가 선형이고 작아서, 구현 차이가 성능 차이로 이어지지 않았다.
- **학습 속도는 XGBoost가 가장 빨랐다**(0.05초, 나머지는 0.8초 이상). 데이터가 수백만 행이면 이 차이가 분 단위가 된다.
- 시간은 이 컴퓨터가 다른 작업으로 매우 바쁠 때(부하 평균 약 58) 잰 값이다. 이번 실행에서는 HistGradientBoosting이 정확 분할 GradientBoosting보다 느리게 나왔다. 1만 건 정도에서는 히스토그램을 만드는 고정 비용과 측정 잡음이 커서 두 sklearn 부스팅의 순서는 실행마다 바뀐다. 히스토그램 방식의 이점은 데이터가 수십만 행 이상일 때 분명해진다. 그래서 "XGBoost가 몇 배 빠르다" 정도의 큰 비교만 본다.
- 이 표의 Random Forest(AUC 0.9429)는 원본 단위로 따로 학습한 비교용이다. 분류 결과의 튜닝한 Random Forest(0.9427, 전처리 Pipeline 포함)와는 별개다.

**왜 다른가**

| | sklearn GradientBoosting | sklearn HistGradientBoosting | XGBoost |
|---|---|---|---|
| 기준값 찾는 법 | 정확 분할: 값을 정렬해 가능한 모든 경계를 시험 | 히스토그램: 값을 최대 255개 구간으로 묶고 구간 경계만 시험 | `hist`(기본): 히스토그램. `exact`도 선택 가능 |
| 트리 키우는 순서 | 깊이 순서 | 잎 단위(가장 좋아지는 잎부터, `max_leaf_nodes`) | 깊이 순서(기본) |
| 빈 값 | 지원 안 함 (Imputer 필요) | 학습 때 빈 값이 갈 방향을 배운다 | 같음 (기본 방향을 배운다) |
| 불균형 처리 | `sample_weight`만 | `class_weight` | `scale_pos_weight` |
| 그 밖에 | 순수 sklearn, 느리지만 단순 | sklearn 안에서 LightGBM 방식을 구현 | 정규화 항(λ, γ), GPU·분산 학습 |

**핵심 파이프라인에서 XGBoost를 쓰지 않은 이유**(이 비교 실험에서만 썼다): 성능이 같았고, 후속 과제 A5-2가 Scikit-learn 내장 모델만 허용한다. 대신 같은 히스토그램 방식인 HistGradientBoosting을 썼다.

### 히스토그램 방식 부스팅 (LightGBM, 2017)

**이 방법은 어디서 왔나** (원 논문에서: Ke 외 2017)

G. Ke 외, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", *NeurIPS* 2017. [논문 PDF](https://papers.nips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)

> "histogram-based algorithm buckets continuous feature values into discrete bins and uses these bins to construct feature histograms during training." (2.1절)

> "It costs O(#data× #feature) for histogram building and O(#bin× #feature) for split point finding." (2.1절)

- 풀이: 값을 정렬해 모든 경계를 시험하는 대신, 값을 몇백 개 구간(bin)으로 묶고 구간 경계만 시험한다. 기준값 찾기의 비용이 "데이터 수"가 아니라 "구간 수"에 비례하게 된다.
- 이 과제와 연결: Scikit-learn의 `HistGradientBoostingClassifier`가 이 방식이다(최대 255구간). 이 저장소는 LightGBM 라이브러리는 쓰지 않고, 같은 방식의 sklearn 구현만 썼다. 1만 건에서는 속도 이점이 측정 잡음에 묻혔다(위 표).

### XGBoost (2016, 비교 실험에서만 사용)

**이 방법은 어디서 왔나** (원 논문에서: Chen & Guestrin 2016)

T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System", *KDD* 2016. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)

> "We propose a novel sparsity-aware algorithm for sparse data and weighted quantile sketch for approximate tree learning." (Abstract)

> "An example will be classified into the default direction when the feature needed for the split is missing." (그림 4 설명, 3.4절)

- 풀이: 그래디언트 부스팅(Friedman 2001)을 크게, 빠르게 돌리도록 만든 시스템이다. 빈 값이 있는 고객은 학습 때 정해 둔 "기본 방향"으로 보낸다. 값을 전부 정렬하지 않고 후보 경계 몇 개만 시험하는 근사 방법도 넣었다. 같은 논문 1절은 2015년 Kaggle 우승 풀이 29개 중 17개가 XGBoost를 썼다고 적었다.
- 이 과제와 연결: 위 표에서 XGBoost 2.1.4는 학습 0.049초로 가장 빨랐고, 빈 값(NaN)을 넣어도 그대로 학습·예측했다. 이것이 위 두 문장의 "기본 방향"과 "근사 분할"이다. Test AUC(0.9453)는 sklearn 부스팅 둘(0.9463, 0.9450)과 사실상 같았다.

## 5. 딥러닝 프레임워크(PyTorch 등)와의 관계

- 로지스틱 회귀는 **입력 6개, 출력 1개, 시그모이드를 쓰는 신경망 뉴런 하나**와 같은 식이다(z = w·x + b, P = σ(z)).
- 차이는 학습 방법이다. Scikit-learn `LogisticRegression`은 데이터 8,000건 전체를 한 번에 보고 lbfgs라는 최적화 방법으로 정답에 가까운 계수를 바로 찾는다.
- PyTorch로 만들면 손실 함수, 미니배치 반복, 학습률, 에폭을 직접 정하고, 기울기는 autograd가 계산한다. 층을 여러 개 쌓을 수 있고 GPU를 쓸 수 있다.
- 이 데이터(표 형태, 1만 건, 선형 관계)에서는 층을 쌓아도 얻을 것이 거의 없다. 로지스틱 회귀가 이미 가장 높은 AUC였다. 딥러닝은 이미지·문장처럼 사람이 변수를 정하기 어려운 데이터에서 강하다. 표 데이터에서는 지금도 트리 앙상블(XGBoost, LightGBM)과 선형 모델이 흔히 쓰인다. 같은 조건으로 다시 비교한 연구(Grinsztajn 외 2022, Shwartz-Ziv & Armon 2022)의 숫자는 [신용 평가와 표 데이터 분류의 계보](05_lineage.md#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)에 있다.

---

[← 이전: 정책과 보너스 과제](03_policy.md) · [README](../README.md) · [다음: 신용 평가의 계보와 후속 방법 →](05_lineage.md)
