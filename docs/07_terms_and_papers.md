# 용어, 복습, 논문

핵심 개념을 한 줄 뜻과 이 데이터의 숫자로 훑어보고, 복습 질문으로 확인하고, 각 방법이 처음 나온 논문을 찾을 수 있다.

[← 이전: 코드 흐름과 명세 대조](06_code_and_spec.md) · [README](../README.md) · [다음: 추가 수행 AutoML →](08_automl.md)

## 목차

- [핵심 개념](#핵심-개념)
- [복습: 핵심 질문과 짧은 답](#복습-핵심-질문과-짧은-답)
- [관련 논문](#관련-논문)
- [참고 자료](#참고-자료)
  - [연습용 공개 신용 데이터](#연습용-공개-신용-데이터)

## 핵심 개념

이 과제에 나오는 개념을 한 줄 뜻과 이 데이터의 실제 숫자로 정리했다. 자세한 풀이는 오른쪽 링크에 있다. 원래 아이디어가 처음 나온 논문은 각 방법을 설명한 절에 붙어 있고, 목록은 [관련 논문 (색인)](#관련-논문)에 있다.

| 개념 | 한 줄 뜻 | 이 과제의 숫자 | 자세히 |
|---|---|---|---|
| 지도 학습 | 문제(고객 정보)와 정답(점수, 연체 여부)을 함께 보여 주고 관계를 배우게 한다 | 고객 10,000명, 입력 6개 | [지도 학습](00_basics.md#지도-학습과-두-가지-문제-회귀-분류) |
| 회귀 vs 분류 | 숫자를 맞히면 회귀, 범주를 맞히면 분류 | 신용 점수(0\~1000) vs 연체 여부(0/1) | [지도 학습](00_basics.md#지도-학습과-두-가지-문제-회귀-분류) |
| 학습/테스트 분할 | 공부용과 마지막 시험용을 나눈다. 시험지는 끝까지 보지 않는다 | Train 8,000명, Test 2,000명 (층화, seed 42) | [분할과 교차검증](00_basics.md#traintest-분할과-교차검증) |
| 교차 검증 (k-fold) | Train을 k조각으로 나눠 돌아가며 1조각으로 쪽지시험 | 5-fold: 6,400명으로 학습, 1,600명으로 검증 × 5번 | [분할과 교차검증](00_basics.md#traintest-분할과-교차검증) |
| 데이터 누수 | 시험 문제나 정답이 공부에 섞여 들어가는 것 | `credit_score`를 분류 입력에서 뺐다 | [전처리와 누수](00_basics.md#전처리-파이프라인과-데이터-누수) |
| 결측치 대치, 스케일링, 원-핫 | 빈칸 채우기, 눈금 맞추기, 범주를 0/1 칸으로 | 연체 2회 → (2 − 0.506) ÷ 0.717 ≈ +2.08 | [전처리와 누수](00_basics.md#전처리-파이프라인과-데이터-누수) |
| Pipeline, ColumnTransformer | 전처리와 모델을 한 덩어리로 묶어 fit은 학습 부분에서만 하게 한다 | fold마다 fit(6,400행), transform(1,600행) | [전처리와 누수](00_basics.md#전처리-파이프라인과-데이터-누수) |
| 선형 회귀 (최소제곱) | 오차 제곱의 합이 가장 작은 직선(평면)을 고른다 | Ridge RMSE 30.13 ≈ 노이즈 30 | [최소제곱](01_models.md#숫자로-따라가기-최소제곱) |
| Ridge, Lasso (규제) | 계수를 크게 쓰면 벌점. Ridge는 골고루 줄이고 Lasso는 0으로 만든다 | Lasso α = 1에서 계수 3개가 정확히 0 | [규제](01_models.md#숫자로-따라가기-규제가-계수를-줄이는-방식) |
| RMSE, MAE, R² | 평균 몇 점 틀리나, 큰 실수에 벌점, 평균으로 찍는 것보다 얼마나 나은가 | RMSE 30.13, MAE 23.93, R² 0.861 | [회귀 지표](02_results.md#회귀-지표-읽는-법) |
| 로지스틱 회귀 | 가중합 z를 시그모이드에 넣어 0\~1 확률로 바꾼다 | 고객 3220: z 1.99 → P 0.880 | [가중합과 확률](01_models.md#숫자로-따라가기-가중합을-확률로) |
| 혼동 행렬, Precision, Recall, F1 | 맞힌 것과 틀린 것을 네 칸으로 세고, 그 칸으로 비율을 만든다 | 최종 모델 Recall 0.8875, Precision 0.4852, F1 0.6274 | [분류 지표](02_results.md#분류-지표-읽는-법) |
| ROC, AUC | 임계값을 바꿔 가며 그린 곡선의 넓이 = 연체자를 정상보다 위험하게 볼 확률 | 최종 모델 Test AUC 0.9505 | [ROC와 AUC](02_results.md#roc-곡선과-auc) |
| 불균형 데이터 (class_weight, SMOTE) | 적은 쪽을 무겁게 세거나, 적은 쪽 가짜 예를 만들어 수를 맞춘다 | 연체 가중치 4.16, 정상 0.57 | [불균형 처리](02_results.md#불균형-처리-방법-두-가지-숫자-예시) |
| 결정 트리 (불순도) | 섞인 정도(지니 불순도)가 가장 많이 줄어드는 질문으로 나눈다 | 첫 질문: 연 소득 ≤ 4,310.5 | [지니 불순도](01_models.md#숫자로-따라가기-지니-불순도) |
| 배깅, Random Forest | 데이터를 다르게 뽑아 키운 트리 여러 그루의 평균 | 300그루 평균 0.893 (고객 3220) | [부트스트랩](01_models.md#숫자로-따라가기-편향-분산-부트스트랩) |
| 부스팅, HistGradientBoosting | 앞 트리가 틀린 만큼을 다음 트리가 조금씩 고친다 | 트리 1개 0.537 → 100개 0.871 | [부스팅](01_models.md#숫자로-따라가기-남은-오차를-조금씩-고치기) |
| 편향과 분산 | 너무 단순해서 생기는 오차와, 데이터에 따라 흔들려서 생기는 오차 | 깊이 제한 없는 트리 CV AUC 0.74 → 포레스트 0.94 | [편향과 분산](01_models.md#숫자로-따라가기-편향-분산-부트스트랩) |
| 하이퍼파라미터 탐색 | 사람이 정하는 설정(깊이, C 등) 후보를 교차 검증으로 채점해 고른다 | RF 60조합 × 5 fold | [GridSearchCV](02_results.md#gridsearchcv와-두-가지-중요도) |
| 임계값과 비용 | 확률을 판정으로 바꾸는 기준. 틀림의 비용이 다르면 기준도 옮긴다 | 비용 5:1 → 임계값 0.52 | [임계값 고르기](03_policy.md#숫자-예시-비용으로-임계값-고르기) |
| 학습 곡선 | 학습 데이터를 늘리며 학습 점수와 검증 점수를 비교한다 | 두 곡선이 붙어 있음 → 데이터를 더 모아도 거의 안 오른다 | [학습 곡선](03_policy.md#보너스-3-learning-curve-분석) |

## 복습: 핵심 질문과 짧은 답

| 질문 | 짧은 답 |
|---|---|
| 전처리→학습→평가를 어떻게 나눴나? | `src/common/data.py`(읽기·분할) → `src/common/preprocess.py`(전처리 Pipeline) → `src/run_*.py`(모델별 학습·평가). 회귀와 분류가 같은 분할, 같은 전처리 함수를 쓰고 맨 끝 모델만 다르다 |
| fit은 어디서? | `make_pipeline(...).fit(X_train, y_train)`과 GridSearchCV 안. Test에는 `predict`/`predict_proba`만 부른다 |
| 왜 Accuracy가 아니라 F1과 AUC인가? | 모두 정상이라고 찍어도 Accuracy 0.88이지만 Recall 0, F1 0, AUC 0.5다 |
| L1과 L2의 차이를 어떻게 확인했나? | Lasso는 α = 1에서 생성 공식에 없는 세 변수의 계수가 정확히 0. Ridge는 α = 1,000,000에서도 0이 아니다 |
| 앙상블이 분산을 줄이는 것을 어떻게 확인했나? | 깊이 제한 없는 트리 1그루 CV AUC 0.74 → 포레스트 0.94. 같은 Train AUC 1.0에서 검증 점수만 크게 올랐다 |
| 왜 SMOTE/class_weight를 Test에 안 쓰나? | Test는 실제 고객 분포(연체 12%)를 흉내 내야 하고, 가짜 점이 검증에 섞이면 점수가 부풀려진다 |
| 성능과 속도 중 무엇이 먼저인가? | 대출 심사는 한 건에 몇 ms면 충분하다. 성능(특히 미탐 감소)을 먼저 보되, 성능이 비슷하면 빠르고 설명하기 쉬운 모델을 고른다 |
| 오탐과 미탐 중 무엇이 더 심각한가? | 보통 미탐(돈을 떼임)이 더 비싸다. 그래서 임계값을 비용 기준으로 정하고, 애매한 구간은 보류로 사람이 본다 |

## 관련 논문

이 과제에서 쓴 방법이 처음 제안된 논문의 목록이다. 핵심 문장과 풀이는 오른쪽 끝 열의 링크, 즉 그 방법을 처음 설명하는 절 바로 뒤에 있다. 인용문은 원문 PDF에서 직접 확인한 문장만 짧게 옮겼다. 원문을 직접 확인하지 못한 논문은 인용 없이 요약만 적었다. 이 방법들이 신용 평가의 긴 흐름에서 어디쯤인지는 [신용 평가와 표 데이터 분류의 계보](05_lineage.md#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)에 있다.

| 방법 | 코드 위치 | 원 논문 | 원문 확인 | 발췌가 있는 곳 |
|---|---|---|---|---|
| Ridge 회귀 | `Ridge` ([src/steps/run_regression.py](../src/steps/run_regression.py)), 로지스틱 회귀의 L2 벌점(C) | Hoerl & Kennard 1970 | 확인 (초록, 0절) | [모델 구조 2](01_models.md#ridge-회귀-1970) |
| Lasso | `Lasso` ([src/steps/run_regression.py](../src/steps/run_regression.py)) | Tibshirani 1996 | 확인 | [모델 구조 2](01_models.md#lasso-1996) |
| 로지스틱 회귀 | `LogisticRegression` ([src/steps/run_classification.py](../src/steps/run_classification.py)) | Cox 1958 | 못 함 (요약만) | [모델 구조 2](01_models.md#로지스틱-회귀-1958) |
| 결정 트리 | `DecisionTreeClassifier` | Breiman 외 1984 (CART, 책) | 못 함 (요약만) | [모델 구조 3](01_models.md#결정-트리-cart-1984) |
| 배깅 | Random Forest 안의 복원 추출 | Breiman 1996 | 확인 | [모델 구조 4](01_models.md#배깅-1996) |
| Random Forest | `RandomForestClassifier` | Breiman 2001 | 확인 | [모델 구조 4](01_models.md#random-forest-2001) |
| 그래디언트 부스팅 | `HistGradientBoostingClassifier`, `GradientBoostingClassifier`([src/experiments/compare_frameworks.py](../src/experiments/compare_frameworks.py)) | Friedman 2001 | 확인 (초록, 4.1절, 5절) | [모델 구조 5](01_models.md#그래디언트-부스팅-2001) |
| 히스토그램 분할 | `HistGradientBoostingClassifier` | Ke 외 2017 (LightGBM) | 확인 | [프레임워크 비교 4](04_frameworks.md#히스토그램-방식-부스팅-lightgbm-2017) |
| XGBoost (비교 실험만) | `xgboost.XGBClassifier` ([src/experiments/compare_frameworks.py](../src/experiments/compare_frameworks.py)) | Chen & Guestrin 2016 | 확인 | [프레임워크 비교 4](04_frameworks.md#xgboost-2016-비교-실험에서만-사용) |
| SMOTE | `imblearn.over_sampling.SMOTE` | Chawla 외 2002 | 확인 | [분류](02_results.md#smote-2002) |
| 층화 k-fold 교차 검증 | `StratifiedKFold(5)` ([src/common/data.py](../src/common/data.py)) | Kohavi 1995 | 확인 | [성능 비교 리포트](00_basics.md#교차-검증-1995) |
| ROC, AUC | `roc_auc_score`, `roc_curve` | Fawcett 2006 | 확인 | [분류](02_results.md#roc와-auc-2006) |
| 비용 기준 임계값, 다시 가중하기 | `COST_FN`, `COST_FP` ([src/steps/run_policy.py](../src/steps/run_policy.py)), `class_weight` | Elkan 2001 | 확인 | [정책](03_policy.md#비용-기준-결정-elkan-2001) |
| 순열 중요도 | `permutation_importance` ([src/steps/run_classification.py](../src/steps/run_classification.py)) | Breiman 2001, 10절 | 확인 | [특징 중요도](02_results.md#특징-중요도-순열-중요도와-불순도-중요도의-치우침) |
| 불순도 중요도(MDI)의 치우침 | `feature_importances_` | Strobl 외 2007 | 초록만 확인 (PMC 전문 페이지) | [특징 중요도](02_results.md#특징-중요도-순열-중요도와-불순도-중요도의-치우침) |
| 규칙 기반 베이스라인 | `rule_based_predict` ([src/common/baseline.py](../src/common/baseline.py)) | 특정 원 논문 없음 (실무의 전문가 규칙). 흐름은 [계보 절](05_lineage.md#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가) | - | [성능 비교 리포트](02_results.md#계보에서-본-자리-전문가-규칙) |
| 표준화, 결측 대치, 원-핫, Pipeline | `StandardScaler`, `SimpleImputer`, `OneHotEncoder`, `Pipeline` | 원 논문 없음. [scikit-learn 문서](https://scikit-learn.org/stable/modules/compose.html) | - | [모델 구조 1](01_models.md#1-전처리-원본-값--표준화-값), [Pipeline 내부](04_frameworks.md#3-pipeline이-fittransform-때-실제로-하는-일) |

## 참고 자료

- 과제 명세: Codyssey 과제 원문 (저장소에 올리지 않음)
- [scikit-learn User Guide: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn: Common pitfalls — Data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- [scikit-learn: Linear models (Ridge, Lasso)](https://scikit-learn.org/stable/modules/linear_model.html)
- [scikit-learn: Ensembles (Random Forest, HistGradientBoosting)](https://scikit-learn.org/stable/modules/ensemble.html)
- [scikit-learn: Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [imbalanced-learn: SMOTE](https://imbalanced-learn.org/stable/over_sampling.html)
- N. V. Chawla 외, [SMOTE: Synthetic Minority Over-sampling Technique](https://www.jair.org/index.php/jair/article/view/10302), JAIR 2002
- L. Breiman, [Random Forests](https://link.springer.com/article/10.1023/A:1010933404324), Machine Learning 2001
- R. Tibshirani, [Regression Shrinkage and Selection via the Lasso](https://www.jstor.org/stable/2346178), JRSS-B 1996

### 연습용 공개 신용 데이터

(과제에는 쓰지 않음, 2026-11-23 조사)
- [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (UCI, CC BY 4.0, 1,000건). 신용 평가 비교 연구 Lessmann 외 2015에 "GC 독일 신용"으로 나오는 데이터다. 그 연구에서 로지스틱 회귀의 AUC는 .784, 최고 앙상블은 .801이었다([계보 절의 숫자 표](05_lineage.md#3-숫자로-본-흐름)). 같은 표의 "GMC"가 아래 Kaggle Give Me Some Credit이다.
- [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, CC BY 4.0, 30,000건)
- Kaggle의 Give Me Some Credit, Home Credit Default Risk는 대회 규칙상 재배포나 목적 외 사용이 막혀 있다.

---

[← 이전: 코드 흐름과 명세 대조](06_code_and_spec.md) · [README](../README.md) · [다음: 추가 수행 AutoML →](08_automl.md)
