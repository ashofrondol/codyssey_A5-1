# 코드 흐름과 명세 대조

코드가 어떤 순서로 이어지는지, 누수를 어디서 막았는지, 저장한 모델을 어떻게 다시 쓰는지, 명세의 기준을 어떻게 지켰는지 알 수 있다.

[← 이전: 신용 평가의 계보와 후속 방법](05_lineage.md) · [README](../README.md) · [다음: 용어, 복습, 논문 →](07_terms_and_papers.md)

## 목차

- [단계별 코드와 결과](#단계별-코드와-결과)
- [전처리 → 학습 → 평가 흐름](#전처리--학습--평가-흐름)
- [저장한 모델 재사용 (A5-2 연결)](#저장한-모델-재사용-a5-2-연결)
- [명세 기준별 결과](#명세-기준별-결과)
- [할 일](#할-일)
  - [1. 데이터 생성 및 Git 환경 구성](#1-데이터-생성-및-git-환경-구성)
  - [2. 규칙 기반 베이스라인 구현](#2-규칙-기반-베이스라인-구현)
  - [3. 데이터 파이프라인](#3-데이터-파이프라인)
  - [4. 모델링 및 성능 최적화](#4-모델링-및-성능-최적화)
  - [5. 프로젝트 문서 및 관리](#5-프로젝트-문서-및-관리)
- [명세에서 확인할 점](#명세에서-확인할-점)

## 단계별 코드와 결과

| 단계 | 한 일 | 코드 | 결과 |
|---|---|---|---|
| 데이터 | 명세 코드 그대로 `finance_data.csv` 생성 (10,000건, 연체 12.01%) | [src/data_gen.py](../src/data_gen.py), [src/steps/explore_data.py](../src/steps/explore_data.py) | [로그](../logs/explore_data.log), [그림](../figures/data_overview.png) |
| 베이스라인 | if-else 규칙 6개 | [src/common/baseline.py](../src/common/baseline.py), [src/steps/run_baseline.py](../src/steps/run_baseline.py) | [로그](../logs/baseline.log) |
| 파이프라인 | `Pipeline` + `ColumnTransformer`(대치 → 스케일링 / 대치 → One-Hot), Train에서만 fit | [src/common/preprocess.py](../src/common/preprocess.py), [src/steps/check_pipeline.py](../src/steps/check_pipeline.py) | [누수 점검 로그](../logs/check_pipeline.log) |
| 회귀 | Ridge, Lasso × Alpha 0.01\~100, 계수 변화 그래프, RMSE·MAE·R² | [src/steps/run_regression.py](../src/steps/run_regression.py) | [로그](../logs/regression.log), [그림](../figures/regression_coef_path.png) |
| 분류 | 로지스틱 회귀(불균형 처리 없음/balanced/SMOTE), 결정 트리, Random Forest, HistGradientBoosting + GridSearchCV | [src/steps/run_classification.py](../src/steps/run_classification.py) | [로그](../logs/classification.log), [혼동 행렬](../figures/clf_confusion_matrix.png), [ROC](../figures/clf_roc_curve.png) |
| 정책 | 비용 기준 임계값, 승인/보류/거절 3구간 | [src/steps/run_policy.py](../src/steps/run_policy.py) | [로그](../logs/policy.log), [그림](../figures/policy_threshold.png) |
| 보너스 | 직접 만든 Transformer, `.py` 모듈화, Learning Curve | [src/common/features.py](../src/common/features.py), [src/steps/run_bonus.py](../src/steps/run_bonus.py) | [로그](../logs/bonus.log), [그림](../figures/bonus_learning_curve.png) |
| 모델 동작 | 고객 한 명으로 전처리, 가중합, 시그모이드, 트리 경로, 숲의 평균, 부스팅 단계를 따라가기 | [src/steps/explain_models.py](../src/steps/explain_models.py) | [로그](../logs/explain_models.log), [그림](../figures/explain_linear.png) |
| 모델이 배우는 과정 | 같은 고객 지도에서 모델마다 경계를 그려 가는 과정, 첫 질문 고르기 | [src/steps/visualize_models.py](../src/steps/visualize_models.py) | [페이지](model_visual.html), [그림](../figures/explain_learning_map.png) |
| 프레임워크 비교 | 직접 만든 변환기 vs 내장 변환기, Pipeline 내부 호출, sklearn vs XGBoost | [src/experiments/compare_frameworks.py](../src/experiments/compare_frameworks.py) | [로그](../logs/compare_frameworks.log) |

## 전처리 → 학습 → 평가 흐름

```
finance_data.csv
   │  src/common/data.py: load_data()  (파일은 읽기만)
   ▼
split_data()  ── 8:2 층화 분할, random_state=42 ──┐
   │ X_train(8,000), y_train                     │ X_test(2,000), y_test  ← 마지막 평가에만
   ▼                                             │
make_pipeline(model)  (src/common/preprocess.py)        │
 ┌──────────────────────────────────────────┐    │
 │ [선택] FinanceFeatureEngineer             │    │
 │ ColumnTransformer                         │    │
 │   수치형: SimpleImputer → StandardScaler  │    │
 │   범주형: SimpleImputer → OneHotEncoder   │    │
 │ [선택] SMOTE (fit 때만)                   │    │
 │ 모델: Ridge / Lasso / LR / RF / HGB ...   │    │
 └──────────────────────────────────────────┘    │
   │ GridSearchCV(cv=5).fit(X_train, y_train)    │
   │   → fold마다 Pipeline 전체를 새로 fit       │
   ▼                                             ▼
best_estimator_ ───────── predict / predict_proba(X_test) ──→ 지표, 그림, 로그
```

**데이터 누수 방지: fit을 하는 곳** — 전처리 객체(Imputer, Scaler, Encoder, SMOTE)를 따로 fit하는 코드는 없다. 모두 Pipeline 안에 있고, Pipeline의 fit은 아래에서만 부른다.
- [src/steps/run_regression.py](../src/steps/run_regression.py): `make_pipeline(model).fit(X_train, y_train)`, `GridSearchCV(...).fit(X_train, y_train)`
- [src/steps/run_classification.py](../src/steps/run_classification.py): `models[name].fit(X_train, y_train)`, `GridSearchCV(...).fit(X_train, y_train)`, `cross_val_score(..., X_train, y_train)`
- [src/steps/run_policy.py](../src/steps/run_policy.py): 임계값을 `cross_val_predict(..., X_train, y_train)`의 OOF 확률로 정한다.
- X_test에는 `predict`, `predict_proba`, `permutation_importance`(이미 학습한 모델의 평가)만 쓴다.
- [src/steps/check_pipeline.py](../src/steps/check_pipeline.py)가 숫자로 확인한다. Scaler가 배운 평균은 Train 평균과 같고(예: 나이 44.7638), 전체 평균(44.6204)과는 다르다. Imputer 값은 Train 중앙값과 같다.

**회귀와 분류의 공통/개별 설계**
- 공통: 같은 `split_data()`(같은 Train/Test 행), 같은 `build_preprocessor()`, 같은 입력 6개.
- 개별: 파이프라인 맨 끝의 모델(`Ridge`/`Lasso` vs `LogisticRegression`/`RandomForestClassifier`), CV 분할기(`KFold` vs `StratifiedKFold`), 지표(RMSE·MAE·R² vs F1·AUC), 출력 후처리(점수 0\~1000 자르기 vs 확률과 임계값).
- 두 문제는 이어져 있다. 회귀 모델이 예측한 점수가 Train 하위 15% 점수보다 낮으면 연체라고 보는 것만으로도 Test AUC 0.9501, F1 0.6733이 나왔다([logs/classification.log](../logs/classification.log)의 "참고" 행). `is_overdue`가 `credit_score`로 만들어졌기 때문이다.

## 저장한 모델 재사용 (A5-2 연결)

후속 과제 A5-2("AI가 왜 그런 결정을 했는지 설명하기")는 "Mission 23(A5-1)에서 학습한 분류 모델(Random Forest 등)"을 SHAP으로 설명하고, Scikit-learn 내장 모델만 허용한다. 그래서 XGBoost 대신 Scikit-learn의 Random Forest를 튜닝해 저장했다.

| 파일 | 내용 |
|---|---|
| [models/overdue_rf.joblib](../models/overdue_rf.joblib) | `Pipeline(prep → RandomForestClassifier)`. A5-2의 SHAP `TreeExplainer` 입력용 |
| [models/overdue_final.joblib](../models/overdue_final.joblib) | 최종 모델 `Pipeline(prep → LogisticRegression(balanced, C=0.01))` |
| [models/credit_score_ridge.joblib](../models/credit_score_ridge.joblib) | 신용 점수 회귀 `Pipeline(prep → Ridge(alpha=1))` |
| [models/policy.json](../models/policy.json) | 승인/보류/거절 임계값 |
| [models/metadata.json](../models/metadata.json) | 입력 변수, 분할 설정, Test 행 번호, scikit-learn 버전, 모델별 AUC |

```python
import joblib, pandas as pd
rf = joblib.load("models/overdue_rf.joblib")
X = pd.read_csv("finance_data.csv")[["age", "annual_income", "spending_score",
                                    "debt_ratio", "credit_card_count", "overdue_count_6m"]]
proba = rf.predict_proba(X)[:, 1]                 # 연체 확률
X_t = rf.named_steps["prep"].transform(X)         # 표준화된 입력 (SHAP에 넣을 값)
forest = rf.named_steps["model"]                  # shap.TreeExplainer(forest)
```

- joblib 파일은 **같은 scikit-learn 버전**에서 읽어야 안전하다. 저장 버전은 `metadata.json`의 `sklearn_version`에 있다. 버전이 다르면 `uv run python src/run_all.py`로 다시 학습하면 된다. seed가 같아 같은 모델이 나온다.
- A5-2에서 같은 Train/Test 행이 필요하면 `src/common/data.py`를 그대로 복사하거나 `metadata.json`의 `test_index`를 쓴다.
- RF는 `class_weight='balanced'`로 학습해 확률이 위쪽으로 치우쳐 있다. A5-2 명세의 "연체 확률 0.5 이상 = 거절 케이스" 기준을 쓸 때 참고한다.

## 명세 기준별 결과

모든 숫자는 `uv run python src/run_all.py` 한 번으로 다시 나온다(seed 42). Test Set은 2,000건(연체 240건)이다.

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 생성 데이터 건수 | 10,000건 | 10,000건, 8열, 결측치 0 ([로그](../logs/explore_data.log)) | ✅ |
| 연체(1) 비율 | 약 10\~15% (불균형) | 12.01% (1,201건) | ✅ |
| `.gitignore` | `*.csv` 업로드 제외 | `*.csv` 포함 | ✅ |
| 베이스라인 규칙 수 | 최소 5개 if-else | 6개 (`rule_based_predict`) | ✅ |
| 베이스라인 지표 | Accuracy, Precision, Recall, F1 | 0.8155, 0.3752, 0.8083, 0.5125 (+ AUC 0.8419: 걸린 규칙 수 기준. 0/1 예측 기준은 0.8124) | ✅ |
| 전처리 모듈화 | `Pipeline` 또는 `ColumnTransformer` | 둘 다 사용, 회귀·분류 공통 | ✅ |
| 수치형/범주형 처리 | 대치 후 스케일링 / 인코딩 | 수치형 SimpleImputer → StandardScaler, 범주형 SimpleImputer → OneHotEncoder | ✅ |
| fit 위치 | Train Set에서만 | Scaler 평균 = Train 평균 ≠ 전체 평균 확인 ([점검 로그](../logs/check_pipeline.log)) | ✅ |
| Train/Test 분할 | 8:2, stratified, `random_state=42` | 8,000 / 2,000, 연체 12.01% / 12.00% | ✅ |
| Cross-Validation | 5-fold (권장) | `StratifiedKFold(5)` (회귀는 `KFold(5)`) | ✅ |
| Ridge/Lasso Alpha | 0.01, 0.1, 1, 10, 100 + 계수 변화 그래프 | [regression_coef_path.png](../figures/regression_coef_path.png) | ✅ |
| 회귀 지표 | RMSE, MAE, R² 중 2개 이상 | 3개 모두 (Ridge α=1: 30.13, 23.93, 0.861. α 0.01\~10은 CV RMSE가 같아 사실상 동점) | ✅ |
| 신용 점수 범위 | 0\~1000 | 예측값을 `np.clip(0, 1000)`으로 자른다. 자르기 전 범위도 109\~620 | ✅ |
| 불균형 처리 | `class_weight='balanced'` 또는 SMOTE | 둘 다 적용해 비교 | ✅ |
| 연체 확률 | 0\~1 | `predict_proba`, 범위 0.0000\~0.9994 | ✅ |
| Confusion Matrix | 시각화 | [clf_confusion_matrix.png](../figures/clf_confusion_matrix.png) | ✅ |
| ROC-AUC | 곡선 + AUC 값 명시 | [clf_roc_curve.png](../figures/clf_roc_curve.png), 범례에 모델별 AUC | ✅ |
| 앙상블 + GridSearchCV | RF 또는 XGBoost, 후보 ≤ 5개/파라미터, 조합 ≤ 100개 | RF 60조합, HGB 24조합, 결정 트리 20조합, LR 5조합 | ✅ |
| (권장) 특징 중요도 + 해석 3줄 | 시각화와 요약 | [clf_feature_importance.png](../figures/clf_feature_importance.png), [해석](02_results.md#앙상블과-특징-중요도) | ✅ |
| 성능 비교표 | 규칙 vs ML (Accuracy, F1, AUC) | [성능 비교 리포트](02_results.md#성능-비교-리포트-베이스라인-vs-머신러닝) | ✅ |
| requirements.txt | 라이브러리 버전 명시 | `uv export`로 생성 | ✅ |
| (보너스 1) Custom Transformer | `BaseEstimator` 상속 | `FinanceFeatureEngineer` | ✅ |
| (보너스 2) 모듈화 | `.py` 스크립트 | 노트북 없이 `src/` 안의 공통 모듈 + `src/run_*.py` | ✅ |
| (보너스 3) Learning Curve | Train/Validation 변화 시각화 | [bonus_learning_curve.png](../figures/bonus_learning_curve.png) | ✅ |

## 할 일

명세의 기능 요구 사항이다.

### 1. 데이터 생성 및 Git 환경 구성

- [x] 제공된 데이터 생성 코드를 `src/data_gen.py`로 작성하고 실행해 `finance_data.csv`를 만든다. → 10,000건, 연체 12.01%
- [x] 생성된 데이터를 임의로 수정하지 않는다. → 코드는 CSV를 읽기만 한다. 결측치 점검용 NaN도 메모리 복사본에만 넣었다
- [x] `.gitignore`로 `*.csv`를 제외한다.

### 2. 규칙 기반 베이스라인 구현

- [x] if-else 규칙 6개로 예측한다. → [src/common/baseline.py](../src/common/baseline.py)의 `rule_based_predict`
- [x] Accuracy, Precision, Recall, F1-Score를 측정한다. → Test 0.8155, 0.3752, 0.8083, 0.5125
- [x] 베이스라인 vs ML 비교표를 README에 넣는다. → [성능 비교 리포트](../README.md#성능-비교-리포트-규칙-vs-머신러닝)

### 3. 데이터 파이프라인

- [x] `Pipeline`과 `ColumnTransformer`로 전처리를 모듈화한다. → [src/common/preprocess.py](../src/common/preprocess.py)
- [x] 수치형은 대치 후 스케일링, 범주형은 인코딩한다. → 범주형은 보너스 Transformer의 `age_group`으로 실제 동작을 확인했다
- [x] 스케일러와 인코더는 Train Set에서만 fit한다. → [src/steps/check_pipeline.py](../src/steps/check_pipeline.py)
- [x] Train/Test 8:2, stratified, `random_state=42`
- [x] 5-fold Cross-Validation
- [x] SMOTE도 Train에서만 적용한다 (imblearn Pipeline).

### 4. 모델링 및 성능 최적화

- [x] Ridge와 Lasso, Alpha 0.01\~100 계수 변화 그래프 → [figures/regression_coef_path.png](../figures/regression_coef_path.png)
- [x] RMSE, MAE, R² 비교표
- [x] `class_weight='balanced'`와 SMOTE로 불균형 처리
- [x] 연체 확률(0\~1) 출력
- [x] Confusion Matrix 시각화
- [x] ROC-AUC 곡선과 AUC 값
- [x] Random Forest(+ HistGradientBoosting)를 GridSearchCV로 최적화 (조합 60개, 24개)
- [x] (권장) 특징 중요도 시각화와 해석 3줄 요약

### 5. 프로젝트 문서 및 관리

- [x] README에 프로젝트 개요, 실행 방법, 성능 비교 리포트
- [x] `requirements.txt`
- [x] 기능 단위(전처리, 모델링, 문서화)로 커밋 (git log 참고)

## 명세에서 확인할 점

명세가 모호한 곳과 이 저장소의 선택이다.

| 모호한 점 | 이 저장소의 선택 |
|---|---|
| **범주형 변수와 결측치가 없다**: 명세는 "수치형은 대치 후 스케일링, 범주형은 인코딩"을 요구하지만, 생성 데이터는 6개 모두 수치형이고 빈 값이 없다 | 대치·인코딩 단계를 모두 Pipeline에 넣고, 열을 자료형으로 골라 적용했다. 범주형은 보너스 Transformer의 `age_group`으로, 대치는 Test 복사본에 NaN을 넣어 실제로 동작함을 확인했다([check_pipeline.log](../logs/check_pipeline.log)). 원본 CSV는 바꾸지 않았다 |
| **분류 입력에 `credit_score`를 넣을지**: 분류 입력은 "동일한 고객 데이터"인데, `is_overdue`는 `credit_score` 하위 15%로 만들어진다 | 넣지 않았다. 넣으면 정답 생성 규칙 그대로라 정답 누수다. 회귀 입력이 "6개 변수"라고 명세에 적혀 있어 분류도 같은 6개로 맞췄다 |
| **비교표 지표가 서로 다르다**: 결과물은 Accuracy·F1·AUC, 베이스라인 측정은 Accuracy·Precision·Recall·F1, 예시 표는 Recall 포함 | 모든 표에 Accuracy, Precision, Recall, F1, AUC 다섯 개를 모두 적었다 |
| **0/1만 내는 규칙의 AUC** | 0/1 예측의 AUC(0.8124, ROC 점 하나)와 "걸린 규칙 수(0\~6)"를 점수로 쓴 AUC(0.8419)를 둘 다 계산했다. 비교표에는 ML과 같은 방식(점수로 순서 매기기)인 0.8419를 썼다 |
| **앙상블의 효과를 무엇과 비교할지**: 명세는 앙상블을 쓰라고만 하고 비교 대상은 정하지 않는다 | 같은 계열인 단일 결정 트리와 비교해 향상을 보였다. 로지스틱 회귀보다는 낮았고, 그 이유(선형 데이터)를 적었다 |
| **XGBoost**: 명세는 "Random Forest 또는 XGBoost" | Random Forest를 주 앙상블로 쓰고 HistGradientBoosting도 비교했다. XGBoost는 핵심 파이프라인에서는 쓰지 않고 비교 실험에서만 썼다(후속 A5-2가 Scikit-learn 내장 모델만 허용). 버전은 `requirements.txt`에 적었다 |
| **승인/거절/보류 정책**: 미션 소개에만 있고 기능 요구 사항에는 없다 | 연체 확률을 실제 대출 결정으로 바꾸는 방법을 보이려고 비용 기준 임계값과 3구간 정책을 추가했다. 비용 5:1은 설명을 위한 가정이다 |
| **결과 예시의 규칙 4개**: 예시는 4개라 "최소 5개" 기준에 못 미친다 | 규칙 6개를 따로 만들고, 예시의 4개 규칙은 참고로만 측정했다 |
| **결과 예시의 "Lasso Alpha 10에서 카드 수가 0"** | 이 데이터에서는 Alpha 1에서 이미 카드 수, 나이, 소비 점수가 0이 되었다(표준화 후 기준). 스케일링을 하는지에 따라 0이 되는 Alpha가 달라진다 |
| **데이터 생성 코드의 주석과 동작이 다르다**: "소득이 음수인 경우 0으로 처리"라는 주석과 달리 1,500 미만을 1,500으로 바꾼다. "부채 비율이 높으면 연체 확률 증가"라는 주석과 달리 `is_overdue`는 `credit_score`와 난수로만 정해진다 | 명세 지시대로 코드를 바꾸지 않고, 결과를 해석할 때만 반영했다 |
| **Python 버전 표현**: "Python 3.10 이상"과 "3.10+ 권장" | `requires-python = ">=3.10"`. 검증은 3.13.18에서 했다 |

---

[← 이전: 신용 평가의 계보와 후속 방법](05_lineage.md) · [README](../README.md) · [다음: 용어, 복습, 논문 →](07_terms_and_papers.md)
