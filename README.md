# A5-1 : 대출을 해줘도 될지 AI가 대신 판단해주는 시스템 만들기

> 분야: AI/SW 심화 · 머신러닝 · 학습시간: 80시간 · 필수
>
> 공부 순서와 개념 정리: [STUDY.md](STUDY.md) · 발표 슬라이드: [docs/presentation.html](docs/presentation.html) (브라우저로 열기, ← → 이동, N 발표자 노트)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [결과 요약](#결과-요약)
- [성능 비교 리포트: 베이스라인 vs 머신러닝](#성능-비교-리포트-베이스라인-vs-머신러닝)
- [신용 점수 예측 (회귀)](#신용-점수-예측-회귀)
- [연체 위험 예측 (분류)](#연체-위험-예측-분류)
- [앙상블과 특징 중요도](#앙상블과-특징-중요도)
- [임계값과 승인/보류/거절 정책](#임계값과-승인보류거절-정책)
- [모델 구조와 동작 원리](#모델-구조와-동작-원리)
- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
- [신용 평가와 표 데이터 분류의 계보](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)
- [이 과제의 한계와 후속·현대 방법](#이-과제의-한계와-후속현대-방법)
- [핵심 개념](#핵심-개념)
- [관련 논문 (색인)](#관련-논문)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)
- [프로젝트 구조와 흐름](#프로젝트-구조와-흐름)
- [저장한 모델 재사용 (A5-2 연결)](#저장한-모델-재사용-a5-2-연결)
- [요구 사항별 위치](#요구-사항별-위치)
- [할 일](#할-일)
- [보너스 과제](#보너스-과제)
- [데이터셋](#데이터셋)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [참고 자료](#참고-자료)

> 각 방법이 처음 나온 논문의 핵심 문장은 그 방법을 처음 설명하는 절 바로 뒤에 "**이 방법은 어디서 왔나**"로 붙였다. 신용 평가 방법의 역사(계보)도 갈래마다 관련 절에 나눠 두었고, 전체 그림과 비교 연구는 [계보 절](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)에, 논문 전체 목록은 [관련 논문 (색인)](#관련-논문)에 있다.

## 프로젝트 개요

은행 신용리스크 담당자의 입장에서, 고객 정보 6개로 **신용 점수(회귀)** 와 **연체 여부(분류)** 를 예측하는 Scikit-learn 파이프라인을 만들었다. 사람이 정한 if-else 규칙(베이스라인)과 머신러닝 모델을 같은 Test Set에서 숫자로 비교하고, 연체 확률로 대출 **승인/보류/거절** 정책까지 정했다.

| 단계 | 한 일 | 코드 | 결과 |
|---|---|---|---|
| 데이터 | 명세 코드 그대로 `finance_data.csv` 생성 (10,000건, 연체 12.01%) | [src/data_gen.py](src/data_gen.py), [src/explore_data.py](src/explore_data.py) | [로그](logs/explore_data.log), [그림](figures/data_overview.png) |
| 베이스라인 | if-else 규칙 6개 | [src/baseline.py](src/baseline.py), [src/run_baseline.py](src/run_baseline.py) | [로그](logs/baseline.log) |
| 파이프라인 | `Pipeline` + `ColumnTransformer`(대치 → 스케일링 / 대치 → One-Hot), Train에서만 fit | [src/preprocess.py](src/preprocess.py), [src/check_pipeline.py](src/check_pipeline.py) | [누수 점검 로그](logs/check_pipeline.log) |
| 회귀 | Ridge, Lasso × Alpha 0.01\~100, 계수 변화 그래프, RMSE·MAE·R² | [src/run_regression.py](src/run_regression.py) | [로그](logs/regression.log), [그림](figures/regression_coef_path.png) |
| 분류 | 로지스틱 회귀(불균형 처리 없음/balanced/SMOTE), 결정 트리, Random Forest, HistGradientBoosting + GridSearchCV | [src/run_classification.py](src/run_classification.py) | [로그](logs/classification.log), [혼동 행렬](figures/clf_confusion_matrix.png), [ROC](figures/clf_roc_curve.png) |
| 정책 | 비용 기준 임계값, 승인/보류/거절 3구간 | [src/run_policy.py](src/run_policy.py) | [로그](logs/policy.log), [그림](figures/policy_threshold.png) |
| 보너스 | 직접 만든 Transformer, `.py` 모듈화, Learning Curve | [src/features.py](src/features.py), [src/run_bonus.py](src/run_bonus.py) | [로그](logs/bonus.log), [그림](figures/bonus_learning_curve.png) |
| 모델 동작 | 고객 한 명으로 전처리, 가중합, 시그모이드, 트리 경로, 숲의 평균, 부스팅 단계를 따라가기 | [src/explain_models.py](src/explain_models.py) | [로그](logs/explain_models.log), [그림](figures/explain_linear.png) |
| 프레임워크 비교 | 직접 만든 변환기 vs 내장 변환기, Pipeline 내부 호출, sklearn vs XGBoost | [src/compare_frameworks.py](src/compare_frameworks.py) | [로그](logs/compare_frameworks.log) |

**핵심 결론**
- **ML이 규칙보다 낫다.** 같은 Test 2,000건에서 F1이 0.5125 → 0.6274(+22.4%), AUC가 0.8419 → 0.9505(+12.9%)로 올랐다. 규칙은 정상 고객 323명을 거절했다. ML은 연체자를 더 많이 잡으면서(194 → 213명) 오탐을 226명으로 줄였다.
- **최종 모델은 로지스틱 회귀(balanced)** 다. 튜닝한 Random Forest(AUC 0.9427)와 HistGradientBoosting(0.9450)은 로지스틱 회귀(0.9505)를 넘지 못했다. 정답이 **선형 공식**으로 만들어진 데이터라 직선 경계 모델이 이미 맞는 모양이기 때문이다. 앙상블의 효과는 같은 계열인 단일 결정 트리와 비교해 확인했다. 둘 다 튜닝한 상태로 CV AUC 0.9360 → 0.9480, Test AUC 0.9258 → 0.9427이다([앙상블과 특징 중요도](#앙상블과-특징-중요도)). 깊이 제한 없는 트리(CV 0.7374)와의 차이는 더 크지만, 이것은 "트리 하나는 흔들림이 크다"를 보여 주는 예시일 뿐이다.
- **회귀**: Ridge R² 0.861, RMSE 30.13. 잔차 표준편차 30.1이 생성 코드의 노이즈 30과 같다. 이 데이터에서 더 줄일 수 없는 오차까지 내려왔다는 뜻이다. 계수 경로를 보면 Lasso는 Alpha 1에서 생성 공식에 없는 세 변수(나이, 소비 점수, 카드 수)의 계수를 정확히 0으로 만들었다. 이것은 그래프 관찰이다. CV가 고른 Lasso의 Alpha는 0.1이고, 이때 0인 계수는 없다.

## 결과 요약

모든 숫자는 `uv run python src/run_all.py` 한 번으로 다시 나온다(seed 42). Test Set은 2,000건(연체 240건)이다.

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| 생성 데이터 건수 | 10,000건 | 10,000건, 8열, 결측치 0 ([로그](logs/explore_data.log)) | ✅ |
| 연체(1) 비율 | 약 10\~15% (불균형) | 12.01% (1,201건) | ✅ |
| `.gitignore` | `*.csv` 업로드 제외 | `*.csv` 포함 | ✅ |
| 베이스라인 규칙 수 | 최소 5개 if-else | 6개 (`rule_based_predict`) | ✅ |
| 베이스라인 지표 | Accuracy, Precision, Recall, F1 | 0.8155, 0.3752, 0.8083, 0.5125 (+ AUC 0.8419: 걸린 규칙 수 기준. 0/1 예측 기준은 0.8124) | ✅ |
| 전처리 모듈화 | `Pipeline` 또는 `ColumnTransformer` | 둘 다 사용, 회귀·분류 공통 | ✅ |
| 수치형/범주형 처리 | 대치 후 스케일링 / 인코딩 | 수치형 SimpleImputer → StandardScaler, 범주형 SimpleImputer → OneHotEncoder | ✅ |
| fit 위치 | Train Set에서만 | Scaler 평균 = Train 평균 ≠ 전체 평균 확인 ([점검 로그](logs/check_pipeline.log)) | ✅ |
| Train/Test 분할 | 8:2, stratified, `random_state=42` | 8,000 / 2,000, 연체 12.01% / 12.00% | ✅ |
| Cross-Validation | 5-fold (권장) | `StratifiedKFold(5)` (회귀는 `KFold(5)`) | ✅ |
| Ridge/Lasso Alpha | 0.01, 0.1, 1, 10, 100 + 계수 변화 그래프 | [regression_coef_path.png](figures/regression_coef_path.png) | ✅ |
| 회귀 지표 | RMSE, MAE, R² 중 2개 이상 | 3개 모두 (Ridge α=1: 30.13, 23.93, 0.861. α 0.01\~10은 CV RMSE가 같아 사실상 동점) | ✅ |
| 신용 점수 범위 | 0\~1000 | 예측값을 `np.clip(0, 1000)`으로 자른다. 자르기 전 범위도 109\~620 | ✅ |
| 불균형 처리 | `class_weight='balanced'` 또는 SMOTE | 둘 다 적용해 비교 | ✅ |
| 연체 확률 | 0\~1 | `predict_proba`, 범위 0.0000\~0.9994 | ✅ |
| Confusion Matrix | 시각화 | [clf_confusion_matrix.png](figures/clf_confusion_matrix.png) | ✅ |
| ROC-AUC | 곡선 + AUC 값 명시 | [clf_roc_curve.png](figures/clf_roc_curve.png), 범례에 모델별 AUC | ✅ |
| 앙상블 + GridSearchCV | RF 또는 XGBoost, 후보 ≤ 5개/파라미터, 조합 ≤ 100개 | RF 60조합, HGB 24조합, 결정 트리 20조합, LR 5조합 | ✅ |
| (권장) 특징 중요도 + 해석 3줄 | 시각화와 요약 | [clf_feature_importance.png](figures/clf_feature_importance.png), [해석](#앙상블과-특징-중요도) | ✅ |
| 성능 비교표 | 규칙 vs ML (Accuracy, F1, AUC) | [성능 비교 리포트](#성능-비교-리포트-베이스라인-vs-머신러닝) | ✅ |
| requirements.txt | 라이브러리 버전 명시 | `uv export`로 생성 | ✅ |
| (보너스 1) Custom Transformer | `BaseEstimator` 상속 | `FinanceFeatureEngineer` | ✅ |
| (보너스 2) 모듈화 | `.py` 스크립트 | 노트북 없이 `src/` 안의 공통 모듈 + `src/run_*.py` | ✅ |
| (보너스 3) Learning Curve | Train/Validation 변화 시각화 | [bonus_learning_curve.png](figures/bonus_learning_curve.png) | ✅ |

## 성능 비교 리포트: 베이스라인 vs 머신러닝

Test 2,000건, 확률 모델은 임계값 0.5로 판정했다. 베이스라인의 AUC 0.8419는 "걸린 규칙 수(0\~6)"를 위험 점수로 써서 계산했다. 0/1 예측 그대로 계산하면 0.8124이고, 이 기준이면 ML의 AUC 향상은 +17.0%가 된다([명세에서 확인할 점](#명세에서-확인할-점)). 출처: [logs/classification.log](logs/classification.log)

| 모델 | Accuracy | Precision | Recall | F1-Score | AUC | CV AUC (Train 5-fold) |
|---|---|---|---|---|---|---|
| 규칙 기반 베이스라인 (규칙 6개) | 0.8155 | 0.3752 | 0.8083 | 0.5125 | 0.8419 | - |
| Logistic Regression (불균형 처리 없음) | **0.9205** | **0.7077** | 0.5750 | 0.6345 | 0.9505 | 0.9537 |
| Logistic Regression (SMOTE) | 0.8845 | 0.5109 | 0.8750 | **0.6452** | 0.9504 | 0.9538 |
| **Logistic Regression (balanced)** ← 최종 | 0.8735 | 0.4852 | **0.8875** | 0.6274 | **0.9505** | **0.9539** |
| Decision Tree (balanced, 튜닝) | 0.8450 | 0.4268 | 0.8500 | 0.5682 | 0.9258 | 0.9360 |
| Random Forest (balanced, 튜닝) | 0.8730 | 0.4836 | 0.8583 | 0.6186 | 0.9427 | 0.9480 |
| HistGradientBoosting (balanced, 튜닝) | 0.8675 | 0.4719 | 0.8750 | 0.6131 | 0.9450 | 0.9515 |
| 참고: 모두 정상(0)이라고 찍기 | 0.8800 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | - |

**요약 문장**: ML 모델(로지스틱 회귀, balanced)이 규칙 기반 베이스라인 대비 **F1-Score 22.4%, AUC 12.9% 향상**했다. Lasso 규제 강도(Alpha)를 1로 설정했을 때 나이, 소비 점수, 카드 수 세 변수의 가중치가 0이 되어 제거되었다(계수 경로 관찰. CV가 고른 Alpha는 0.1로, 이때는 0인 계수가 없다).

**최종 모델을 고른 방법**: Test 점수가 아니라 **Train 5-fold CV AUC**가 가장 높은 모델을 골랐다(0.9539). Test로 고르면 Test가 "처음 보는 시험"이 아니게 된다. 불균형 처리 없는 LR, SMOTE LR과의 CV AUC 차이는 0.0002 이하로 사실상 같다. 다만 balanced LR의 CV AUC는 C 후보 5개 중 가장 좋은 값(`GridSearchCV.best_score_`)이라 조금 후하게 나온 값이고, 나머지 둘은 기본 C 하나로 잰 값이다. 차이가 이보다 작으므로 "셋이 같다"로 읽는 것이 맞다.
- 최종 모델은 **F1 기준 1등이 아니다.** Test F1은 SMOTE LR(0.6452)과 불균형 처리 없는 LR(0.6345)이 최종 모델(0.6274)보다 높다.
- balanced는 놓친 연체자를 102명에서 27명으로 가장 많이 줄였지만, 오탐이 57명에서 226명으로 늘어 F1은 오히려 0.007 낮다.
- 그래서 "불균형 처리로 F1이 올랐다"가 아니라 "F1은 비슷하게 두고 미탐을 줄였다"가 정확하다. 미탐을 더 무겁게 보는 이유는 [임계값과 승인/보류/거절 정책](#임계값과-승인보류거절-정책)에 있다.

**읽는 법**
- **Accuracy가 가장 높은 모델이 가장 좋은 모델은 아니다.** 불균형 처리 없는 LR이 Accuracy 0.9205로 1등이지만, 연체자 240명 중 102명을 놓쳤다(Recall 0.575). 모두 정상이라고 찍어도 Accuracy는 0.88이 나온다. 그래서 모델은 순서를 보는 AUC로 고르고, 실제 판정 품질은 F1과 Recall로 본다.
- **규칙의 약점은 오탐(FP)이다.** 규칙은 25.85%(517명)를 연체로 판정해 Recall 0.81을 얻었지만, 그중 323명은 정상 고객이었다. ML(balanced)은 439명만 연체로 보고도 213명을 잡았다.
- **명세 예시의 규칙 4개**(카드 과다 보유 포함)는 F1 0.3226, AUC 0.6985였다([logs/baseline.log](logs/baseline.log)). 이것과 비교하면 ML의 F1 향상은 +94%다. 이 저장소의 규칙 6개는 연체·소득·부채를 조합해 예시보다 훨씬 강한 베이스라인이다. 그래서 향상 폭이 명세 예시(약 60%)보다 작게 나왔다.
- **어떤 모델도 Precision 0.8을 넘기 어렵다.** 생성 코드는 `credit_score` < 292인 고객 중 무작위로 80%만 연체로 둔다. 진짜 `credit_score`를 알아도 Precision 0.80, F1 0.889가 한계다.

**규칙별 기여** (Test, 처음 걸린 규칙 기준. [src/baseline.py](src/baseline.py))

| 규칙 | 내용 | 걸린 고객 | 그중 실제 연체 | 적중률 |
|---|---|---|---|---|
| R1 | 최근 6개월 연체 3회 이상 | 26 | 16 | 0.615 |
| R2 | 연체 2회 이상 + 부채 비율 50% 초과 | 79 | 42 | 0.532 |
| R3 | 연 소득 2,500만원 미만 | 193 | 85 | 0.440 |
| R4 | 부채 비율 80% 초과 + 연 소득 4,000만원 미만 | 85 | 30 | 0.353 |
| R5 | 연체 1회 이상 + 연 소득 3,500만원 미만 | 53 | 20 | 0.377 |
| R6 | 카드 8장 이상 + 소비 점수 80 초과 | 81 | 1 | **0.012** |
| (없음) | 정상 판정 | 1,483 | 46 | 0.031 |

R6(과소비)은 81명을 거절해 1명만 맞혔다. 카드 수와 소비 점수는 생성 공식에 없는 변수라 연체와 관계가 없다.
- 상식으로 만든 규칙이 틀릴 수 있다는 것이 규칙 기반 시스템의 한계다.
- 데이터로 이런 규칙을 걸러 내는 것이 학습의 장점이다.
- 규칙은 데이터를 보기 전에 정했고, 결과를 본 뒤 고치지 않았다. 결과를 보고 고치면 사람이 Test로 학습한 셈이 된다.

### 교차 검증 (1995)

**이 방법은 어디서 왔나** (원 논문에서: Kohavi 1995)

R. Kohavi, "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection", *IJCAI* 1995. [저자 PDF](https://ai.stanford.edu/~ronnyk/accEst.pdf)

> "the dataset D is randomly split into k mutually exclusive subsets (the folds) D1, D2, ..., Dk of approximately equal size." (2.2절)

> "the best method to use for model selection is ten-fold stratified cross validation" (Abstract, 문장 일부)

- 풀이: 데이터를 겹치지 않는 k조각으로 나눠 k번 학습·검증한다. 각 조각의 정답 비율을 전체와 같게 맞추는 것이 층화(stratified)다. 이 논문의 실험에서는 층화 10-fold가 모델 고르기에 가장 좋았다.
- 이 과제와 연결: 명세에 따라 층화 5-fold를 썼다. 조각마다 연체 비율이 12%로 같다. 5-fold는 10-fold보다 계산이 절반이고, 이 데이터에서는 fold 사이 AUC 차이(표준편차 0.006\~0.012)도 작다.
- 숫자로 보면: Train 8,000명을 1,600명씩 5조각으로 나눈다. 층화했기 때문에 조각마다 연체자가 192\~193명(12%)으로 거의 같다. 학습에 쓰는 나머지 4조각 6,400명에도 연체자가 768\~769명씩 들어간다(`StratifiedKFold(5, shuffle=True, random_state=42)`로 나눈 결과를 직접 세었다). 위 표의 "CV AUC"는 이렇게 5번 잰 AUC의 평균이다.

### 계보에서 본 자리: 전문가 규칙

베이스라인은 신용 평가에서 가장 오래된 방식이다. 이 방식이 그 뒤 통계 공식([스코어카드](#계보에서-본-자리-통계-스코어카드)), 트리·앙상블([트리와 앙상블](#계보에서-본-자리-트리와-앙상블))로 이어진 흐름은 [계보 절의 그림](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)에 있다.

**① 전문가 규칙: 사람이 기준을 정한다**
- 심사역이 경험으로 "소득 2,500만원 미만이면 거절" 같은 기준을 정한다. 이유를 설명하기 쉽고 데이터가 없어도 만들 수 있다.
- 약점은 기준이 맞는지 데이터로 확인하지 않는다는 것이다. 이 과제의 R6(카드 8장 이상 + 소비 점수 80 초과)은 81명을 거절해 1명만 맞혔다([규칙별 기여](#성능-비교-리포트-베이스라인-vs-머신러닝)). 규칙 6개 전체도 정상 고객 323명을 거절했다.

## 신용 점수 예측 (회귀)

입력 6개로 `credit_score`를 예측하고, 예측값을 0\~1000으로 자른다. 출처: [logs/regression.log](logs/regression.log)

**Alpha별 Test 성능** (2,000건)

| 모델 | Alpha | RMSE | MAE | R² | 계수가 정확히 0인 변수 수 |
|---|---|---|---|---|---|
| LinearRegression (규제 없음) | - | 30.126 | 23.933 | 0.861 | 0 |
| Ridge | 0.01 / 0.1 / 1 | 30.126 | 23.933 | 0.861 | 0 |
| Ridge | 10 | 30.129 | 23.934 | 0.861 | 0 |
| Ridge | 100 | 30.167 | 23.951 | 0.861 | 0 |
| Lasso | 0.01 | 30.126 | 23.932 | 0.861 | 0 |
| Lasso | 0.1 | 30.128 | 23.930 | 0.861 | 0 |
| Lasso | 1 | 30.220 | 23.977 | 0.860 | **3** (나이, 소비 점수, 카드 수) |
| Lasso | 10 | 35.237 | 28.214 | 0.810 | 3 |
| Lasso | 100 | 80.874 | 64.730 | 0.000 | 6 (모두) |

5-fold CV(Train)로 고른 Alpha는 Ridge 1(CV RMSE 29.584), Lasso 0.1(CV RMSE 29.577)이다. 다만 Ridge는 Alpha 0.01, 0.1, 1, 10의 CV RMSE가 모두 29.584라 **사실상 동점**이다. "1이 최적"이라기보다 "0.01\~10 사이는 차이가 없어서 1을 썼다"가 정확하다. Lasso도 CV가 고른 0.1에서는 0인 계수가 없다. 세 변수가 0이 되는 것은 Alpha 1부터다. 고른 Ridge를 [models/credit_score_ridge.joblib](models/credit_score_ridge.joblib)에 저장했다.

![계수 변화](figures/regression_coef_path.png)

**규제가 복잡도를 제어하는 방식 (그래프와 로그 근거)**

그림 위 칸은 전체 눈금, 아래 칸은 0 근처(−0.35\~0.35)를 확대한 것이다. 세 변수의 계수는 ±0.2 정도라 위 칸에서는 0과 구분되지 않고, 아래 칸에서 보인다. 정확한 값은 [logs/regression.log](logs/regression.log)에 있다.

- **Lasso (L1)**
  - Alpha 0.01 → 1에서 나이·소비 점수·카드 수의 계수(−0.22, −0.16, 0.16)가 **정확히 0**이 되었다. 진짜 변수(연 소득 58.0, 연체 −35.9, 부채 −28.8)는 거의 그대로다.
  - 쓸모없는 변수를 지워 모델을 단순하게 만들면서, 성능은 RMSE 0.1만 잃었다.
  - Alpha 10에서는 진짜 변수도 깎여(연 소득 48.0) RMSE가 35.2로 나빠졌다. Alpha 100에서는 모든 계수가 0이 되어 평균만 찍는 모델(R² 0)이 되었다.
- **Ridge (L2)**
  - Alpha 0.01\~100에서는 계수가 거의 변하지 않았다(연 소득 58.01 → 57.30). Ridge의 벌점 α × Σw²는 오차 제곱합과 비교되는데, 학습 데이터가 8,000건이라 오차 제곱합이 훨씬 크기 때문이다.
  - 범위를 1,000,000까지 넓히면 Ridge도 모든 계수를 **0 쪽으로 부드럽게** 줄인다. Alpha 1,000에서 연 소득 51.6, 10,000에서 25.8로 줄어든다.
  - 하지만 Alpha 1,000,000에서도 연 소득 0.46처럼 **0이 되지는 않는다**.

![넓은 Alpha 범위](figures/regression_coef_path_wide.png)

**원래 단위로 본 학습 결과**: LinearRegression 계수를 원래 단위로 되돌리면 생성 공식을 거의 정확히 찾았다.
- 연 소득 0.0299 (공식 0.03), 연체 −50.04 (−50), 부채 비율 −100.04 (−100), 절편 300.9 (300)
- 잔차 표준편차 30.11은 노이즈 표준편차 30과 같다. 그래서 규제나 더 복잡한 모델로 RMSE를 30 아래로 내릴 수는 없다.

**이 데이터에서 규제가 성능을 올리지 못한 이유**: 변수 6개, 데이터 8,000건에 진짜 관계가 정확히 선형이라 과대적합할 여지가 거의 없다. Learning Curve에서도 학습 RMSE와 검증 RMSE가 640건부터 0.5 이내로 붙었다([보너스 3](#보너스-3-learning-curve-분석)). 이 데이터에서 규제의 효과는 "성능 향상"이 아니라 "변수 선택"(Lasso)으로 드러났다.

![실제 vs 예측](figures/regression_pred_vs_actual.png)

### Ridge 회귀 (1970)

**이 방법은 어디서 왔나** (원 논문에서: Hoerl & Kennard 1970)

A. E. Hoerl, R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics* 12(1), pp. 55–67, 1970. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634) · [확인한 사본 (CMU Technometrics 보관본)](https://www.stat.cmu.edu/technometrics/70-79/VOL-12-01/v1201055.pdf)

> "Proposed is an estimation procedure based on adding small positive quantities to the diagonal of X'X." (p.55, 초록)

> "This estimation procedure is a good one if X'X, when in the form of a correlation matrix, is nearly a unit matrix." (p.55, 0절. 앞의 "This estimation procedure"는 보통의 최소제곱을 가리킨다)

- 풀이: 변수끼리 비슷해(상관이 커서) 최소제곱 계수가 크게 흔들릴 때, XᵀX의 대각선에 작은 양수 k를 더해 풀자고 제안했다. 추정값은 조금 치우치지만(편향) 흔들림이 줄어 전체 오차가 작아질 수 있다. 거꾸로, 상관 행렬이 단위 행렬(대각선 1, 나머지 0)에 가까우면 보통의 최소제곱으로 충분하다는 것이 두 번째 문장이다.
- 이 과제의 데이터가 바로 그 "충분한" 경우다. 특성끼리 상관의 절댓값이 최대 0.031이라([데이터셋](#데이터셋)의 데이터 특징 표) 상관 행렬이 거의 단위 행렬이다. 그래서 Ridge가 고칠 흔들림이 처음부터 없었고, Alpha 0.01\~10의 CV RMSE가 모두 29.584로 같았다.
- 이 과제와 연결: 표준화한 변수가 서로 거의 독립이라, Ridge는 큰 계수를 거의 n/(n + α) 배로 줄인다. n = 8,000이라 α = 1,000에서 연 소득 58.01 × 8,000/9,000 = 51.56(로그 51.57), α = 10,000에서 25.8이다(위 Ridge 설명의 숫자).

### Lasso (1996)

**이 방법은 어디서 왔나** (원 논문에서: Tibshirani 1996)

R. Tibshirani, "Regression Shrinkage and Selection via the Lasso", *JRSS-B* 58(1), 1996. [JSTOR](https://www.jstor.org/stable/2346178)

> "Because of the nature of this constraint it tends to produce some coefficients that are exactly 0 and hence gives interpretable models." (Summary)

> "The lasso solution is the first place that the contours touch the square, and this will sometimes occur at a corner, corresponding to a zero coefficient." (2.3절)

- 풀이: 계수 절댓값의 합에 한도를 두면, 허용되는 영역이 모서리가 뾰족한 마름모(정사각형을 돌린 모양)가 된다. 오차가 같은 등고선이 이 영역에 처음 닿는 곳이 모서리이면, 그 축의 계수가 정확히 0이다. Ridge의 영역은 원이라 모서리가 없어서 0이 거의 나오지 않는다.
- 이 과제와 연결: 변수가 거의 독립이면 Lasso 계수는 "최소제곱 계수에서 α만큼 0 쪽으로 빼고, 부호가 바뀌면 0"이 된다. 규제 없을 때 나이 −0.23은 α = 0.1에서 −0.23 + 0.1 = −0.13, α = 1에서 0이 된다. 연 소득은 α = 10에서 58.01 − 10 = 48.01(로그 48.04)이다.

## 연체 위험 예측 (분류)

입력은 회귀와 같은 6개 변수다. `credit_score`는 넣지 않았다. `is_overdue`가 `credit_score`로 만들어졌기 때문에, 넣으면 정답 누수가 된다. 출처: [logs/classification.log](logs/classification.log)

![혼동 행렬](figures/clf_confusion_matrix.png)

| 모델 | TN | FP (오탐) | FN (미탐) | TP |
|---|---|---|---|---|
| 규칙 기반 베이스라인 | 1,437 | 323 | 46 | 194 |
| LR (불균형 처리 없음) | 1,703 | 57 | **102** | 138 |
| LR (SMOTE) | 1,559 | 201 | 30 | 210 |
| LR (balanced) | 1,534 | 226 | **27** | 213 |
| Random Forest (balanced, 튜닝) | 1,540 | 220 | 34 | 206 |

**불균형 처리의 효과**
- 불균형 처리 없는 LR은 연체자 102명을 놓쳤다.
- `class_weight='balanced'`(연체 1건의 벌점 4.16, 정상 0.57)를 주자 미탐이 27명으로 줄었다. 대신 오탐이 57 → 226명으로 늘었다.
  - 4.16과 0.57은 이렇게 나온다. Train 8,000명 중 연체 961명, 정상 7,039명이다. balanced는 "두 무리의 무게 합을 똑같이 4,000씩" 맞춘다. 연체 쪽은 8,000 ÷ (2 × 961) ≈ 4.16, 정상 쪽은 8,000 ÷ (2 × 7,039) ≈ 0.57이다. 확인하면 961 × 4.16 ≈ 4,000, 7,039 × 0.57 ≈ 4,000이다.
  - 식으로 쓰면 무리 c의 가중치 = 전체 수 ÷ (무리 개수 × 무리 c의 수)다. 그래서 연체자 1명을 놓치면 정상 1명을 잘못 거절할 때보다 4.16 ÷ 0.57 ≈ 7.3배 큰 벌점을 받는다.
- AUC는 0.9505로 그대로다. 불균형 처리는 모델의 **순서 매기기 실력**을 바꾸지 않고, **확률을 위로 옮겨** 같은 임계값 0.5에서 더 많이 거절하게 만든다.
- SMOTE도 거의 같은 효과였다(AUC 0.9504, 미탐 30).

**class_weight를 최종으로 고른 이유**: SMOTE와 성능이 같고(CV AUC 0.9539 vs 0.9538), 데이터를 늘리지 않아 빠르며, 가짜 고객을 만들지 않아 설명이 쉽다. SMOTE는 Pipeline 안에서만(`imblearn.pipeline.Pipeline`) 써서 Train fold에만 적용했다.

**Test Set에 적용하지 않는 이유 (숫자로 확인)** — [logs/check_pipeline.log](logs/check_pipeline.log)
- SMOTE를 Train 전체에 먼저 하고 교차검증하면 CV AUC가 **0.9747**로 부풀었다.
- Pipeline 안에서 하면 0.9409이고, 실제 Test AUC는 0.9393이었다.
- 검증 데이터에 "학습 데이터로 만든 가짜 고객"이 섞이면 시험 문제를 미리 본 셈이 된다.
- Test는 실제 고객 분포(연체 12%)를 흉내 내야 한다. 가짜 연체자를 섞으면 Precision·Accuracy가 실제와 다른 세상의 숫자가 된다.

![ROC 곡선](figures/clf_roc_curve.png)

**연체 확률 출력 예시** (Test 앞 4명)

| 나이 | 연 소득 | 부채 비율 | 6개월 연체 | 실제 | P(연체) 최종 LR | P(연체) RF |
|---|---|---|---|---|---|---|
| 51 | 3,559 | 0.84 | 0 | 1 | 0.487 | 0.368 |
| 22 | 3,021 | 0.25 | 0 | 0 | 0.177 | 0.139 |
| 64 | 3,844 | 0.65 | 0 | 0 | 0.288 | 0.125 |
| 35 | 6,048 | 0.37 | 1 | 0 | 0.077 | 0.016 |

### SMOTE (2002)

**이 방법은 어디서 왔나** (원 논문에서: Chawla 외 2002)

N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique", *JAIR* 16, 2002. [arXiv:1106.1813](https://arxiv.org/abs/1106.1813)

> "Take the difference between the feature vector (sample) under consideration and its nearest neighbor. Multiply this difference by a random number between 0 and 1, and add it to the feature vector under consideration." (4.2절)

- 풀이: 연체자 A와 가까운 연체자 B 사이의 선분 위에 가짜 연체자를 찍는다. 같은 사람을 복사하는 것보다 경계 근처를 넓게 채운다.
- 이 과제와 연결: Train 연체자 961명, 정상 7,039명이라 SMOTE는 학습 fold마다 차이만큼 가짜 연체자를 만든다. imblearn Pipeline 안에서만 써서 검증·Test에는 들어가지 않는다. 결과는 class_weight와 거의 같았다(CV AUC 0.9538 vs 0.9539).
- 숫자로 보면: 교차 검증의 학습 fold 6,400명에는 연체 769명, 정상 5,631명이 들어간다. SMOTE(기본 설정)는 가짜 연체자 5,631 − 769 = 4,862명을 만들어 두 무리를 5,631명씩으로 맞춘다(마지막 fold만 연체 768명이라 4,864명). class_weight는 같은 일을 "사람 수" 대신 "무게"로 한다.

### ROC와 AUC (2006)

**이 방법은 어디서 왔나** (원 논문에서: Fawcett 2006)

T. Fawcett, "An introduction to ROC analysis", *Pattern Recognition Letters* 27(8), 2006. [doi:10.1016/j.patrec.2005.10.010](https://doi.org/10.1016/j.patrec.2005.10.010)

> "the AUC of a classifier is equivalent to the probability that the classifier will rank a randomly chosen positive instance higher than a randomly chosen negative instance." (7절)

> "ROC curves have an attractive property: they are insensitive to changes in class distribution." (4.2절)

- 풀이: AUC 0.95는 "연체자 1명과 정상 1명을 뽑으면 95% 확률로 연체자에게 더 높은 위험을 준다"는 뜻이다. ROC의 두 축(Recall, FPR)은 각각 연체자 안, 정상 안에서만 센 비율이라 연체 비율이 바뀌어도 곡선이 그대로다.
- 이 과제와 연결: 연체가 12%뿐이라 Accuracy는 "모두 정상"으로도 0.88이 나온다. 그래서 모델 고르기는 AUC로 했다. 반면 Precision은 두 칸을 섞어 계산하므로 연체 비율에 따라 바뀐다. Train OOF에서 정한 거절 구간 Precision 70%가 Test에서 67.1%가 된 것도 이런 흔들림의 예다.
- 작은 예로 계산해 보면: 연체자 2명의 위험 점수가 0.9, 0.4이고 정상 2명이 0.6, 0.3이라고 하자. (연체자, 정상) 짝은 2 × 2 = 4개다. 0.9 > 0.6, 0.9 > 0.3, 0.4 > 0.3은 연체자가 더 높고, 0.4 < 0.6만 거꾸로다. 그래서 AUC = 3 ÷ 4 = 0.75다. 이 과제의 Test는 연체 240명 × 정상 1,760명 = 422,400개 짝을 이렇게 비교한 것이고, 그중 약 95%에서 연체자가 더 높았다(AUC 0.9505).

## 앙상블과 특징 중요도

**GridSearchCV** (Train 5-fold, `scoring='roc_auc'`, 파라미터당 후보 5개 이하, 조합 100개 이하)

| 모델 | 탐색 공간 | 조합 | 최적 파라미터 | CV AUC |
|---|---|---|---|---|
| Logistic Regression (balanced) | C: 0.001, 0.01, 0.1, 1, 10 | 5 | C = 0.01 | 0.9539 ± 0.0081 |
| Decision Tree (balanced) | max_depth: 3, 4, 6, 8, None × min_samples_leaf: 1, 10, 30, 100 | 20 | depth 6, leaf 30 | 0.9360 ± 0.0124 |
| Random Forest (balanced) | n_estimators: 100, 300 × max_depth: 4, 6, 8, 12, None × min_samples_leaf: 1, 10, 30 × max_features: sqrt, None | 60 | 300그루, depth None, leaf 10, sqrt | 0.9480 ± 0.0064 |
| HistGradientBoosting (balanced) | learning_rate: 0.03, 0.1 × max_depth: 2, 3, None × max_iter: 100, 300 × l2: 0, 1 | 24 | lr 0.1, depth 2, 100회, l2 0 | 0.9515 ± 0.0074 |

**단일 모델 대비 앙상블의 향상** (비교 대상은 같은 트리 계열인 **단일 결정 트리**다. 단일 로지스틱 회귀보다는 앙상블이 낮았다. 이유는 아래 "편향·분산으로 해석"에 있다)

| 비교 | 단일 결정 트리 | Random Forest (300그루) | 향상 |
|---|---|---|---|
| 튜닝한 모델끼리, CV AUC | 0.9360 ± 0.0124 | 0.9480 ± 0.0064 | +0.0120 |
| 튜닝한 모델끼리, Test AUC | 0.9258 | 0.9427 | +0.0169 |
| 튜닝한 모델끼리, Test F1 | 0.5682 | 0.6186 | +0.0504 |
| max_depth = 6, CV AUC | 0.9219 ± 0.0086 | 0.9470 ± 0.0068 | +0.0251 |
| max_depth = None, Train AUC | 1.0000 | 1.0000 | - |
| max_depth = None, CV AUC | 0.7374 ± **0.0202** | 0.9445 ± **0.0068** | **+0.2071** |

**편향·분산으로 해석**
- 깊이 제한 없는 트리 1그루는 Train을 다 외워(AUC 1.0) 검증에서 0.74로 떨어진다. fold마다 흔들림(표준편차 0.020)도 크다. **분산이 큰** 모델이다.
- 같은 트리 300그루를 데이터와 변수를 다르게 뽑아 키운 뒤 확률을 평균 내면 달라진다. Train AUC는 똑같이 1.0인데 검증 AUC가 0.94로 오르고, 흔들림이 0.007로 줄었다. 트리마다 다른 실수가 평균에서 상쇄된 것이다(배깅 = **분산 감소**).
- HistGradientBoosting은 깊이 2짜리 얕은 트리(혼자서는 편향이 큰 모델) 100개를 차례로 쌓아 앞 트리의 잔차를 고쳤다(부스팅 = **편향 감소**). 튜닝한 결정 트리보다 CV AUC가 0.0155 높다.
- 그래도 두 앙상블 모두 로지스틱 회귀보다 낮았다.
  - 정답 경계가 "선형 점수 < 292"라서, 직선 하나로 나누는 LR은 편향이 거의 없고 분산도 작다.
  - 트리는 비스듬한 직선 경계를 계단 모양으로 흉내 내야 해서 오히려 손해다.
  - **앙상블은 단일 트리의 한계를 극복했지만, 데이터 모양에 맞는 단순한 모델을 이기지는 못했다.** 실제 금융 데이터처럼 비선형 관계나 변수 간 상호작용이 있으면 결과가 달라질 수 있다.

![특징 중요도](figures/clf_feature_importance.png)

| 변수 | 불순도 감소 (MDI) | 순열 중요도 (Test AUC 감소) |
|---|---|---|
| 연 소득 | 0.5218 | 0.2258 ± 0.0062 |
| 6개월 연체 횟수 | 0.2512 | 0.1130 ± 0.0069 |
| 부채 비율 | 0.1630 | 0.0661 ± 0.0051 |
| 소비 점수 | 0.0275 | −0.0009 ± 0.0007 |
| 나이 | 0.0236 | 0.0006 ± 0.0008 |
| 카드 수 | 0.0129 | 0.0011 ± 0.0005 |

**해석 3줄 요약**
1. **연 소득이 가장 중요하다.** 연 소득을 무작위로 섞으면 Test AUC가 0.226 떨어진다. 생성 공식에서 소득 1 표준편차(Train 기준 약 1,941만원)가 점수 58점을 움직여 효과가 가장 크다.
2. **연체 횟수와 부채 비율이 그다음이다.** 연체 1회가 50점, 부채 비율 0.29(1 표준편차)가 29점을 깎는다. 공식의 크기 순서와 중요도 순서가 같다.
3. **나이, 소비 점수, 카드 수는 쓸모가 없다.** 불순도 중요도는 0.01\~0.03이 남지만(연속값이라 우연한 분할에 쓰임), 순열 중요도는 0에 가깝다. 생성 공식에 없는 변수이고, Lasso가 0으로 만든 변수와 같다.

### 배깅 (1996)

**이 방법은 어디서 왔나** (원 논문에서: Breiman 1996)

L. Breiman, "Bagging Predictors", *Machine Learning* 24, 1996. [doi:10.1007/BF00058655](https://doi.org/10.1007/BF00058655) · [기술 보고서판 PDF](https://www.stat.berkeley.edu/~breiman/bagging.pdf)

> "Bagging predictors is a method for generating multiple versions of a predictor and using these to get an aggregated predictor." (Abstract, 기술 보고서 421판)

> "The vital element is the instability of the prediction method." (같은 곳)

- 풀이: 학습 데이터를 복원 추출로 여러 벌 만들어 모델을 여러 개 키우고, 회귀는 평균, 분류는 다수결로 합친다. 데이터가 조금 바뀔 때 크게 흔들리는(불안정한) 모델일수록 효과가 크다.
- 이 과제와 연결: 깊이 제한 없는 트리는 불안정하다(CV AUC 0.7374 ± 0.0202). 배깅에 변수 무작위 선택을 더한 포레스트는 0.9445 ± 0.0068이었다. 반대로 원래 안정적인 로지스틱 회귀는 이런 효과를 기대하기 어렵다.

### Random Forest (2001)

**이 방법은 어디서 왔나** (원 논문에서: Breiman 2001)

L. Breiman, "Random Forests", *Machine Learning* 45, 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324) · [저자 PDF](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)

> "The generalization error of a forest of tree classifiers depends on the strength of the individual trees in the forest and the correlation between them." (Abstract)

> "Using a random selection of features to split each node yields error rates that compare favorably to Adaboost" (Abstract, 문장 앞부분)

- 풀이: 포레스트가 잘 맞히려면 트리 하나하나가 쓸 만하고(strength), 트리끼리 서로 덜 닮아야(correlation) 한다. 질문할 때마다 변수를 일부만 보게 하면 트리끼리 덜 닮는다.
- 이 과제와 연결: GridSearchCV가 `max_features='sqrt'`(변수 6개 중 2개만 보기)를 골랐다. 고객 3220에 대해 300그루의 답은 0부터 1까지 흩어졌지만 평균은 0.893이었다([모델 구조 4. Random Forest](#4-random-forest-트리-300그루의-평균)).

### 특징 중요도: 순열 중요도와 불순도 중요도의 치우침

**이 방법은 어디서 왔나** (원 논문에서: Breiman 2001 10절, Strobl 외 2007)

L. Breiman, "Random Forests", *Machine Learning* 45, 2001, 10절. [저자 PDF](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)

> "After each tree is constructed, the values of the mth variable in the out-of-bag examples are randomly permuted and the out-of-bag data is run down the corresponding tree." (10절, p.18)

C. Strobl, A.-L. Boulesteix, A. Zeileis, T. Hothorn, "Bias in random forest variable importance measures: Illustrations, sources and a solution", *BMC Bioinformatics* 8:25, 2007. [doi:10.1186/1471-2105-8-25](https://doi.org/10.1186/1471-2105-8-25) · [PMC 전문](https://pmc.ncbi.nlm.nih.gov/articles/PMC1796903/)

> "the results are misleading because suboptimal predictor variables may be artificially preferred in variable selection." (Abstract, Results. PMC 페이지에서 초록만 확인)

- 풀이: 순열 중요도는 "한 변수의 값만 고객끼리 섞었을 때 성능이 얼마나 떨어지나"다. Breiman은 학습에 안 쓴(OOF) 데이터로 쟀고, 이 저장소는 Test로 쟀다. 불순도 중요도(MDI)는 학습 중에 그 변수로 나눌 때 불순도가 줄어든 양의 합이라, 나눌 자리가 많은 변수가 우연히 더 자주 뽑혀 점수를 얻을 수 있다. Strobl 외는 이 치우침을 시뮬레이션으로 보였다.
- 이 과제와 연결: 생성 공식에 없는 세 변수의 순열 중요도는 모두 0에 가깝지만(−0.0009\~0.0011), MDI는 서로 값이 다른 경우의 수 순서대로 컸다. 소비 점수(1\~99, 99가지) 0.0275 > 나이(20\~69, 50가지) 0.0236 > 카드 수(1\~9, 9가지) 0.0129. 그래서 위 해석 3줄 요약은 순열 중요도를 근거로 삼았다.

## 임계값과 승인/보류/거절 정책

모델은 연체 확률만 낸다. 임계값은 비즈니스 비용으로 정한다. 출처: [logs/policy.log](logs/policy.log), 코드: [src/run_policy.py](src/run_policy.py)

**오탐과 미탐 중 무엇이 더 심각한가**
- 미탐(연체자를 승인)은 빌려준 원금을 잃는다.
- 오탐(정상 고객을 거절)은 이자 수익과 고객 신뢰를 잃는다.
- 보통 미탐이 더 비싸다. 여기서는 **미탐 1건 = 5, 오탐 1건 = 1**로 가정했다.
- 임계값은 Test가 아니라 Train의 5-fold OOF 확률(그 고객을 학습에 안 쓴 모델이 낸 확률)로 정했다.

| 임계값 | FN (미탐) | FP (오탐) | Test 비용 (5 × FN + FP) | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| 0.50 (기본값) | 27 | 226 | 361 | 0.8875 | 0.4852 | 0.6274 |
| 0.52 (Train OOF 비용 최소) | 29 | 215 | 360 | 0.8792 | 0.4953 | 0.6336 |

`class_weight='balanced'`가 이미 연체 쪽에 4.16 / 0.57 ≈ 7.3배 가중치를 주고 있다. 그래서 비용 5:1의 최적 임계값이 0.5 근처(0.52)로 나왔다. 비용 비율이 바뀌면 `src/run_policy.py`의 `COST_FN`, `COST_FP`만 고쳐 다시 돌리면 된다.

**3구간 정책** (Train OOF로 정하고 Test에 적용)

| 구간 | 기준 | Test 고객 | 그중 실제 연체 | 연체율 |
|---|---|---|---|---|
| 승인 | P(연체) < 0.43 (연체자의 95%가 이 구간 밖에 있도록) | 1,473명 (73.7%) | 16명 | 1.1% |
| 보류 | 0.43 ≤ P < 0.78 → 심사역이 서류 추가 검토 | 293명 (14.6%) | 67명 | 22.9% |
| 거절 | P(연체) ≥ 0.78 (거절자의 70% 이상이 실제 연체자가 되도록) | 234명 (11.7%) | 157명 | 67.1% |

**목표는 Train OOF에서 맞췄고, Test에서는 조금 못 미친다.** Test 연체자 240명 중 승인 구간 밖에 있는 사람은 224명(93.3%, 목표 95%)이고, 거절 구간의 실제 연체 비율은 157/234 = 67.1%(목표 70%)다. 기준값은 Train으로 정했으니 처음 보는 데이터에서 몇 %p 벗어나는 것은 자연스럽다. 실제로 쓴다면 목표에 여유를 두고(예: 96%, 72%) 기준값을 정한다.

자동 승인된 1,473명의 연체율은 1.1%로 전체(12%)의 약 10분의 1이다. 애매한 14.6%만 사람이 보면 된다. 저장한 정책은 [models/policy.json](models/policy.json)이다.

![정책 임계값](figures/policy_threshold.png)

**성능과 예측 속도 중 무엇이 먼저인가**
- 대출 심사는 고객 한 명에 몇 ms\~수십 ms면 충분하고, 틀린 판정 1건의 비용(원금 손실)이 훨씬 크다. 그래서 **성능을 먼저** 본다.
- 성능이 비슷하면 빠르고 설명하기 쉬운 모델을 고른다. 이 과제의 최종 모델(로지스틱 회귀)은 성능도 가장 좋고 가장 단순하다.
- 아래는 CPU 스레드 1개로 잰 예측 시간이다(전처리 포함, [logs/classification.log](logs/classification.log)). 측정 당시 이 컴퓨터는 다른 작업으로 바빴다. 절대값은 실행할 때마다, 컴퓨터가 얼마나 바쁜지에 따라 크게 달라지고 몇 ms 차이인 모델끼리는 순서가 바뀌기도 한다. 그래서 "Random Forest가 다른 모델보다 몇 배 느리다" 정도의 큰 비교만 참고한다.
  - 로지스틱 회귀는 1명과 2,000명의 시간이 거의 같다. 계산은 곱셈 6번뿐이고, 시간 대부분이 Pipeline의 열 고르기·표 변환 같은 고정 비용이다.
  - 300그루를 모두 거치는 Random Forest가 가장 느렸다(1명 약 0.16초). 그래도 대출 심사에는 충분히 빠르다.

| 모델 | 1명 | 2,000명 |
|---|---|---|
| Logistic Regression | 11.66 ms | 9.7 ms |
| Decision Tree | 18.01 ms | 40.8 ms |
| Random Forest (300그루) | 162.25 ms | 872.7 ms |
| HistGradientBoosting | 28.05 ms | 55.6 ms |

### 비용 기준 결정 (Elkan 2001)

**이 방법은 어디서 왔나** (원 논문에서: Elkan 2001)

C. Elkan, "The Foundations of Cost-Sensitive Learning", *IJCAI* 2001. [저자 PDF](https://cseweb.ucsd.edu/~elkan/rescale.pdf)

> "it can be rational not to approve a large credit card transaction even if the transaction is most likely legitimate." (1절)

> "the recommended way of applying one of these methods in a domain with differing misclassification costs is to learn a classifier from the training set as given, and then to compute optimal decisions explicitly using the probability estimates given by the classifier." (Abstract)

- 풀이: 틀림의 비용이 다르면 "확률 0.5"가 아니라 "기대 비용이 작은 쪽"으로 판정해야 한다. 정답일 때 비용이 0이면, 연체 확률 p가 오탐 비용 ÷ (오탐 비용 + 미탐 비용)보다 크면 거절하는 것이 이득이다. 이 논문의 정리 1은 반대로, 학습 데이터에서 정상 고객의 수(또는 가중치)를 바꾸면 임계값 0.5가 다른 임계값과 같아진다는 공식을 준다. `class_weight`가 바로 이 "가중치 바꾸기"다.
- 이 과제의 숫자로 계산(손 계산, 로그에는 없음):
  1. 미탐 5, 오탐 1이면 이론적인 임계값은 1 ÷ (1 + 5) = 0.167이다. 이것은 **가중치 없이 학습한 정확한 확률** 기준이다.
  2. `class_weight='balanced'`는 정상 고객에 0.568, 연체 고객에 4.162의 가중치를 준다. 정상 쪽 상대 가중치는 0.568 ÷ 4.162 ≈ 0.137이고, 그만큼 오즈(P ÷ (1 − P))가 1 ÷ 0.137 ≈ 7.3배 커진다.
  3. 그래서 0.167(오즈 0.2)은 balanced 모델에서 오즈 0.2 × 7.3 ≈ 1.46, 확률 약 0.59에 해당한다.
  4. 실제로 Train OOF 비용으로 찾은 임계값은 0.52였다([logs/policy.log](logs/policy.log)). 0.59와 다른 것은 확률이 완벽하지 않고(규제 C = 0.01), 비용 곡선이 바닥 근처에서 평평하기 때문으로 보인다(OOF 비용: 0.50에서 1297, 0.52에서 1286). 이 저장소는 Elkan의 권고처럼 공식 대신 **데이터(OOF)로 임계값을 찾았다**.

### 계보에서 본 자리: 불균형·비용·평가

**④ 불균형·비용·평가: "몇 % 맞혔나"에서 "어떤 실수를 얼마나"로**
- 연체자는 적고(이 데이터 12%), 미탐과 오탐의 비용이 다르다. 그래서 정확도 대신 순서를 보는 AUC(Fawcett 2006), 적은 쪽을 늘리는 SMOTE(2002), 비용으로 임계값을 정하는 방법(Elkan 2001), 같은 비율로 나누는 층화 교차 검증(Kohavi 1995)이 함께 쓰인다.
- 이 과제: AUC로 모델을 고르고, `class_weight`와 SMOTE를 비교하고, 비용 5:1로 임계값 0.52와 승인/보류/거절 3구간을 정했다.
- 이 갈래의 논문 발췌는 각각 쓰인 곳에 있다: [교차 검증 (1995)](#교차-검증-1995), [SMOTE (2002)](#smote-2002), [ROC와 AUC (2006)](#roc와-auc-2006), [비용 기준 결정 (Elkan 2001)](#비용-기준-결정-elkan-2001).

## 모델 구조와 동작 원리

모델이 숫자를 어떻게 바꿔 답을 내는지, Test 고객 한 명(행 3220)을 따라가며 보였다. 이 고객은 59세, 연 소득 4,095만원, 소비 점수 90, 부채 비율 0.60, 카드 1장, 최근 6개월 연체 2회이고, 실제로 연체했다. 출처: [logs/explain_models.log](logs/explain_models.log), 코드: [src/explain_models.py](src/explain_models.py)

- 최종 모델, Random Forest, Ridge는 저장한 `models/*.joblib`을 그대로 읽었다.
- 저장하지 않은 결정 트리와 HistGradientBoosting은 같은 Train과 같은 파라미터로 다시 학습했다. Test AUC가 분류 결과와 같은지(0.9258, 0.9450) 확인했다.

### 1. 전처리: 원본 값 → 표준화 값

![전처리](figures/explain_preprocess.png)

`ColumnTransformer`가 숫자 열 6개를 골라 두 단계를 거친다.
1. `SimpleImputer`: 빈 값을 Train 중앙값으로 채운다. 이 고객은 빈 값이 없어 그대로다.
2. `StandardScaler`: (값 − Train 평균) ÷ Train 표준편차. 예를 들어 Train의 연체 횟수 평균은 0.506, 표준편차는 0.717이라 연체 2회는 (2 − 0.506) ÷ 0.717 ≈ **+2.08**이다. "평균보다 표준편차 2개만큼 많다"는 뜻이다.

표준화하면 단위가 다른 변수(만원, 회, 비율)를 같은 눈금으로 비교할 수 있다. 평균과 표준편차는 Train에서만 배운 값이다.

### 2. 선형 모델 (Ridge 회귀, 로지스틱 회귀): 가중합

![선형 모델](figures/explain_linear.png)

**Ridge 회귀**는 "계수 × 표준화 값"을 모두 더하고 절편을 더한다.

| 변수 | 계수 | × 표준화 값 | = 점수에 더해지는 양 |
|---|---|---|---|
| 연 소득 | 58.01 | −0.485 | −28.1 |
| 부채 비율 | −28.78 | +0.344 | −9.9 |
| 6개월 연체 횟수 | −35.87 | +2.084 | **−74.7** |
| 나이, 소비 점수, 카드 수 | 약 ±0.2 | | 합 −0.7 |

절편 375.3(Train 평균 점수) − 113.5 = 예상 신용 점수 **261.8**이다(실제 225점). 연체 2회가 점수를 75점 가까이 깎은 것이 가장 크다.

**로지스틱 회귀**(최종 모델)는 같은 모양의 가중합 z를 만든 뒤 0\~1 사이 확률로 바꾼다.
1. 가중합: z = 절편 −1.875 + (연체 +2.562) + (소득 +0.964) + (부채 +0.359) + (나머지 −0.018) = **1.991**
2. 시그모이드: P = 1 / (1 + e^(−1.99)) = **0.880**. z가 0이면 0.5, 클수록 1에 가까워진다.
3. 임계값: 0.880 ≥ 0.78이라 **거절** 구간이다([임계값과 승인/보류/거절 정책](#임계값과-승인보류거절-정책)).

모델이 학습한 것은 계수 6개와 절편 1개, 숫자 7개뿐이다. 그래서 판정 이유를 "연체 2회가 +2.56"처럼 그대로 설명할 수 있다.

#### 로지스틱 회귀 (1958)

**이 방법은 어디서 왔나** (원 논문에서: Cox 1958)

D. R. Cox, "The Regression Analysis of Binary Sequences", *JRSS-B* 20(2), 1958. [doi:10.1111/j.2517-6161.1958.tb00292.x](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x)

- 요약(원문 미확인이라 인용하지 않음): 결과가 0/1인 자료에서, 성공 확률의 로그 오즈 log(P / (1 − P))를 설명 변수의 선형식으로 놓고 계수를 추정하는 방법을 정리했다. 로지스틱 회귀의 대표적인 출발점으로 꼽힌다.
- 이 과제와 연결: 최종 모델은 log(P / (1 − P)) = z = 절편 + 계수 × 표준화 값이다. 고객 3220은 z = 1.99라 오즈가 e^1.99 ≈ 7.3, 확률은 7.3 / 8.3 ≈ 0.880이다.

#### 계보에서 본 자리: 통계 스코어카드

**② 통계 스코어카드: 과거 대출 기록으로 점수 공식을 만든다**
- Durand(1941, 미국 NBER 보고서)는 좋은 대출과 나쁜 대출 표본에 판별함수(변수의 가중합으로 두 집단을 가르는 공식)를 적용했다. 사람이 정하던 기준을 **데이터로 계산한 가중치**로 바꾼 것이다. (원문 확인 못 함. NBER 목차에서 부록 제목 "Application of the Method of Discriminant Functions to the Good- and Bad-Loan Samples"만 확인)
- 그 뒤 0/1 결과를 확률로 바로 모델링하는 로지스틱 회귀(Cox 1958)가 표준이 되었다. 변수마다 "몇 점 더하고 빼기"로 읽을 수 있는 점수표(스코어카드)가 된다.
- Ridge(1970), Lasso(1996)는 같은 선형 공식에 벌점을 더해 계수가 흔들리거나 쓸모없는 변수가 남는 문제를 줄였다.
- 이 과제: 최종 모델이 로지스틱 회귀(balanced, C = 0.01, L2 벌점)다. z = 절편 + Σ 계수 × 표준화 값이 바로 스코어카드의 점수다.

### 3. 결정 트리: 예/아니요 질문의 연속

![결정 트리](figures/explain_tree.png)

트리는 "연 소득 ≤ 4,310.5?" 같은 질문을 위에서부터 차례로 던진다. 질문과 기준값은 사람이 정하지 않았다. 학습할 때 연체와 정상을 가장 잘 가르는 변수와 기준값을 데이터에서 찾았다. 그림의 기준값은 표준화 값을 원래 단위로 되돌린 것이다.

그림의 상자 읽는 법: `samples`는 그 칸에 온 Train 고객 비율, `value`는 [정상, 연체] 비율(class_weight로 연체를 무겁게 센 값), `class`는 더 많은 쪽이다. 파란색일수록 연체 쪽이다.

고객 3220의 경로 (깊이 6):

| 단계 | 질문 | 고객 값 | 방향 |
|---|---|---|---|
| 1 | 연 소득 ≤ 4,310.5 | 4,095 | 예 |
| 2 | 6개월 연체 ≤ 0.5 | 2 | 아니요 |
| 3 | 부채 비율 ≤ 0.445 | 0.6 | 아니요 |
| 4 | 연 소득 ≤ 3,191.5 | 4,095 | 아니요 |
| 5 | 6개월 연체 ≤ 1.5 | 2 | 아니요 |
| 6 | 연 소득 ≤ 3,724.5 | 4,095 | 아니요 |

도착한 잎에는 Train 고객 44명이 모여 있고, 연체 확률은 **0.979**다(class_weight로 연체를 무겁게 센 비율). 트리 전체는 잎이 52개다. 잎 하나의 답이 "그 칸에 모인 Train 고객의 비율"이라, 칸이 작으면 우연에 크게 흔들린다(분산).

#### 결정 트리 (CART, 1984)

**이 방법은 어디서 왔나** (원 논문에서: Breiman 외 1984)

L. Breiman, J. Friedman, R. Olshen, C. Stone, *Classification and Regression Trees*, Wadsworth, 1984. [doi:10.1201/9781315139470](https://doi.org/10.1201/9781315139470)

- 요약(책이라 인용하지 않음): 데이터를 "변수 ≤ 기준값?" 질문으로 둘씩 나누기를 반복한다. 매번 불순도(지니 지수 등)가 가장 많이 줄어드는 질문을 고르고, 크게 키운 뒤 가지치기로 크기를 정한다. Scikit-learn의 `DecisionTreeClassifier`가 이 방식을 따른다.
- 이 과제와 연결: 뿌리의 지니 불순도는 0.5(class_weight로 반반), 첫 질문 뒤 두 칸은 0.395와 0.327로 줄었다([STUDY 9단계](STUDY.md#9단계-앙상블과-gridsearchcv)).

### 4. Random Forest: 트리 300그루의 평균

![Random Forest](figures/explain_forest.png)

트리마다 Train 데이터를 다르게 뽑고(부트스트랩), 질문마다 변수를 일부만 보게 해서 300그루를 키운다. 고객 3220에 대해 트리 한 그루가 낸 확률은 0.00부터 1.00까지 흩어졌다. 300그루 중 288그루가 0.5 이상이라고 봤고, 평균은 **0.893**이다. 이 평균이 `predict_proba` 값과 같다. 한 그루의 우연한 실수는 평균에서 묻힌다.

원 논문의 발췌는 [앙상블과 특징 중요도](#앙상블과-특징-중요도) 절 끝의 [배깅 (1996)](#배깅-1996)과 [Random Forest (2001)](#random-forest-2001)에 있다.

### 5. HistGradientBoosting: 트리를 차례로 더해 고치기

![HistGradientBoosting](figures/explain_boosting.png)

깊이 2짜리 작은 트리를 100번 더한다. 트리마다 "지금까지의 예측이 틀린 만큼"을 학습하고, 그 답의 0.1배(learning_rate)만 점수에 더한다.

| 더한 트리 수 | 1 | 10 | 50 | 100 |
|---|---|---|---|---|
| 고객 3220의 P(연체) | 0.537 | 0.661 | 0.827 | **0.871** |
| Test log loss (전체 고객의 오차) | 0.654 | 0.477 | 0.319 | 0.297 |

학습률 0.1이라 첫 트리 답의 10%만 더해져 아직 0.537이다. 작은 걸음을 쌓을수록 이 고객의 확률이 연체 쪽으로 고쳐지고, 전체 고객의 오차도 줄어든다. Random Forest가 "따로 키워 평균"이라면, 부스팅은 "앞 트리의 실수를 다음 트리가 고친다".

| 모델 | 고객 3220의 P(연체) | 정책 (최종 모델 기준) |
|---|---|---|
| 로지스틱 회귀 (최종) | 0.880 | 거절 |
| 결정 트리 | 0.979 | - |
| Random Forest | 0.893 | - |
| HistGradientBoosting | 0.871 | - |

#### 그래디언트 부스팅 (2001)

**이 방법은 어디서 왔나** (원 논문에서: Friedman 2001)

J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics* 29(5), pp. 1189–1232, 2001. [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451) (Project Euclid 공개본)

> "Function estimation/approximation is viewed from the perspective of numerical optimization in function space, rather than parameter space." (p.1189, 초록)

> "gradient boosting on squared-error loss produces the usual stagewise approach of iteratively fitting the current residuals." (p.1194, 4.1절)

> "Each update is simply scaled by the value of the "learning rate" parameter ν." (p.1203, 5절)

- 풀이: 함수를 찾는 문제를 "함수 공간에서의 경사 하강"으로 보았다. 지금까지의 예측에서 손실이 가장 빨리 줄어드는 방향(음의 기울기)을 새 트리로 맞춘다. 제곱 오차라면 그 방향이 바로 잔차(정답 − 지금 예측)라서, "남은 오차를 다음 트리가 맞히기"가 된다. 새 트리는 학습률 ν만큼만 줄여서 더한다. 같은 5절에서 ν를 줄이면 필요한 트리 수가 늘어난다고 적었다(둘을 함께 정해야 한다).
- 이 과제와 연결: 깊이 2 트리 100개, 학습률 0.1. 고객 3220의 확률이 0.537 → 0.661 → 0.827 → 0.871로, Test log loss가 0.654 → 0.297로 차례로 고쳐졌다.

### 계보에서 본 자리: 트리와 앙상블

**③ 트리·앙상블: 공식 대신 질문을 쌓는다**
- CART(1984)는 "연 소득 ≤ 4,310.5?" 같은 질문을 데이터로 골라 나무 모양으로 쌓는다. 곡선 경계나 변수끼리의 조합(소득이 낮을 **때만** 부채가 위험)을 사람이 지정하지 않아도 찾는다.
- 트리 하나는 흔들림이 커서, 여러 그루를 평균 내는 배깅(1996)과 Random Forest(2001), 앞 트리의 잔차를 고치는 부스팅(2001)이 나왔다.
- 2016\~2018년에는 부스팅을 빠르고 크게 돌리는 라이브러리(XGBoost, LightGBM, CatBoost)가 나와 표 데이터 대회와 실무의 기본 도구가 되었다.
- 이 과제: 결정 트리, Random Forest, HistGradientBoosting(LightGBM 방식)을 GridSearchCV로 튜닝했고 XGBoost는 비교 실험에서만 썼다.
- 이 갈래의 원 논문 발췌: [결정 트리 (CART, 1984)](#결정-트리-cart-1984), [배깅 (1996)](#배깅-1996), [Random Forest (2001)](#random-forest-2001), [그래디언트 부스팅 (2001)](#그래디언트-부스팅-2001), [히스토그램 방식 부스팅 (LightGBM, 2017)](#히스토그램-방식-부스팅-lightgbm-2017), [XGBoost (2016, 비교 실험에서만 사용)](#xgboost-2016-비교-실험에서만-사용).

## 실제 프레임워크와 비교

이 저장소에서 직접 만든 것과, 실제로 많이 쓰는 라이브러리를 같은 데이터로 비교했다. 출처: [logs/compare_frameworks.log](logs/compare_frameworks.log), 코드: [src/compare_frameworks.py](src/compare_frameworks.py)

**실행 방법**: XGBoost는 명세가 허용한 선택 라이브러리다. 핵심 파이프라인에서는 쓰지 않고 이 비교 실험에서만 쓴다. 버전(2.1.4)은 `pyproject.toml`의 선택 그룹 `compare`와 `requirements.txt`에 적었다.

```bash
uv run --extra compare python src/compare_frameworks.py
```

- `--extra compare` 없이 실행하면 XGBoost 줄만 건너뛴다. pip은 `requirements.txt`에 이미 들어 있다.
- macOS에서 XGBoost는 OpenMP(`libomp`)가 필요하다. Homebrew `libomp`가 없는 이 컴퓨터에서는 스크립트가 scikit-learn 휠에 들어 있는 `libomp`를 쓰도록 한 번 다시 실행한다(`DYLD_LIBRARY_PATH`).
- 최신 XGBoost 3.x는 이 `libomp`와 버전이 맞지 않아, 2.1.4로 고정했다.
- 기존 결과 로그와 수치는 바꾸지 않는다. 이 스크립트는 자기 로그와 `results/compare_frameworks.json`만 쓴다.

### 1. 직접 만든 변환기 vs Scikit-learn 내장 변환기

| | 직접 만든 `FinanceFeatureEngineer` | 내장 `FunctionTransformer(add_features)` |
|---|---|---|
| 출력 | 같다 (열 10개, `equals` True) | 같다 |
| 2,000행 변환 시간 | 6.75 ms | 5.94 ms |
| 하이퍼파라미터 | `add_age_group`을 `get_params`로 노출 → GridSearchCV로 켜고 끌 수 있다 | 함수 인자는 `kw_args`로 넘겨야 한다 |
| 열 이름 (`get_feature_names_out`) | 직접 정의했다 | `feature_names_out`을 따로 주지 않으면 에러(`AttributeError`) |

계산 자체는 똑같고 속도도 비슷하다(1 ms 안팎의 차이는 실행마다 바뀐다). 차이는 "Scikit-learn의 약속"(`get_params`, `fit`이 `self` 반환, 배운 값은 `_`로 끝나는 이름, `get_feature_names_out`)을 얼마나 지키느냐다. 약속을 다 지키면 Pipeline, GridSearchCV, `clone` 안에서 내장 변환기와 똑같이 쓸 수 있다.

### 2. 규칙 기반 베이스라인 vs 머신러닝

| | 규칙 기반 (`src/baseline.py`) | 머신러닝 |
|---|---|---|
| 기준값을 누가 정하나 | 사람이 상식으로 (예: 연 소득 < 2,500) | 데이터에서 찾는다 (예: 결정 트리의 연 소득 ≤ 4,310.5, 로지스틱 회귀 계수 −1.99) |
| 출력 | 0/1만 (확률 없음) | 0\~1 연체 확률 → 임계값을 비용에 맞게 조정 가능 |
| 틀린 규칙 | 스스로 못 고친다 (R6 과소비 규칙: 81명 거절, 1명만 맞힘) | 쓸모없는 변수는 계수·중요도가 0 근처가 된다 |
| Test 성능 | F1 0.5125, AUC 0.8419 | 로지스틱 회귀 F1 0.6274, AUC 0.9505 |
| 장점 | 설명이 쉽고, 학습 데이터가 없어도 만든다 | 변수 조합과 기준값을 자동으로 정확하게 찾는다 |

### 3. Pipeline이 fit/transform 때 실제로 하는 일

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

### 4. Scikit-learn의 트리 앙상블 vs XGBoost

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

#### 히스토그램 방식 부스팅 (LightGBM, 2017)

**이 방법은 어디서 왔나** (원 논문에서: Ke 외 2017)

G. Ke 외, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", *NeurIPS* 2017. [논문 PDF](https://papers.nips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)

> "histogram-based algorithm buckets continuous feature values into discrete bins and uses these bins to construct feature histograms during training." (2.1절)

> "It costs O(#data× #feature) for histogram building and O(#bin× #feature) for split point finding." (2.1절)

- 풀이: 값을 정렬해 모든 경계를 시험하는 대신, 값을 몇백 개 구간(bin)으로 묶고 구간 경계만 시험한다. 기준값 찾기의 비용이 "데이터 수"가 아니라 "구간 수"에 비례하게 된다.
- 이 과제와 연결: Scikit-learn의 `HistGradientBoostingClassifier`가 이 방식이다(최대 255구간). 이 저장소는 LightGBM 라이브러리는 쓰지 않고, 같은 방식의 sklearn 구현만 썼다. 1만 건에서는 속도 이점이 측정 잡음에 묻혔다(위 표).

#### XGBoost (2016, 비교 실험에서만 사용)

**이 방법은 어디서 왔나** (원 논문에서: Chen & Guestrin 2016)

T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System", *KDD* 2016. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)

> "We propose a novel sparsity-aware algorithm for sparse data and weighted quantile sketch for approximate tree learning." (Abstract)

> "An example will be classified into the default direction when the feature needed for the split is missing." (그림 4 설명, 3.4절)

- 풀이: 그래디언트 부스팅(Friedman 2001)을 크게, 빠르게 돌리도록 만든 시스템이다. 빈 값이 있는 고객은 학습 때 정해 둔 "기본 방향"으로 보낸다. 값을 전부 정렬하지 않고 후보 경계 몇 개만 시험하는 근사 방법도 넣었다. 같은 논문 1절은 2015년 Kaggle 우승 풀이 29개 중 17개가 XGBoost를 썼다고 적었다.
- 이 과제와 연결: 위 표에서 XGBoost 2.1.4는 학습 0.049초로 가장 빨랐고, 빈 값(NaN)을 넣어도 그대로 학습·예측했다. 이것이 위 두 문장의 "기본 방향"과 "근사 분할"이다. Test AUC(0.9453)는 sklearn 부스팅 둘(0.9463, 0.9450)과 사실상 같았다.

### 5. 딥러닝 프레임워크(PyTorch 등)와의 관계

- 로지스틱 회귀는 **입력 6개, 출력 1개, 시그모이드를 쓰는 신경망 뉴런 하나**와 같은 식이다(z = w·x + b, P = σ(z)).
- 차이는 학습 방법이다. Scikit-learn `LogisticRegression`은 데이터 8,000건 전체를 한 번에 보고 lbfgs라는 최적화 방법으로 정답에 가까운 계수를 바로 찾는다.
- PyTorch로 만들면 손실 함수, 미니배치 반복, 학습률, 에폭을 직접 정하고, 기울기는 autograd가 계산한다. 층을 여러 개 쌓을 수 있고 GPU를 쓸 수 있다.
- 이 데이터(표 형태, 1만 건, 선형 관계)에서는 층을 쌓아도 얻을 것이 거의 없다. 로지스틱 회귀가 이미 가장 높은 AUC였다. 딥러닝은 이미지·문장처럼 사람이 변수를 정하기 어려운 데이터에서 강하다. 표 데이터에서는 지금도 트리 앙상블(XGBoost, LightGBM)과 선형 모델이 흔히 쓰인다. 같은 조건으로 다시 비교한 연구(Grinsztajn 외 2022, Shwartz-Ziv & Armon 2022)의 숫자는 [신용 평가와 표 데이터 분류의 계보](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)에 있다.

## 신용 평가와 표 데이터 분류의 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "이 고객에게 돈을 빌려줘도 될까?"라는 문제를 예전에는 어떻게 풀었고(사람의 규칙 → 통계 공식 → 트리·앙상블 → 딥러닝), 이 과제가 쓰는 방법이 그 흐름의 어디에 있는지, 그리고 공개 비교 연구의 숫자가 이 과제의 결과(로지스틱 회귀가 1등)와 어떻게 이어지는지.

![신용 평가와 표 데이터 분류의 계보](figures/credit_lineage.png)

*그림: 가로 위치는 발표 순서다(연도에 비례하지 않음). 정확한 연도는 상자 안 숫자를 본다. 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술, 파란 상자는 여러 방법을 같은 데이터로 비교한 연구다. 실선은 앞 방법을 직접 고치거나 넓힌 관계, 점선은 생각을 물려받거나 비교한 관계다. 대표적인 연결만 그렸다. 그림은 `uv run python src/plot_lineage.py`로 다시 만든다(데이터·학습 없이 그림만 그린다).*

**이 과제는 계보의 거의 모든 갈래를 한 번씩 밟는다.** 베이스라인(①)은 가장 오래된 방식인 사람의 규칙이고, 최종 모델(②)은 신용 평가에서 지금도 가장 널리 쓰이는 로지스틱 회귀다. 비교 모델(③)은 1984\~2017년의 트리·앙상블이고, 불균형·임계값 처리(④)는 2000년대 초 연구다. ⑤의 표 데이터 딥러닝은 쓰지 않았다. 그 이유가 ⑤의 비교 연구에 있다. ①\~④는 그 방법을 설명한 절에서 이미 읽었을 것이다. 각 방법의 원 논문 인용도 그 절에 함께 있으므로, 여기서는 한눈에 보는 요약과 계보에만 필요한 논문을 더한다.

### 1. 갈래마다 무엇이 바뀌었나

| 갈래 | 한 줄 요약 | 자세히 (이 문서 안) |
|---|---|---|
| ① 전문가 규칙 | 사람이 경험으로 기준을 정한다. 이 과제의 베이스라인 | [성능 비교 리포트 끝](#계보에서-본-자리-전문가-규칙) |
| ② 통계 스코어카드 | 과거 대출 기록으로 가중치를 계산한다(판별함수 1941, 로지스틱 회귀 1958, Ridge 1970, Lasso 1996). 이 과제의 최종 모델 | [모델 구조 2. 선형 모델](#계보에서-본-자리-통계-스코어카드) |
| ③ 트리·앙상블 | 공식 대신 질문을 쌓고, 여러 그루를 합친다(1984\~2018). 이 과제의 비교 모델 | [모델 구조 끝](#계보에서-본-자리-트리와-앙상블) |
| ④ 불균형·비용·평가 | "몇 % 맞혔나"에서 "어떤 실수를 얼마나"로(1995\~2006). 이 과제의 SMOTE, AUC, 임계값 | [임계값과 정책](#계보에서-본-자리-불균형비용평가) |
| ⑤ 표 데이터 딥러닝 | 신경망이 트리를 이겼나? 이 과제에서는 쓰지 않았다 | 바로 아래 |

**⑤ 표 데이터 딥러닝과 비교 연구: 신경망이 트리를 이겼나?**
- TabNet(2019), FT-Transformer(2021), TabPFN(2023)처럼 표 데이터 전용 신경망이 나왔다.
- 같은 조건에서 다시 비교한 연구들(Shwartz-Ziv & Armon 2021, Grinsztajn 외 2022)은 보통 크기의 표 데이터에서는 **트리 앙상블이 여전히 강하다**고 보고했다. 신용 평가 쪽 비교(Lessmann 외 2015)에서는 앙상블이 대체로 1등이지만 로지스틱 회귀와의 차이는 데이터마다 크게 달랐다.
- 이 과제: 딥러닝은 쓰지 않았다. 아래 숫자처럼 이 데이터는 선형 모델이 이미 한계 근처라 얻을 것이 없기 때문이다.

### 2. 원문에서 확인한 핵심 문장

**S. Lessmann, B. Baesens, H.-V. Seow, L. C. Thomas, "Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research", *European Journal of Operational Research* 247(1), pp. 124–136, 2015.** [doi:10.1016/j.ejor.2015.05.030](https://doi.org/10.1016/j.ejor.2015.05.030) · 확인한 사본: [작업 논문판 "A ten-year update" (Edinburgh Credit Research Centre)](https://crc.business-school.ed.ac.uk/sites/crc/files/2023-10/Benchmarking-State-of-the-Art-Classification-Algorithms-for-Credit-Scoring-Lessmann-Seow-Baesens-and-Thomas.pdf). 아래 쪽 번호와 숫자는 이 작업 논문판 기준이고, 학술지판과 조금 다를 수 있다.

> "The most popular approach in credit scoring is logistic regression (LR)." (3.1절, p.14)

> "In six out of seven data sets, the overall best performing classifier belongs to the ensemble family." (5.1절, p.31)

> "Regulatory frameworks and organization acceptance constrain and sometimes prohibit the use of advance scoring today" (6절, p.44, 문장 앞부분)

→ 신용 데이터 7개에 분류기 41개를 같은 방법으로 비교했다. 정확도만 보면 앙상블이 대체로 낫지만, 실무에서는 규제와 설명 요구 때문에 로지스틱 회귀 스코어카드를 계속 쓴다는 긴장이 있다. 이 과제가 최종 모델로 로지스틱 회귀를 고르고, 후속 A5-2에서 Random Forest를 SHAP으로 설명하는 흐름과 같다.

**L. Grinsztajn, E. Oyallon, G. Varoquaux, "Why do tree-based models still outperform deep learning on tabular data?", 2022.** [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)

> "Results show that tree-based models remain state-of-the-art on medium-sized data (∼10K samples) even without accounting for their superior speed." (Abstract)

> "a close score for these two types of models indicates that we might already be close to the best achievable score." (3.1절 "Not too easy", p.3)

→ 첫 문장: 약 1만 건 규모 표 데이터 45개에서 트리 앙상블이 신경망보다 나았다. 이 과제 데이터도 1만 건이다. 둘째 문장은 벤치마크에서 **너무 쉬운 데이터를 뺀 기준**의 이유다. 기본 로지스틱 회귀의 점수가 기본 HistGradientBoosting·ResNet의 점수와 5% 안으로 가까우면 뺐다. 로지스틱 회귀와 트리 모델의 점수가 비슷하면 이미 도달할 수 있는 최고 점수 근처일 수 있다는 것이다. 같은 절에서 인공(artificial) 데이터도 뺐다.

**R. Shwartz-Ziv, A. Armon, "Tabular data: Deep learning is not all you need", *Information Fusion* 81, pp. 84–90, 2022.** [arXiv:2106.03253](https://arxiv.org/abs/2106.03253) (arXiv 2021년판. 그림에는 2021로 적었다)

> "Our study shows that XGBoost outperforms these deep models across the datasets, including the datasets used in the papers that proposed the deep models." (Abstract)

→ 딥러닝 논문들이 쓴 데이터에서도, 다시 같은 조건으로 튜닝하면 XGBoost가 더 나았다. 다만 XGBoost와 딥러닝 모델을 **섞은 앙상블**이 가장 좋았다(아래 표).

### 3. 숫자로 본 흐름

**(가) 신용 데이터 7개 비교: Lessmann 외 2015, 작업 논문판 표 5·6의 AUC** (교차 검증 평균. AC·GC는 UCI 공개 데이터, GMC는 Kaggle "Give Me Some Credit")

| 데이터 (건수, 변수 수, 불량 비율) | 로지스틱 회귀 | CART 트리 1개 | Random Forest | 부스팅 (SGB) | 신경망 (ANN) | 최고 앙상블 (HCES-Bag) |
|---|---|---|---|---|---|---|
| AC 호주 신용 (690, 14, 44.5%) | **.931** | .856 | **.931** | .928 | .926 | .933 |
| GC 독일 신용 (1,000, 20, 30.0%) | .784 | .706 | .789 | .751 | .791 | **.801** |
| GMC (150,000, 12, 6.7%) | .693 | .797 | .864 | .860 | .859 | **.865** |
| 참고: 이 과제 (10,000, 6, 12.0%), Test AUC | **.9505** | .9258 (튜닝) | .9427 | .9450 (HGB) | - | - |

- 트리 1개(CART)는 AC·GC에서 가장 낮고, 세 데이터 모두에서 Random Forest·부스팅보다 0.04\~0.08 낮다. 앙상블로 묶으면 크게 오른다. 이 과제에서도 결정 트리 0.9258 → Random Forest 0.9427로 같은 방향이다.
- 로지스틱 회귀와 앙상블의 차이는 데이터마다 0.00(AC)부터 0.17(GMC)까지 크게 다르다. 이 과제는 AC처럼 **차이가 없거나 로지스틱 회귀가 앞서는** 쪽이다.

**(나) 은행·통신 고객 이탈 데이터: Shwartz-Ziv & Armon 2022, 표 2** (교차 엔트로피 × 100, 낮을수록 좋음, 4번 실행 평균 ± 표준오차)

| 모델 | Shrutime (은행 고객 이탈, 10k건, 변수 11) | Blastchar (통신 고객 이탈, 7k건, 변수 20) |
|---|---|---|
| XGBoost | 13.82 ± 0.19 | 20.39 ± 0.21 |
| TabNet | 14.94 ± 0.13 | 23.72 ± 0.19 |
| NODE | 14.61 ± 0.10 | 21.40 ± 0.25 |
| DNF-Net | 16.8 ± 0.09 | 27.91 ± 0.17 |
| 1D-CNN | 15.31 ± 0.16 | 24.68 ± 0.22 |
| 딥러닝 모델 + XGBoost 앙상블 | **13.10 ± 0.15** | **20.18 ± 0.16** |

같은 논문 표 3에서, 각 모델이 자기 논문에 없던 데이터에서 그 데이터의 최고 모델보다 평균 몇 % 나빴는지는 XGBoost 3.34%, TabNet 10.51%, 딥러닝+XGBoost 앙상블 2.32%였다.

**(다) 큰 표 데이터: Gorishniy 외 2021(FT-Transformer), 표 4의 튜닝한 모델** (정확도, 높을수록 좋음)

| 모델 | Adult (소득 5만 달러 초과 예측, 48,842건) | Higgs (98,050건) |
|---|---|---|
| XGBoost | 0.872 | 0.728 |
| CatBoost | **0.874** | 0.729 |
| ResNet | 0.857 | **0.731** |
| FT-Transformer | 0.860 | **0.731** |

Y. Gorishniy 외, "Revisiting Deep Learning Models for Tabular Data", *NeurIPS* 2021. [arXiv:2106.11959](https://arxiv.org/abs/2106.11959). 이 논문은 11개 데이터 중 다수에서 FT-Transformer가 나았지만, 튜닝하면 California Housing, Adult, Yahoo 세 데이터에서는 부스팅이 앞섰다고 적었다(4.5절). 초록의 결론은 "there is still no universally superior solution"(GBDT와 딥러닝 사이에 늘 이기는 쪽은 아직 없다)이다.

### 4. 이 과제의 결과와 연결

- **이 데이터는 Grinsztajn 외의 기준으로 "너무 쉬운" 데이터다.** 로지스틱 회귀 Test AUC 0.9505와 HistGradientBoosting 0.9450의 차이는 (0.9505 − 0.9450) ÷ 0.9505 ≈ 0.6%로 5%보다 훨씬 작다(그들은 기본값 모델의 정확도로 비교했고, 이 숫자는 튜닝한 모델의 AUC라 기준이 완전히 같지는 않다). 게다가 명세 코드로 만든 인공 데이터라 그들의 벤치마크에는 아예 들어가지 못한다.
- **"이미 최고 점수 근처"라는 해석은 이 과제의 다른 숫자와도 맞는다.** 회귀 잔차 표준편차 30.1이 생성 노이즈 30과 같았고, Learning Curve에서 로지스틱 회귀의 검증 AUC가 2,560건부터 0.953\~0.954에 멈췄다([보너스 3](#보너스-3-learning-curve-분석)). 정답 공식이 선형이라 트리가 찾을 곡선·조합 효과가 없다.
- **트리가 강한 이유가 이 데이터에는 없다.** Grinsztajn 외는 트리가 강한 이유로 정답 함수가 불규칙한 것, 쓸모없는 변수가 섞인 것, 변수 축 방향이 의미 있는 것을 들었다. 이 데이터에는 쓸모없는 변수 3개(나이, 소비 점수, 카드 수)는 있지만, 정답 경계는 "소득·연체·부채의 가중합 < 기준"이라는 비스듬한 직선이다. 축에 나란한 질문만 하는 트리는 이 경계를 계단으로 흉내 내야 한다.
- **실제 신용 데이터라면 결과가 달라질 수 있다.** 위 (가) 표의 GMC처럼 로지스틱 회귀가 앙상블보다 0.17 낮은 데이터도 있다. 이 과제의 "로지스틱 회귀가 1등"은 데이터 생성 방식 때문이고, 일반적인 결론이 아니다.

## 이 과제의 한계와 후속·현대 방법

| 이 과제의 한계 (숫자) | 후속·현대 방법 | 대표 모델·연구 | 정직한 한계 |
|---|---|---|---|
| 정답이 선형 공식이라 트리·앙상블이 이길 여지가 없다 (LR 0.9505 > HGB 0.9450 > RF 0.9427) | 비선형·상호작용이 있는 실제 신용 데이터에서 부스팅 라이브러리 | XGBoost, LightGBM, CatBoost (Prokhorenkova 외 2018: 범주형 변수 처리와 "ordered boosting") | 이 데이터에서는 이점이 측정되지 않는다. XGBoost도 AUC 0.9453로 같았다 |
| 범주형 변수가 없다 (대치·원-핫 단계는 점검용 `age_group`으로만 확인) | 범주형 변수를 그대로 다루는 부스팅 | CatBoost | 이 과제의 6개 변수는 모두 수치형이라 비교할 거리가 없다 |
| 표 데이터 신경망을 시험하지 않았다 | 표 전용 신경망, 미리 학습한 Transformer | TabNet (Arik & Pfister, arXiv 2019, 학회판 2021), FT-Transformer (Gorishniy 외 2021), TabPFN (Hollmann 외 2023) | 위 비교 연구에서 1만 건 규모는 트리가 대체로 앞섰다. TabPFN 첫 판(ICLR 2023)은 학습 데이터 1,000건 이하를 대상으로 해, Train 8,000건인 이 과제에는 그대로 맞지 않는다 |
| 설명 요구 (규제) | 복잡한 모델의 판정을 변수별 기여로 나누기 | SHAP 등 (후속 과제 A5-2에서 다룬다) | 설명 방법이 모델을 단순하게 만들지는 않는다. 이 데이터에서는 로지스틱 회귀 계수가 이미 설명이다 |
| `class_weight='balanced'` 확률은 실제 연체 확률보다 위로 치우쳐 있다 (Test 연체율 12%인데 임계값 0.5에서 439명을 연체로 판정) | 확률 보정, 또는 가중치 없는 모델 + 비용 기준 임계값 | Elkan 2001의 권고, scikit-learn `CalibratedClassifierCV` | 이 저장소는 순서(AUC)와 OOF로 정한 임계값만 쓰므로 판정에는 문제가 없지만, "P(연체) = 0.9"를 그대로 90%로 읽으면 안 된다 |

TabNet, TabPFN 원문(초록)도 확인했다. TabNet: S. Ö. Arik, T. Pfister, "TabNet: Attentive Interpretable Tabular Learning", *AAAI* 2021 ([arXiv:1908.07442](https://arxiv.org/abs/1908.07442), 2019년 처음 공개. 그림에는 2019로 적었다). TabPFN: N. Hollmann 외, "TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second", *ICLR* 2023 ([arXiv:2207.01848](https://arxiv.org/abs/2207.01848)). 초록은 "up to 1 000 training data points"인 데이터를 대상으로 했다고 적었다. CatBoost: L. Prokhorenkova 외, "CatBoost: unbiased boosting with categorical features", *NeurIPS* 2018 ([arXiv:1706.09516](https://arxiv.org/abs/1706.09516)). 초록은 "ordered boosting"과 범주형 변수 처리 방법을 핵심으로 들었다.

## 핵심 개념

이 과제에 나오는 개념을 한 줄 뜻과 이 데이터의 실제 숫자로 정리했다. 처음부터 차근차근 배우려면 오른쪽 링크의 [STUDY.md](STUDY.md) 단계를 순서대로 읽는다. 원래 아이디어가 처음 나온 논문은 각 방법을 설명한 절에 붙어 있고, 목록은 바로 아래 [관련 논문 (색인)](#관련-논문)에 있다.

| 개념 | 한 줄 뜻 | 이 과제의 숫자 | 자세히 |
|---|---|---|---|
| 지도 학습 | 문제(고객 정보)와 정답(점수, 연체 여부)을 함께 보여 주고 관계를 배우게 한다 | 고객 10,000명, 입력 6개 | [STUDY 1단계](STUDY.md#1단계-지도-학습과-두-가지-문제-회귀-분류) |
| 회귀 vs 분류 | 숫자를 맞히면 회귀, 범주를 맞히면 분류 | 신용 점수(0\~1000) vs 연체 여부(0/1) | [STUDY 1단계](STUDY.md#1단계-지도-학습과-두-가지-문제-회귀-분류) |
| 학습/테스트 분할 | 공부용과 마지막 시험용을 나눈다. 시험지는 끝까지 보지 않는다 | Train 8,000명, Test 2,000명 (층화, seed 42) | [STUDY 4단계](STUDY.md#4단계-traintest-분할과-교차검증) |
| 교차 검증 (k-fold) | Train을 k조각으로 나눠 돌아가며 1조각으로 쪽지시험 | 5-fold: 6,400명으로 학습, 1,600명으로 검증 × 5번 | [STUDY 4단계](STUDY.md#4단계-traintest-분할과-교차검증) |
| 데이터 누수 | 시험 문제나 정답이 공부에 섞여 들어가는 것 | `credit_score`를 분류 입력에서 뺐다 | [STUDY 5단계](STUDY.md#5단계-전처리-파이프라인과-데이터-누수) |
| 결측치 대치, 스케일링, 원-핫 | 빈칸 채우기, 눈금 맞추기, 범주를 0/1 칸으로 | 연체 2회 → (2 − 0.506) ÷ 0.717 ≈ +2.08 | [STUDY 5단계](STUDY.md#5단계-전처리-파이프라인과-데이터-누수) |
| Pipeline, ColumnTransformer | 전처리와 모델을 한 덩어리로 묶어 fit은 학습 부분에서만 하게 한다 | fold마다 fit(6,400행), transform(1,600행) | [STUDY 5단계](STUDY.md#5단계-전처리-파이프라인과-데이터-누수) |
| 선형 회귀 (최소제곱) | 오차 제곱의 합이 가장 작은 직선(평면)을 고른다 | Ridge RMSE 30.13 ≈ 노이즈 30 | [STUDY 6단계](STUDY.md#6단계-회귀-지표와-규제-ridge-lasso) |
| Ridge, Lasso (규제) | 계수를 크게 쓰면 벌점. Ridge는 골고루 줄이고 Lasso는 0으로 만든다 | Lasso α = 1에서 계수 3개가 정확히 0 | [STUDY 6단계](STUDY.md#6단계-회귀-지표와-규제-ridge-lasso) |
| RMSE, MAE, R² | 평균 몇 점 틀리나, 큰 실수에 벌점, 평균으로 찍는 것보다 얼마나 나은가 | RMSE 30.13, MAE 23.93, R² 0.861 | [STUDY 6단계](STUDY.md#6단계-회귀-지표와-규제-ridge-lasso) |
| 로지스틱 회귀 | 가중합 z를 시그모이드에 넣어 0\~1 확률로 바꾼다 | 고객 3220: z 1.99 → P 0.880 | [STUDY 7단계](STUDY.md#7단계-분류-지표-혼동-행렬-f1-roc-auc) |
| 혼동 행렬, Precision, Recall, F1 | 맞힌 것과 틀린 것을 네 칸으로 세고, 그 칸으로 비율을 만든다 | 최종 모델 Recall 0.8875, Precision 0.4852, F1 0.6274 | [STUDY 7단계](STUDY.md#7단계-분류-지표-혼동-행렬-f1-roc-auc) |
| ROC, AUC | 임계값을 바꿔 가며 그린 곡선의 넓이 = 연체자를 정상보다 위험하게 볼 확률 | 최종 모델 Test AUC 0.9505 | [STUDY 7단계](STUDY.md#7단계-분류-지표-혼동-행렬-f1-roc-auc) |
| 불균형 데이터 (class_weight, SMOTE) | 적은 쪽을 무겁게 세거나, 적은 쪽 가짜 예를 만들어 수를 맞춘다 | 연체 가중치 4.16, 정상 0.57 | [STUDY 8단계](STUDY.md#8단계-불균형-처리-class_weight-smote) |
| 결정 트리 (불순도) | 섞인 정도(지니 불순도)가 가장 많이 줄어드는 질문으로 나눈다 | 첫 질문: 연 소득 ≤ 4,310.5 | [STUDY 9단계](STUDY.md#9단계-앙상블과-gridsearchcv) |
| 배깅, Random Forest | 데이터를 다르게 뽑아 키운 트리 여러 그루의 평균 | 300그루 평균 0.893 (고객 3220) | [STUDY 9단계](STUDY.md#9단계-앙상블과-gridsearchcv) |
| 부스팅, HistGradientBoosting | 앞 트리가 틀린 만큼을 다음 트리가 조금씩 고친다 | 트리 1개 0.537 → 100개 0.871 | [STUDY 9단계](STUDY.md#9단계-앙상블과-gridsearchcv) |
| 편향과 분산 | 너무 단순해서 생기는 오차와, 데이터에 따라 흔들려서 생기는 오차 | 깊이 제한 없는 트리 CV AUC 0.74 → 포레스트 0.94 | [STUDY 9단계](STUDY.md#9단계-앙상블과-gridsearchcv) |
| 하이퍼파라미터 탐색 | 사람이 정하는 설정(깊이, C 등) 후보를 교차 검증으로 채점해 고른다 | RF 60조합 × 5 fold | [STUDY 9단계](STUDY.md#9단계-앙상블과-gridsearchcv) |
| 임계값과 비용 | 확률을 판정으로 바꾸는 기준. 틀림의 비용이 다르면 기준도 옮긴다 | 비용 5:1 → 임계값 0.52 | [STUDY 10단계](STUDY.md#10단계-임계값과-승인보류거절-정책) |
| 학습 곡선 | 학습 데이터를 늘리며 학습 점수와 검증 점수를 비교한다 | 두 곡선이 붙어 있음 → 데이터를 더 모아도 거의 안 오른다 | [STUDY 11단계](STUDY.md#11단계-보너스-custom-transformer-learning-curve) |

## 관련 논문

이 과제에서 쓴 방법이 처음 제안된 논문의 목록이다. 핵심 문장과 풀이는 오른쪽 끝 열의 링크, 즉 그 방법을 처음 설명하는 절 바로 뒤에 있다. 인용문은 원문 PDF에서 직접 확인한 문장만 짧게 옮겼다. 원문을 직접 확인하지 못한 논문은 인용 없이 요약만 적었다. 이 방법들이 신용 평가의 긴 흐름에서 어디쯤인지는 [신용 평가와 표 데이터 분류의 계보](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)에 있다.

| 방법 | 코드 위치 | 원 논문 | 원문 확인 | 발췌가 있는 곳 |
|---|---|---|---|---|
| Ridge 회귀 | `Ridge` ([src/run_regression.py](src/run_regression.py)), 로지스틱 회귀의 L2 벌점(C) | Hoerl & Kennard 1970 | 확인 (초록, 0절) | [회귀](#ridge-회귀-1970) |
| Lasso | `Lasso` ([src/run_regression.py](src/run_regression.py)) | Tibshirani 1996 | 확인 | [회귀](#lasso-1996) |
| 로지스틱 회귀 | `LogisticRegression` ([src/run_classification.py](src/run_classification.py)) | Cox 1958 | 못 함 (요약만) | [모델 구조 2](#로지스틱-회귀-1958) |
| 결정 트리 | `DecisionTreeClassifier` | Breiman 외 1984 (CART, 책) | 못 함 (요약만) | [모델 구조 3](#결정-트리-cart-1984) |
| 배깅 | Random Forest 안의 복원 추출 | Breiman 1996 | 확인 | [앙상블](#배깅-1996) |
| Random Forest | `RandomForestClassifier` | Breiman 2001 | 확인 | [앙상블](#random-forest-2001) |
| 그래디언트 부스팅 | `HistGradientBoostingClassifier`, `GradientBoostingClassifier`([src/compare_frameworks.py](src/compare_frameworks.py)) | Friedman 2001 | 확인 (초록, 4.1절, 5절) | [모델 구조 5](#그래디언트-부스팅-2001) |
| 히스토그램 분할 | `HistGradientBoostingClassifier` | Ke 외 2017 (LightGBM) | 확인 | [프레임워크 비교 4](#히스토그램-방식-부스팅-lightgbm-2017) |
| XGBoost (비교 실험만) | `xgboost.XGBClassifier` ([src/compare_frameworks.py](src/compare_frameworks.py)) | Chen & Guestrin 2016 | 확인 | [프레임워크 비교 4](#xgboost-2016-비교-실험에서만-사용) |
| SMOTE | `imblearn.over_sampling.SMOTE` | Chawla 외 2002 | 확인 | [분류](#smote-2002) |
| 층화 k-fold 교차 검증 | `StratifiedKFold(5)` ([src/data.py](src/data.py)) | Kohavi 1995 | 확인 | [성능 비교 리포트](#교차-검증-1995) |
| ROC, AUC | `roc_auc_score`, `roc_curve` | Fawcett 2006 | 확인 | [분류](#roc와-auc-2006) |
| 비용 기준 임계값, 다시 가중하기 | `COST_FN`, `COST_FP` ([src/run_policy.py](src/run_policy.py)), `class_weight` | Elkan 2001 | 확인 | [정책](#비용-기준-결정-elkan-2001) |
| 순열 중요도 | `permutation_importance` ([src/run_classification.py](src/run_classification.py)) | Breiman 2001, 10절 | 확인 | [특징 중요도](#특징-중요도-순열-중요도와-불순도-중요도의-치우침) |
| 불순도 중요도(MDI)의 치우침 | `feature_importances_` | Strobl 외 2007 | 초록만 확인 (PMC 전문 페이지) | [특징 중요도](#특징-중요도-순열-중요도와-불순도-중요도의-치우침) |
| 규칙 기반 베이스라인 | `rule_based_predict` ([src/baseline.py](src/baseline.py)) | 특정 원 논문 없음 (실무의 전문가 규칙). 흐름은 [계보 절](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가) | - | [성능 비교 리포트](#계보에서-본-자리-전문가-규칙) |
| 표준화, 결측 대치, 원-핫, Pipeline | `StandardScaler`, `SimpleImputer`, `OneHotEncoder`, `Pipeline` | 원 논문 없음. [scikit-learn 문서](https://scikit-learn.org/stable/modules/compose.html) | - | [모델 구조 1](#1-전처리-원본-값--표준화-값), [Pipeline 내부](#3-pipeline이-fittransform-때-실제로-하는-일) |

## 설치 방법

Python 3.10 이상에서 동작한다. 개발과 검증은 Python 3.13.18, scikit-learn 1.9.1에서 했다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgl1`·`libglib2.0-0t64`는 OpenCV, `libgomp1`은 병렬 계산용이다. 선택 비교용 `uv sync --extra compare`(XGBoost)는 리눅스에서 `nvidia-nccl-cu12`를 함께 받는다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgl1 libglib2.0-0t64 libgomp1
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv sync --locked
```

**OrbStack으로 자동 시연 (Mac)**: [OrbStack](https://orbstack.dev/download)을 설치하고 앱을 한 번 실행해 두면, 이 폴더에서 아래 한 줄로 Ubuntu 24.04 LTS 머신 `codyssey`를 만들고(처음 한 번), 이 저장소를 머신 안 `~/codyssey/` 아래로 복사해 위의 설치와 시연을 차례로 한다. Mac 쪽 파일은 바꾸지 않고, 끝나면 머신 안 결과 폴더를 Finder로 연다(`~/OrbStack/codyssey/home/<사용자>/codyssey/codyssey_A5-1`). 이 저장소를 만든 Mac에서 설치를 뺀 시연 시간은 약 5분이었다(대부분 전체 파이프라인 약 4분). `--full`은 나머지 실험까지 전체를 다시 만든다.

```bash
bash scripts/orbstack_demo.sh
```

시연 단계 ([scripts/orbstack_demo.sh](scripts/orbstack_demo.sh)):

1. 명세 코드로 데이터 만들기
2. 전체 파이프라인 (탐색 → 베이스라인 → 회귀 → 분류 → 정책 → 보너스 → 설명)
3. 고객 한 명 예측

pip을 쓰면 다음과 같다. `requirements.txt`는 `uv export`로 만들었고, Python 버전별 라이브러리 버전이 적혀 있다.

```bash
pip install -r requirements.txt
```

라이브러리는 scikit-learn, pandas, numpy, matplotlib(필수), imbalanced-learn(SMOTE, 명세가 허용한 선택 라이브러리), joblib(모델 저장, scikit-learn 의존성)이다. XGBoost 2.1.4(명세가 허용한 선택 라이브러리)는 핵심 파이프라인에서는 쓰지 않고, [실제 프레임워크와 비교](#실제-프레임워크와-비교) 실험에서만 쓴다. 그래서 `pyproject.toml`에는 선택 그룹 `compare`로 두었고, `requirements.txt`에는 버전과 함께 들어 있다. 딥러닝 프레임워크는 쓰지 않는다.

## 실행 방법

모든 코드는 `src/`에 있고, 명령은 **저장소 맨 위 폴더에서** 실행한다. `src/data_gen.py`는 명세 원본 코드라 실행한 폴더에 `finance_data.csv`를 만든다. 그래서 맨 위에서 실행해야 데이터가 맨 위에 생기고, 다른 스크립트가 그 파일을 읽는다(`src/run_all.py`는 자동으로 맨 위에서 실행한다). `logs/`, `figures/`, `models/`, `results/`는 `src/config.py`가 저장소 맨 위 기준으로 정하므로 어디서 실행해도 같은 곳에 생긴다. pip으로 설치했다면 가상 환경을 켠 뒤 `uv run`을 빼고 `python ...`으로 실행한다.

```bash
uv run python src/run_all.py
```

위 명령은 아래 순서를 한 번에 실행한다. 단계별로 실행할 수도 있다.

| 순서 | 명령 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `uv run python src/data_gen.py` | 명세 코드로 데이터 생성 | `finance_data.csv` (git 제외) |
| 2 | `uv run python src/explore_data.py` | 기본 통계, 불균형, Accuracy의 함정 | `logs/explore_data.log`, `figures/data_overview.png` |
| 3 | `uv run python src/run_baseline.py` | 규칙 기반 베이스라인 | `logs/baseline.log`, `results/baseline.json` |
| 4 | `uv run python src/check_pipeline.py` | 누수·대치·인코딩·SMOTE 점검 | `logs/check_pipeline.log` |
| 5 | `uv run python src/run_regression.py` | Ridge/Lasso, 계수 그래프 | `logs/regression.log`, `figures/regression_*.png`, `models/credit_score_ridge.joblib` |
| 6 | `uv run python src/run_classification.py` | 분류 모델 7종, GridSearchCV, 혼동 행렬, ROC, 특징 중요도 | `logs/classification.log`, `figures/clf_*.png`, `models/overdue_*.joblib` |
| 7 | `uv run python src/run_policy.py` | 임계값과 3구간 정책 (6 다음에 실행) | `logs/policy.log`, `figures/policy_threshold.png`, `models/policy.json` |
| 8 | `uv run python src/run_bonus.py` | 파생변수 효과, Learning Curve (6 다음에 실행) | `logs/bonus.log`, `figures/bonus_learning_curve.png` |
| 9 | `uv run python src/explain_models.py` | 고객 한 명으로 모델 동작 따라가기 (6, 7 다음에 실행) | `logs/explain_models.log`, `figures/explain_*.png` |

계보 그림([신용 평가와 표 데이터 분류의 계보](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가))은 `run_all`에 없고 데이터·학습 없이 따로 만든다: `uv run python src/plot_lineage.py` → `figures/credit_lineage.png`, `logs/plot_lineage.log`.

GridSearchCV가 시간의 대부분을 쓴다. 다른 작업으로 바쁜 이 컴퓨터에서 전체 8분이 걸렸고, 한가한 컴퓨터에서는 더 빨리 끝난다.

**새 고객 판정** (저장한 모델만 읽고, 학습하지 않는다)

```bash
uv run python src/predict.py --age 35 --annual_income 3200 --debt_ratio 0.85 --overdue_count_6m 2
```

```
입력: age=35, annual_income=3200, spending_score=50, debt_ratio=0.85, credit_card_count=5, overdue_count_6m=2
예상 신용 점수: 210.9
연체 확률 (Logistic Regression (balanced)): 0.9789
연체 확률 (Random Forest): 0.9314
정책: 거절  (승인 < 0.43 ≤ 보류 < 0.78 ≤ 거절)
```

`--help`로 모든 옵션을 볼 수 있다. 주지 않은 값은 평균에 가까운 기본값(나이 40, 연 소득 5,000, 소비 점수 50, 부채 비율 0.5, 카드 5장, 연체 0회)을 쓴다.

- 연 소득과 부채 비율은 소수도 받는다(예: `--annual_income 3200.5`).
- 말이 안 되는 값(부채 비율이 0\~1 밖, 음수 나이·횟수 등)은 판정하지 않고 오류 메시지를 낸다.
- 학습 데이터 범위 밖의 값(예: 연체 7회, Train 최대는 4회)은 판정은 하되 "예측을 믿기 어렵다"는 경고를 먼저 출력한다.
- 데이터나 저장한 모델이 없으면 Python 오류 대신 먼저 실행할 명령을 알려 준다. 다른 스크립트도 같다.

**재현 방법 (Seed)**
- 데이터: `src/data_gen.py`의 `np.random.seed(42)`. 누가 실행해도 같은 파일(연체 1,201건)이 나온다.
- 분할: `train_test_split(..., random_state=42, stratify=is_overdue)`. 회귀와 분류가 **같은 행**을 Train/Test로 쓴다.
- 교차검증: 분류는 `StratifiedKFold(5, shuffle=True, random_state=42)`, 회귀는 `KFold(5, shuffle=True, random_state=42)`. 모든 스크립트가 `src/data.py`의 `cv_splitter()`로 같은 fold를 쓴다.
- 모델, SMOTE, 순열 중요도: `random_state=42`. 설정은 [src/config.py](src/config.py)에 모았다.
- 같은 명령을 다시 실행하면 로그의 숫자가 그대로 나온다. 실행 시간(초, ms)만 컴퓨터 상태에 따라 다르다.

## 프로젝트 구조와 흐름

```
codyssey_A5-1/
├── src/                      # 모든 코드 (저장소 맨 위에서 `uv run python src/<파일>.py`로 실행)
│   ├── config.py             #   공통: 경로(저장소 맨 위 기준), SEED=42, 변수 이름
│   ├── data.py               #   공통: load_data, split_data(8:2 층화), cv_splitter(5-fold)
│   ├── preprocess.py         #   공통: build_preprocessor(ColumnTransformer), make_pipeline(전처리 + [SMOTE] + 모델)
│   ├── features.py           #   공통: 보너스 1 FinanceFeatureEngineer(BaseEstimator)
│   ├── baseline.py           #   공통: if-else 규칙 6개
│   ├── metrics.py            #   공통: 분류·회귀 지표
│   ├── utils.py              #   공통: 로그, 그림 설정(Arial+AppleGothic 글꼴, 로그 축 눈금), 마크다운 표
│   ├── data_gen.py           #   명세 제공 데이터 생성 코드 (내용은 그대로, PDF에서 복사할 때 생긴 줄 끝 공백만 없음)
│   ├── explore_data.py       #   0. 데이터 탐색
│   ├── run_baseline.py       #   1. 규칙 기반 베이스라인
│   ├── check_pipeline.py     #   2. 누수·전처리 점검
│   ├── run_regression.py     #   3. 회귀 (Ridge, Lasso)
│   ├── run_classification.py #   4. 분류 (불균형, 앙상블, GridSearchCV)
│   ├── run_policy.py         #   5. 임계값과 정책
│   ├── run_bonus.py          #   보너스 1, 3
│   ├── explain_models.py     #   모델 구조와 동작 그림 (고객 한 명 따라가기)
│   ├── compare_frameworks.py #   실제 프레임워크와 비교 (run_all에는 없음, uv run --extra compare로 실행)
│   ├── plot_lineage.py       #   신용 평가 계보 그림 (run_all에는 없음, 데이터 없이 그림만)
│   ├── run_all.py            #   위 단계를 순서대로 실행
│   └── predict.py            #   저장한 모델로 새 고객 판정
├── finance_data.csv          # 생성 데이터 (저장소 맨 위에 생김, *.csv라 git 제외)
├── models/                   # 저장한 모델(joblib), 메타데이터, 정책
├── results/                  # 스크립트가 남긴 숫자(JSON)
├── logs/                     # 실행 로그
├── figures/                  # 그림
├── docs/presentation.html    # 발표 슬라이드 (브라우저로 열기, ← → 이동, N 발표자 노트)
├── STUDY.md                  # 공부 가이드
├── pyproject.toml, uv.lock, requirements.txt
└── README.md
```

**전처리 → 학습 → 평가 흐름**

```
finance_data.csv
   │  src/data.py: load_data()  (파일은 읽기만)
   ▼
split_data()  ── 8:2 층화 분할, random_state=42 ──┐
   │ X_train(8,000), y_train                     │ X_test(2,000), y_test  ← 마지막 평가에만
   ▼                                             │
make_pipeline(model)  (src/preprocess.py)        │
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
- [src/run_regression.py](src/run_regression.py): `make_pipeline(model).fit(X_train, y_train)`, `GridSearchCV(...).fit(X_train, y_train)`
- [src/run_classification.py](src/run_classification.py): `models[name].fit(X_train, y_train)`, `GridSearchCV(...).fit(X_train, y_train)`, `cross_val_score(..., X_train, y_train)`
- [src/run_policy.py](src/run_policy.py): 임계값을 `cross_val_predict(..., X_train, y_train)`의 OOF 확률로 정한다.
- X_test에는 `predict`, `predict_proba`, `permutation_importance`(이미 학습한 모델의 평가)만 쓴다.
- [src/check_pipeline.py](src/check_pipeline.py)가 숫자로 확인한다. Scaler가 배운 평균은 Train 평균과 같고(예: 나이 44.7638), 전체 평균(44.6204)과는 다르다. Imputer 값은 Train 중앙값과 같다.

**회귀와 분류의 공통/개별 설계**
- 공통: 같은 `split_data()`(같은 Train/Test 행), 같은 `build_preprocessor()`, 같은 입력 6개.
- 개별: 파이프라인 맨 끝의 모델(`Ridge`/`Lasso` vs `LogisticRegression`/`RandomForestClassifier`), CV 분할기(`KFold` vs `StratifiedKFold`), 지표(RMSE·MAE·R² vs F1·AUC), 출력 후처리(점수 0\~1000 자르기 vs 확률과 임계값).
- 두 문제는 이어져 있다. 회귀 모델이 예측한 점수가 Train 하위 15% 점수보다 낮으면 연체라고 보는 것만으로도 Test AUC 0.9501, F1 0.6733이 나왔다([logs/classification.log](logs/classification.log)의 "참고" 행). `is_overdue`가 `credit_score`로 만들어졌기 때문이다.

## 저장한 모델 재사용 (A5-2 연결)

후속 과제 A5-2("AI가 왜 그런 결정을 했는지 설명하기")는 "Mission 23(A5-1)에서 학습한 분류 모델(Random Forest 등)"을 SHAP으로 설명하고, Scikit-learn 내장 모델만 허용한다. 그래서 XGBoost 대신 Scikit-learn의 Random Forest를 튜닝해 저장했다.

| 파일 | 내용 |
|---|---|
| [models/overdue_rf.joblib](models/overdue_rf.joblib) | `Pipeline(prep → RandomForestClassifier)`. A5-2의 SHAP `TreeExplainer` 입력용 |
| [models/overdue_final.joblib](models/overdue_final.joblib) | 최종 모델 `Pipeline(prep → LogisticRegression(balanced, C=0.01))` |
| [models/credit_score_ridge.joblib](models/credit_score_ridge.joblib) | 신용 점수 회귀 `Pipeline(prep → Ridge(alpha=1))` |
| [models/policy.json](models/policy.json) | 승인/보류/거절 임계값 |
| [models/metadata.json](models/metadata.json) | 입력 변수, 분할 설정, Test 행 번호, scikit-learn 버전, 모델별 AUC |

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
- A5-2에서 같은 Train/Test 행이 필요하면 `src/data.py`를 그대로 복사하거나 `metadata.json`의 `test_index`를 쓴다.
- RF는 `class_weight='balanced'`로 학습해 확률이 위쪽으로 치우쳐 있다. A5-2 명세의 "연체 확률 0.5 이상 = 거절 케이스" 기준을 쓸 때 참고한다.

## 요구 사항별 위치

과제 명세의 결과물 요구 사항과, 그 결과가 있는 곳이다.

| 명세 요구 사항 | 있는 곳 |
|---|---|
| 데이터 생성 코드로 `finance_data.csv` 생성 (10,000건) | [src/data_gen.py](src/data_gen.py), [logs/explore_data.log](logs/explore_data.log) |
| if-else 규칙 기반 베이스라인과 지표 | [src/baseline.py](src/baseline.py), [logs/baseline.log](logs/baseline.log) |
| 베이스라인 vs ML 성능 비교표 | [성능 비교 리포트](#성능-비교-리포트-베이스라인-vs-머신러닝) |
| `Pipeline`/`ColumnTransformer` 전처리 모듈화, Train에서만 fit | [src/preprocess.py](src/preprocess.py), [src/check_pipeline.py](src/check_pipeline.py), [logs/check_pipeline.log](logs/check_pipeline.log) |
| 불균형 처리, 연체 확률, Confusion Matrix, ROC-AUC | [연체 위험 예측 (분류)](#연체-위험-예측-분류), [figures/clf_confusion_matrix.png](figures/clf_confusion_matrix.png), [figures/clf_roc_curve.png](figures/clf_roc_curve.png) |
| Ridge/Lasso Alpha별 계수 변화 그래프, RMSE·MAE·R² | [신용 점수 예측 (회귀)](#신용-점수-예측-회귀), [figures/regression_coef_path.png](figures/regression_coef_path.png) |
| 앙상블 + GridSearchCV, 특징 중요도 | [앙상블과 특징 중요도](#앙상블과-특징-중요도), [figures/clf_feature_importance.png](figures/clf_feature_importance.png) |
| README(개요, 실행 방법, 성능 비교 리포트), `requirements.txt` | 이 문서, [requirements.txt](requirements.txt) |
| 보너스 (Custom Transformer, 모듈화, Learning Curve) | [보너스 과제](#보너스-과제) |

## 할 일

명세의 기능 요구 사항이다.

### 1. 데이터 생성 및 Git 환경 구성

- [x] 제공된 데이터 생성 코드를 `src/data_gen.py`로 작성하고 실행해 `finance_data.csv`를 만든다. → 10,000건, 연체 12.01%
- [x] 생성된 데이터를 임의로 수정하지 않는다. → 코드는 CSV를 읽기만 한다. 결측치 점검용 NaN도 메모리 복사본에만 넣었다
- [x] `.gitignore`로 `*.csv`를 제외한다.

### 2. 규칙 기반 베이스라인 구현

- [x] if-else 규칙 6개로 예측한다. → [src/baseline.py](src/baseline.py)의 `rule_based_predict`
- [x] Accuracy, Precision, Recall, F1-Score를 측정한다. → Test 0.8155, 0.3752, 0.8083, 0.5125
- [x] 베이스라인 vs ML 비교표를 README에 넣는다. → [성능 비교 리포트](#성능-비교-리포트-베이스라인-vs-머신러닝)

### 3. 데이터 파이프라인

- [x] `Pipeline`과 `ColumnTransformer`로 전처리를 모듈화한다. → [src/preprocess.py](src/preprocess.py)
- [x] 수치형은 대치 후 스케일링, 범주형은 인코딩한다. → 범주형은 보너스 Transformer의 `age_group`으로 실제 동작을 확인했다
- [x] 스케일러와 인코더는 Train Set에서만 fit한다. → [src/check_pipeline.py](src/check_pipeline.py)
- [x] Train/Test 8:2, stratified, `random_state=42`
- [x] 5-fold Cross-Validation
- [x] SMOTE도 Train에서만 적용한다 (imblearn Pipeline).

### 4. 모델링 및 성능 최적화

- [x] Ridge와 Lasso, Alpha 0.01\~100 계수 변화 그래프 → [figures/regression_coef_path.png](figures/regression_coef_path.png)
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

## 보너스 과제

### 보너스 1. Custom Transformer 구현

- [x] `BaseEstimator`, `TransformerMixin`을 상속한 `FinanceFeatureEngineer` → [src/features.py](src/features.py)

부채 금액(소득 × 부채 비율), 가처분 소득(소득 × (1 − 부채 비율)), 연체 경험 여부, 나이대(범주형 문자열)를 만든다. `get_params`, `set_params`, `clone`, `get_feature_names_out`이 동작하고, GridSearchCV 안에서도 쓸 수 있다([logs/check_pipeline.log](logs/check_pipeline.log) 6번).

**성능 향상은 없었다** (Train 5-fold CV, [logs/bonus.log](logs/bonus.log))

| 모델 | 원본 6개 | + 파생변수 | 차이 |
|---|---|---|---|
| Logistic Regression (balanced), AUC | 0.9539 | 0.9535 | −0.0004 |
| Random Forest (튜닝), AUC | 0.9480 | 0.9478 | −0.0002 |
| Ridge, RMSE (낮을수록 좋음) | 29.584 | 29.600 | +0.016 |

정답이 원본 변수의 **선형 합**으로 만들어져서, 곱셈으로 만든 파생변수(부채 금액)나 나이대는 새 정보를 주지 않는다. 그래서 최종 모델에는 넣지 않았다. 파생변수 생성기는 "범주형 인코딩 단계가 실제로 동작하는지"를 보이는 데 썼다.

### 보너스 2. 모듈화

- [x] 노트북 없이 처음부터 `.py`로 나눴다. 모든 코드는 `src/`에 있다. 공통 모듈(`config.py`, `data.py`, `preprocess.py` 등), 단계별 실행은 `src/run_*.py`, 전체 실행은 `src/run_all.py`, 저장한 모델 사용은 `src/predict.py`에 있다.

### 보너스 3. Learning Curve 분석

- [x] Train 크기를 128 → 6,400건으로 늘리며 학습/검증 점수를 그렸다. → [src/run_bonus.py](src/run_bonus.py)

![Learning Curve](figures/bonus_learning_curve.png)

| 모델 | 128건: 학습 / 검증 | 6,400건: 학습 / 검증 | 해석 |
|---|---|---|---|
| Logistic Regression (AUC) | 0.9586 / 0.9251 | 0.9545 / 0.9539 | 640건부터 두 곡선이 붙는다. 분산이 작다. 검증 AUC는 2,560건부터 0.953\~0.954에 머문다 |
| Random Forest (AUC) | 0.9819 / 0.8707 | 0.9786 / 0.9483 | 6,400건에서도 0.03 벌어져 있다. 분산이 크고, 데이터가 더 있으면 조금 더 오를 수 있다 |
| Ridge (RMSE) | 26.78 / 30.32 | 29.54 / 29.58 | 1,280건부터 두 곡선이 노이즈 표준편차 30 근처에서 만난다 |

LR과 Ridge가 멈춘 높이는 모델이 단순해서 생긴 편향이 아니다. 데이터에 든 노이즈와 무작위 라벨(연체 대상의 20%를 무작위로 정상 처리) 때문에 생긴 **줄일 수 없는 오차**다. 데이터를 늘려도, 더 복잡한 모델을 써도 넘기 어렵다.

## 데이터셋

| 데이터 | 출처 | 라이선스 | 받는 방법 |
|---|---|---|---|
| `finance_data.csv` (10,000건, 특성 6 + 타겟 2) | 과제 명세 "[참고: 데이터 생성 코드]"로 생성한 가상 데이터 | 과제 제공 코드로 만든 합성 데이터. 실제 개인 정보는 없다 | `uv run python src/data_gen.py` |

명세 제약("외부 데이터는 사용하지 않는다")에 따라 다른 데이터는 쓰지 않았다. `*.csv`는 `.gitignore`로 저장소에서 제외했다. 명세 코드는 실행한 폴더에 바로 저장하므로, 데이터 파일은 `data/`가 아니라 저장소 맨 위에 생긴다.

**데이터 특징** ([logs/explore_data.log](logs/explore_data.log), [figures/data_overview.png](figures/data_overview.png))

| 항목 | 값 |
|---|---|
| 결측치, 범주형 변수 | 없음 (6개 특성 모두 수치형) |
| `credit_score` 범위 | 78 \~ 676 (평균 375). 0\~1000으로 자르지만 700을 넘지 않는다 |
| 연체 판정 기준 | `credit_score` < 292(하위 15%, 1,494명), 그중 80.39%가 연체. 292점 이상인 연체자는 0명 |
| `annual_income` = 1,500 | 408건 (생성 코드가 1,500 미만을 1,500으로 바꾼 행) |
| 특성끼리의 상관 | 절댓값 최대 0.031 (서로 독립으로 생성) |
| 타겟과의 상관 (`credit_score`) | 연 소득 0.728, 연체 횟수 −0.447, 부채 비율 −0.370, 나머지 0.02 이하 |

![데이터 개요](figures/data_overview.png)

**연습용 공개 신용 데이터** (과제에는 쓰지 않음, 2026-11-23 조사)
- [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (UCI, CC BY 4.0, 1,000건). 신용 평가 비교 연구 Lessmann 외 2015에 "GC 독일 신용"으로 나오는 데이터다. 그 연구에서 로지스틱 회귀의 AUC는 .784, 최고 앙상블은 .801이었다([계보 절의 숫자 표](#3-숫자로-본-흐름)). 같은 표의 "GMC"가 아래 Kaggle Give Me Some Credit이다.
- [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, CC BY 4.0, 30,000건)
- Kaggle의 Give Me Some Credit, Home Credit Default Risk는 대회 규칙상 재배포나 목적 외 사용이 막혀 있다.

## 명세에서 확인할 점

명세가 모호한 곳과 이 저장소의 선택이다.

| 모호한 점 | 이 저장소의 선택 |
|---|---|
| **범주형 변수와 결측치가 없다**: 명세는 "수치형은 대치 후 스케일링, 범주형은 인코딩"을 요구하지만, 생성 데이터는 6개 모두 수치형이고 빈 값이 없다 | 대치·인코딩 단계를 모두 Pipeline에 넣고, 열을 자료형으로 골라 적용했다. 범주형은 보너스 Transformer의 `age_group`으로, 대치는 Test 복사본에 NaN을 넣어 실제로 동작함을 확인했다([check_pipeline.log](logs/check_pipeline.log)). 원본 CSV는 바꾸지 않았다 |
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
