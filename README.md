# A5-1 : 대출을 해줘도 될지 AI가 대신 판단해주는 시스템 만들기

> 분야: AI/SW 심화 · 머신러닝 · 학습시간: 80시간 · 필수
>
> 발표 슬라이드: [docs/presentation.html](docs/presentation.html) (브라우저로 열기, ← → 이동, N 발표자 노트) · 모델이 배우는 과정을 움직이는 그림으로: [docs/model_visual.html](docs/model_visual.html) (브라우저로 열기) · 원리와 자세한 풀이: [공부용 문서](#공부용-문서)

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [문제와 명세의 제약](#문제와-명세의-제약)
- [데이터 상태](#데이터-상태)
- [문제 해결 과정](#문제-해결-과정)
- [성능 비교 리포트: 규칙 vs 머신러닝](#성능-비교-리포트-규칙-vs-머신러닝)
- [결과와 해석](#결과와-해석)
- [공부용 문서](#공부용-문서)
- [요구 사항별 위치](#요구-사항별-위치)
- [프로젝트 구조](#프로젝트-구조)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)

## 프로젝트 개요

은행 신용리스크 담당자의 입장에서, 고객 정보 6개로 **신용 점수(회귀)** 와 **연체 여부(분류)** 를 예측하고, 연체 확률로 대출 **승인/보류/거절**을 정하는 Scikit-learn 파이프라인을 만들었다.

**핵심 결과**: 같은 Test 2,000건에서 사람이 정한 규칙보다 F1이 0.5125 → 0.6274, AUC가 0.8419 → 0.9505로 올랐다. 최종 모델은 로지스틱 회귀다. 자세한 숫자는 [성능 비교 리포트](#성능-비교-리포트-규칙-vs-머신러닝)에 있다.

이 문서에는 과제를 풀어 간 **과정**과 핵심 결과만 담았다. 명세가 요구한 것 → 데이터의 상태 → 해결 방법을 정한 과정 → 결과와 한계 순서다. 모델의 동작 원리, 전체 실험 표, 원 논문 풀이는 [공부용 문서](#공부용-문서)로 나눠 두었다.

## 문제와 명세의 제약

풀어야 할 문제는 "이 고객에게 돈을 빌려줘도 되는가"다. 명세는 이것을 세 가지 산출물로 나눴다. 규칙과 머신러닝의 비교표, 신용 점수 예측(회귀), 연체 위험 예측(분류)이다.

명세가 이미 정한 것과 직접 정해야 하는 것을 먼저 나눴다. 가운데 칸은 지키면 되고, 오른쪽 칸은 근거가 필요하다.

| 주제 | 명세가 정한 것 | 직접 정해야 한 것 |
|---|---|---|
| 데이터 | 제공 코드로 만든 10,000건만 쓰고, 고치지 않는다 | 분류 입력에 `credit_score`를 넣을지 |
| 나누기 | 8:2, `random_state=42`, 5-fold 권장, fit은 Train에서만 | "Train에서만"을 어떻게 보장할지 |
| 베이스라인 | if-else 규칙 5개 이상 | 어떤 규칙을, 언제 정할지 |
| 회귀 | Ridge와 Lasso, Alpha 5개 | 어떤 Alpha를 쓸지 |
| 불균형 | `class_weight='balanced'` 또는 SMOTE | 둘 중 무엇을 쓸지 |
| 앙상블 | Random Forest 또는 XGBoost + GridSearchCV | 최종 모델을 무엇으로, 어떤 기준으로 고를지 |
| 대출 결정 | 승인/거절/보류를 정하는 것이 목적이라고만 적혀 있다 | 확률 몇에서 나눌지 |

명세의 문구가 모호해 해석이 필요했던 곳은 [명세에서 확인할 점](docs/06_code_and_spec.md#명세에서-확인할-점)에 따로 모았다.

## 데이터 상태

해결 방법을 정하기 전에 데이터부터 살폈다. 결정의 근거가 된 특징은 아래 표에 있고, 각 특징이 어떤 결정으로 이어졌는지는 바로 뒤 [문제 해결 과정](#문제-해결-과정)에 있다.

| 데이터 | 출처 | 라이선스 | 받는 방법 |
|---|---|---|---|
| `finance_data.csv` (10,000건, 특성 6 + 타겟 2) | 과제 명세 "[참고: 데이터 생성 코드]"로 생성한 가상 데이터 | 과제 제공 코드로 만든 합성 데이터. 실제 개인 정보는 없다 | `uv run python src/data_gen.py` |

명세 제약("외부 데이터는 사용하지 않는다")에 따라 다른 데이터는 쓰지 않았다. `*.csv`는 `.gitignore`로 저장소에서 제외했다. 명세 코드는 실행한 폴더에 바로 저장하므로, 데이터 파일은 `data/`가 아니라 저장소 맨 위에 생긴다.

**데이터 특징** ([logs/explore_data.log](logs/explore_data.log), [figures/data_overview.png](figures/data_overview.png))

| 항목 | 값 |
|---|---|
| 연체 비율 | 12.01% (1,201건). 정상이 훨씬 많은 **불균형** 데이터 |
| 결측치, 범주형 변수 | 없음 (6개 특성 모두 수치형) |
| 변수의 단위 | 표준편차가 연 소득 1,934, 부채 비율 0.29로 크게 다르다 |
| `credit_score` 범위 | 78 \~ 676 (평균 375). 0\~1000으로 자르지만 700을 넘지 않는다 |
| 연체 판정 기준 | `credit_score` < 292(하위 15%, 1,494명), 그중 80.39%가 연체. 292점 이상인 연체자는 0명 |
| `annual_income` = 1,500 | 408건 (생성 코드가 1,500 미만을 1,500으로 바꾼 행) |
| 특성끼리의 상관 | 절댓값 최대 0.031 (서로 독립으로 생성) |
| 타겟과의 상관 (`credit_score`) | 연 소득 0.728, 연체 횟수 −0.447, 부채 비율 −0.370, 나머지 0.02 이하 |

![데이터 개요](figures/data_overview.png)

## 문제 해결 과정

직접 정해야 했던 일곱 가지를 순서대로 적었다. 항목마다 **본 것**(데이터나 명세) → **선택지** → **정한 것** → **확인한 결과**로 썼다.

### 결정 1. 무엇으로 잘했다고 판단할까

- **본 것**: 연체가 12.01%뿐이다. 모두 "정상"이라고 찍어도 Accuracy가 0.88이고, 이때 잡은 연체자는 0명이다([로그](logs/explore_data.log)).
- **선택지**: Accuracy / F1과 Recall / AUC.
- **정한 것**: 모델을 고를 때는 임계값과 상관없이 순서를 보는 **AUC**, 실제 판정은 **F1과 Recall**로 본다. Accuracy는 명세대로 적기만 한다.
- **확인한 결과**: 불균형 처리를 안 한 로지스틱 회귀가 Accuracy는 0.9205로 1등이지만, 연체자 240명 중 102명을 놓쳤다. Accuracy로 골랐다면 이 모델을 뽑았을 것이다.

### 결정 2. 머신러닝을 무엇과 비교할까

- **본 것**: 명세는 규칙 5개 이상을 요구하는데, 결과 예시의 규칙은 4개다.
- **선택지**: 예시 규칙을 조금 늘리기 / 소득·연체·부채를 조합한 규칙을 새로 만들기.
- **정한 것**: 심사 상식으로 **규칙 6개**를 새로 만들었다. 생성 코드는 이미 읽은 뒤였지만 규칙을 거기에 맞추지 않았고, 성능을 본 뒤에도 고치지 않았다. 생성 공식을 보고 규칙을 짜면 사람의 상식이 아니라 정답을 베낀 것이 된다. 약한 상대를 세우거나 결과에 맞춰 고치면 비교가 공정하지 않기 때문이다.
- **확인한 결과**: 규칙 6개의 F1은 0.5125로 예시 규칙 4개(0.3226)보다 강하다. 머신러닝의 향상 폭(+22.4%)은 명세 예시(약 60%)보다 작다. 베이스라인이 예시(F1 0.45)보다 강하고, 최종 모델의 F1(0.6274)도 예시(0.72)보다 낮기 때문이다.

### 결정 3. 무엇을 입력으로 넣고, 누수를 어떻게 막을까

- **본 것**: 생성 코드를 보면 `is_overdue`는 `credit_score` 하위 15%에서만 나온다. 292점 이상인 연체자는 0명이다.
- **선택지**: 분류 입력에 `credit_score`를 넣기 / 빼기. 전처리를 먼저 끝내고 나누기 / Pipeline 안에 묶기.
- **정한 것**: `credit_score`는 **뺐다**. 넣으면 정답을 미리 보여 주는 셈이다. 전처리와 SMOTE는 모두 **Pipeline 안에** 넣어, 교차 검증에서도 학습 조각에서만 fit되게 했다.
- **확인한 결과**: 점검용 Random Forest(200그루)로 재 보니, SMOTE를 먼저 하고 교차 검증하면 CV AUC가 0.9747로 부풀었다. Pipeline 안에서 하면 0.9409로, 같은 모델의 Test AUC 0.9393에 가깝다([로그](logs/check_pipeline.log)). 최종 모델의 점수가 아니라 누수의 크기를 보려는 실험이다.

### 결정 4. 전처리는 어디까지 할까

- **본 것**: 결측치와 범주형 변수는 없다. 변수의 단위는 크게 다르다(표준편차가 연 소득 1,934, 부채 비율 0.29). 명세는 대치·스케일링·인코딩을 모두 요구한다.
- **선택지**: 지금 필요한 스케일링만 하기 / 필요 없는 단계도 넣기.
- **정한 것**: **세 단계를 모두 Pipeline에 넣었다.** 스케일링은 Ridge와 Lasso의 벌점이 변수의 단위에 휘둘리지 않게 하려고 꼭 필요하다. 대치와 인코딩은 명세를 지키려고 넣었다. 대치 덕분에 예측할 때 빈 값이 들어와도 멈추지 않는다. 인코딩은 범주형 변수를 추가해 다시 학습할 때 코드를 고치지 않고 쓸 수 있다.
- **확인한 결과**: 복사본에 빈 값 603개를 넣어도 오류 없이 예측했다. Scaler가 배운 평균은 Train 평균과 같고 전체 평균과는 다르다.

### 결정 5. 불균형을 어떻게 다룰까

- **본 것**: Train 8,000명 중 연체자는 961명(12%)뿐이다. 그대로 학습하면 수가 많은 정상 쪽에 맞춰져 연체자를 많이 놓칠 수 있다. 명세도 불균형 처리를 요구한다.
- **선택지**: `class_weight='balanced'`(연체자를 무겁게 세기) / SMOTE(가짜 연체자를 만들어 수를 맞추기).
- **정한 것**: 둘 다 해 보고 CV AUC가 가장 높은 **`class_weight`** 를 썼다. 다만 두 값(0.9539와 0.9538)은 사실상 같고 `class_weight` 쪽만 C를 튜닝했으므로, 성능으로 이겼다고 볼 수는 없다. 가짜 고객을 만들지 않아 설명하기 쉽다는 장점은 결과를 본 뒤에 더한 이유다.
- **확인한 결과**: Test의 연체자 240명 중 놓친 사람이 102명(처리 없음)에서 27명으로 줄었다. 대신 정상 고객을 잘못 거절한 수가 57명에서 226명으로 늘었다. 이 대가를 받아들일지는 결정 7에서 비용으로 따진다.

### 결정 6. 어떤 모델을 쓸까

- **본 것**: 명세와 생성 코드를 보면 `credit_score`는 소득·연체·부채의 **선형 식**이고, 연체 여부는 그 점수가 하위 15%인 고객 중에서 정해진다. 그래서 선형 모델이 유력한 후보다. 하지만 이것은 예상일 뿐이고, 명세는 앙상블도 요구한다.
- **선택지**: 선형 모델이 맞을 것이라 믿고 정하기 / 더 복잡한 앙상블을 쓰기 / 같은 조건으로 비교해서 고르기.
- **정한 것**: **비교해서 골랐다.** 로지스틱 회귀, 결정 트리, Random Forest, HistGradientBoosting을 같은 Train과 같은 5-fold로 튜닝하고 CV AUC가 가장 높은 것을 쓴다. Test 점수는 고르는 데 쓰지 않는다. 회귀의 Alpha도 같은 방법(CV RMSE)으로 골랐다.
- **확인한 결과**: 로지스틱 회귀가 CV AUC 0.9539로 1등이었다(HistGradientBoosting 0.9515, Random Forest 0.9480, 결정 트리 0.9360). 회귀에서는 Ridge의 Alpha 1(CV RMSE 29.584)과 Lasso의 Alpha 0.1(29.577)이 골라졌다. Ridge는 0.01\~10이 사실상 동점이고, Ridge와 Lasso의 차이도 0.007점뿐이다. 저장한 모델은 Ridge인데, Lasso를 이겨서가 아니라 코드에서 Ridge로 정해 둔 것이다. 잔차의 표준편차 30.1은 데이터에 섞인 노이즈 30과 거의 같았다.
- **추가 확인**: 후보와 범위를 사람이 정했으므로, 작은 AutoML을 직접 만들어 다시 찾아봤다. 네 가지 탐색을 5번씩 돌린 20번 모두 로지스틱 회귀를 골랐다([추가 수행: AutoML](docs/08_automl.md)).

### 결정 7. 확률을 어떻게 대출 결정으로 바꿀까

- **본 것**: 명세의 목적은 승인/거절/보류를 정하는 것인데 기준은 없다. 연체자를 승인하면 원금을 잃고, 정상 고객을 거절하면 이자 수익을 잃는다. 두 실수의 값이 다르다.
- **선택지**: 기본값 0.5로 둘로 나누기 / 비용으로 기준을 정하기 / 애매한 구간을 사람에게 넘기기.
- **정한 것**: 기준을 두 가지로 만들었다. 둘로만 나눌 때는 비용을 5:1로 **가정**해 비용이 가장 작은 임계값(0.52)을 찾았다. 실제 정책은 **보류 구간**이 있는 3구간이다. 연체자의 95%가 승인 구간 밖에 있도록 승인 기준(0.43 미만)을, 거절한 사람의 70% 이상이 실제 연체자가 되도록 거절 기준(0.78 이상)을 잡았다. 95%와 70%도 5:1처럼 직접 정한 가정이다. 기준은 모두 Train의 OOF 확률(그 고객을 학습에 쓰지 않은 모델이 낸 확률)로 정했다.
- **확인한 결과**: 승인 73.7%, 보류 14.6%, 거절 11.7%로 나뉘었다. 승인된 고객의 연체율은 1.1%로 전체(12%)의 약 10분의 1이다. 다만 Train에서 정한 목표에는 조금 못 미쳤다([정책](docs/03_policy.md#임계값과-승인보류거절-정책)).

### 미리 안 것과 나중에 안 것

결과를 보고 안 것을 처음부터 안 것처럼 말하지 않으려고 나눠 적었다.

| | 내용 |
|---|---|
| **결정하기 전에** 명세와 데이터에서 안 것 | 연체 비율 12%, `credit_score`로 `is_overdue`를 만든다는 것, 점수와 소득·연체의 선형 관계, 변수의 단위 차이, 나이·소비 점수·카드 수는 생성 공식에 없다는 것 |
| **실험으로** 정한 것 | 최종 모델, Alpha와 C, `class_weight`와 SMOTE 중 선택, 임계값 |
| **결과를 보고** 알게 된 것 | 상식으로 만든 규칙 R6(카드 수와 소비 점수)의 피해 크기(81명을 거절해 1명만 맞힘). 앙상블이 단일 트리는 이겼지만 로지스틱 회귀는 못 이겼다는 것. 정답의 경계가 비스듬한 직선이라, 축에 나란한 질문만 하는 트리가 불리했다고 해석했다 |

그래서 "데이터가 선형이라 로지스틱 회귀를 골랐다"보다 "**선형이 유력하다고 보고 앙상블과 비교했고, 교차 검증에서 실제로 1등이라 골랐다**"가 정확한 설명이다.

## 성능 비교 리포트: 규칙 vs 머신러닝

Test 2,000건(연체 240건), 임계값 0.5 기준이다. 숫자의 출처는 [logs/classification.log](logs/classification.log)다.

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

**ML 모델(로지스틱 회귀, balanced)이 규칙 기반 베이스라인보다 F1-Score 22.4%, AUC 12.9% 높다.** 베이스라인의 AUC는 걸린 규칙 수(0\~6)를 위험 점수로 써서 계산했다.

![혼동 행렬](figures/clf_confusion_matrix.png)

![ROC 곡선](figures/clf_roc_curve.png)

- **최종 모델은 Test 점수가 아니라 Train 5-fold CV AUC로 골랐다.** Test로 고르면 Test가 "처음 보는 시험"이 아니게 된다.
- **Accuracy 1등은 최종 모델이 아니다.** 불균형 처리 없는 로지스틱 회귀가 0.9205로 1등이지만 연체자 240명 중 102명을 놓쳤다. 모두 정상이라고 찍어도 0.88이 나온다.
- **F1 1등도 최종 모델이 아니다.** 불균형 처리의 효과는 F1 향상이 아니라 미탐 감소(102명 → 27명)다. 대신 오탐이 57명에서 226명으로 늘었다.
- **규칙의 약점은 오탐이다.** 규칙은 정상 고객 323명을 거절했다. 최종 모델은 연체자를 더 많이 잡으면서(194 → 213명) 오탐을 226명으로 줄였다.

규칙별 적중률과 지표의 뜻은 [성능 비교 리포트 전체](docs/02_results.md#성능-비교-리포트-베이스라인-vs-머신러닝)에 있다.

## 결과와 해석

### 회귀: 신용 점수 예측

Ridge(Alpha 1)가 RMSE 30.13, MAE 23.93, R² 0.861을 냈다. 잔차의 표준편차 30.1이 생성 코드의 노이즈 30과 거의 같다. 이 데이터에서 더 줄일 수 없는 오차까지 내려온 것이다.

![계수 변화](figures/regression_coef_path.png)

- **Lasso(L1)** 는 Alpha 1에서 생성 공식에 없는 세 변수(나이, 소비 점수, 카드 수)의 계수를 정확히 0으로 만들었다. CV가 고른 Alpha는 0.1이고, 이때 0인 계수는 없다.
- **Ridge(L2)** 는 계수를 0 쪽으로 줄이지만 0으로 만들지는 않는다. Alpha 1,000,000에서도 연 소득 계수가 0.46으로 남았다.

Alpha별 전체 표는 [신용 점수 예측 (회귀)](docs/02_results.md#신용-점수-예측-회귀)에 있다.

### 앙상블: 단일 트리는 이겼지만 로지스틱 회귀는 못 이겼다

GridSearchCV(5-fold)로 튜닝한 모델끼리 비교했다.

| 비교 | 단일 결정 트리 | Random Forest (300그루) | 향상 |
|---|---|---|---|
| 튜닝한 모델끼리, CV AUC | 0.9360 ± 0.0124 | 0.9480 ± 0.0064 | +0.0120 |
| 튜닝한 모델끼리, Test AUC | 0.9258 | 0.9427 | +0.0169 |
| 튜닝한 모델끼리, Test F1 | 0.5682 | 0.6186 | +0.0504 |

- 트리 여러 그루의 평균이 **분산**을 줄였다. 깊이 제한 없는 트리로 보면 차이가 더 뚜렷하다. Train AUC는 둘 다 1.0인데 CV AUC는 0.7374에서 0.9445로 올랐다.
- 그래도 로지스틱 회귀(Test AUC 0.9505)보다 낮다. 정답의 경계가 비스듬한 직선이라, 트리는 그것을 계단 모양으로 흉내 내야 한다.
- 특징 중요도는 연 소득 > 연체 횟수 > 부채 비율 순이고, 나머지 세 변수는 0에 가깝다([그림](figures/clf_feature_importance.png)).

튜닝 후보와 특징 중요도 해석은 [앙상블과 특징 중요도](docs/02_results.md#앙상블과-특징-중요도)에 있다.

### 정책: 확률을 승인/보류/거절로

연체자를 승인하는 실수(미탐)가 정상 고객을 거절하는 실수(오탐)보다 비싸다고 보고 기준을 정했다. 기준은 모두 Train의 OOF 확률로 정하고 Test에 적용했다.

| 구간 | 기준 | Test 고객 | 그중 실제 연체 | 연체율 |
|---|---|---|---|---|
| 승인 | P(연체) < 0.43 (연체자의 95%가 이 구간 밖에 있도록) | 1,473명 (73.7%) | 16명 | 1.1% |
| 보류 | 0.43 ≤ P < 0.78 → 심사역이 서류 추가 검토 | 293명 (14.6%) | 67명 | 22.9% |
| 거절 | P(연체) ≥ 0.78 (거절자의 70% 이상이 실제 연체자가 되도록) | 234명 (11.7%) | 157명 | 67.1% |

비용을 5:1로 가정하고 둘로만 나눌 때의 임계값은 0.52다. 계산과 예측 속도 비교는 [임계값과 승인/보류/거절 정책](docs/03_policy.md#임계값과-승인보류거절-정책)에 있다.

### 한계

- **데이터가 가상이고 정답이 선형 공식이다.** 실제 신용 데이터처럼 변수가 서로 얽혀 있으면 앙상블이 이길 수 있다.
- **확률이 위로 치우쳐 있다.** `class_weight='balanced'` 때문이다. 순서와 임계값 판정에는 문제가 없지만, "P(연체) = 0.9"를 그대로 90%로 읽으면 안 된다.
- **정책의 목표에 조금 못 미쳤다.** Test에서 연체자의 93.3%(목표 95%)가 승인 구간 밖에 있었고, 거절한 사람의 67.1%(목표 70%)가 실제 연체자였다.
- **비용 5:1과 목표 95%, 70%는 가정이다.** 실제 은행의 손실 자료로 다시 정해야 한다.

한계마다 어떤 방법이 이어지는지는 [이 과제의 한계와 후속·현대 방법](docs/05_lineage.md#이-과제의-한계와-후속현대-방법)에 있다.

## 공부용 문서

처음부터 공부한다면 번호 순서대로 읽는다. 문서마다 쉬운 뜻, 작은 숫자 예시, 이 저장소의 실제 결과를 함께 적었다.

| 파트 | 무엇을 알 수 있나 |
|---|---|
| [0. 준비 지식](docs/00_basics.md) | 지도 학습, 불균형 데이터, 교차 검증, 전처리와 데이터 누수. 직접 해 보는 순서 |
| [1. 모델의 동작 원리](docs/01_models.md) | 모델마다 경계를 그려 가는 그림. 학습이 어떻게 일어나나. 고객 한 명이 선형 모델, 결정 트리, Random Forest, 부스팅을 지나며 확률이 되는 과정 |
| [2. 실험 결과](docs/02_results.md) | 지표의 뜻과 계산, 규칙별 적중률, Alpha별 회귀 성능, 불균형 처리, GridSearchCV, 특징 중요도 |
| [3. 정책과 보너스](docs/03_policy.md) | 비용으로 임계값 정하기, 3구간 정책, 예측 속도, Custom Transformer, Learning Curve |
| [4. 실제 프레임워크와 비교](docs/04_frameworks.md) | Pipeline이 안에서 하는 일, 직접 만든 변환기와 내장 변환기, scikit-learn과 XGBoost |
| [5. 계보와 후속 방법](docs/05_lineage.md) | 전문가 규칙에서 스코어카드, 앙상블까지의 흐름과 이 과제의 한계를 푸는 방법 |
| [6. 코드 흐름과 명세 대조](docs/06_code_and_spec.md) | 전처리 → 학습 → 평가 구조, 누수 방지 위치, 저장한 모델 쓰기, 명세 기준별 결과와 모호한 점 |
| [7. 용어와 논문](docs/07_terms_and_papers.md) | 핵심 개념 표, 복습 질문, 논문 목록, 참고 자료 |
| [8. 추가 수행: AutoML](docs/08_automl.md) | AutoML 라이브러리의 원리, 허용된 라이브러리만으로 만든 작은 AutoML, 지금 모델과의 비교 |

## 요구 사항별 위치

과제 명세의 결과물 요구 사항과, 그 결과가 있는 곳이다.

| 명세 요구 사항 | 있는 곳 |
|---|---|
| 데이터 생성 코드로 `finance_data.csv` 생성 (10,000건) | [src/data_gen.py](src/data_gen.py), [logs/explore_data.log](logs/explore_data.log) |
| if-else 규칙 기반 베이스라인과 지표 | [src/common/baseline.py](src/common/baseline.py), [logs/baseline.log](logs/baseline.log) |
| 베이스라인 vs ML 성능 비교표 | [성능 비교 리포트](docs/02_results.md#성능-비교-리포트-베이스라인-vs-머신러닝) |
| `Pipeline`/`ColumnTransformer` 전처리 모듈화, Train에서만 fit | [src/common/preprocess.py](src/common/preprocess.py), [src/steps/check_pipeline.py](src/steps/check_pipeline.py), [logs/check_pipeline.log](logs/check_pipeline.log) |
| 불균형 처리, 연체 확률, Confusion Matrix, ROC-AUC | [연체 위험 예측 (분류)](docs/02_results.md#연체-위험-예측-분류), [figures/clf_confusion_matrix.png](figures/clf_confusion_matrix.png), [figures/clf_roc_curve.png](figures/clf_roc_curve.png) |
| Ridge/Lasso Alpha별 계수 변화 그래프, RMSE·MAE·R² | [신용 점수 예측 (회귀)](docs/02_results.md#신용-점수-예측-회귀), [figures/regression_coef_path.png](figures/regression_coef_path.png) |
| 앙상블 + GridSearchCV, 특징 중요도 | [앙상블과 특징 중요도](docs/02_results.md#앙상블과-특징-중요도), [figures/clf_feature_importance.png](figures/clf_feature_importance.png) |
| README(개요, 실행 방법, 성능 비교 리포트), `requirements.txt` | 이 README, [requirements.txt](requirements.txt) |
| 보너스 (Custom Transformer, 모듈화, Learning Curve) | [보너스 과제](docs/03_policy.md#보너스-과제) |

## 프로젝트 구조

```
codyssey_A5-1/
├── src/                            # 모든 코드 (저장소 맨 위에서 실행)
│   ├── data_gen.py                 # 명세 제공 데이터 생성 코드 (내용은 그대로, PDF에서 복사할 때 생긴 줄 끝 공백만 없음)
│   ├── run_all.py                  # steps/를 순서대로 실행
│   ├── predict.py                  # 저장한 모델로 새 고객 판정
│   ├── common/                     # 여러 스크립트가 함께 쓰는 부품
│   │   ├── config.py               #   경로(저장소 맨 위 기준), SEED=42, 변수 이름
│   │   ├── data.py                 #   load_data, split_data(8:2 층화), cv_splitter(5-fold)
│   │   ├── preprocess.py           #   build_preprocessor(ColumnTransformer), make_pipeline(전처리 + [SMOTE] + 모델)
│   │   ├── features.py             #   보너스 1 FinanceFeatureEngineer(BaseEstimator)
│   │   ├── baseline.py             #   if-else 규칙 6개
│   │   ├── metrics.py              #   분류·회귀 지표
│   │   └── utils.py                #   로그, 그림 설정(Arial+AppleGothic 글꼴, 로그 축 눈금), 마크다운 표
│   ├── steps/                      # run_all.py가 차례로 실행하는 단계
│   │   ├── explore_data.py         #   0. 데이터 탐색
│   │   ├── run_baseline.py         #   1. 규칙 기반 베이스라인
│   │   ├── check_pipeline.py       #   2. 누수·전처리 점검
│   │   ├── run_regression.py       #   3. 회귀 (Ridge, Lasso)
│   │   ├── run_classification.py   #   4. 분류 (불균형, 앙상블, GridSearchCV)
│   │   ├── run_policy.py           #   5. 임계값과 정책
│   │   ├── run_bonus.py            #   보너스 1, 3
│   │   ├── explain_models.py       #   모델 구조와 동작 그림 (고객 한 명 따라가기)
│   │   ├── visualize_models.py     #   모델이 경계를 배워 가는 그림과 웹 페이지
│   │   └── model_visual_template.html  # 위 웹 페이지의 틀
│   └── experiments/                # 필수 과정 밖의 비교 실험 (하나씩 따로 실행)
│       ├── compare_frameworks.py   #   실제 프레임워크와 비교 (uv run --extra compare로 실행)
│       ├── plot_lineage.py         #   신용 평가 계보 그림
│       ├── mini_automl.py          #   추가 수행: scikit-learn만으로 만든 작은 AutoML
│       └── run_automl.py           #   추가 수행: 탐색 방법 비교, 지금 모델과 비교
├── finance_data.csv                # 생성 데이터 (저장소 맨 위에 생김, *.csv라 git 제외)
├── models/                         # 저장한 모델(joblib), 메타데이터, 정책
├── results/                        # 스크립트가 남긴 숫자(JSON)
├── logs/                           # 실행 로그
├── figures/                        # 그림
├── docs/                           # 공부용 문서 00_*.md ~ 08_*.md, 발표 슬라이드 presentation.html, 움직이는 그림 model_visual.html
├── setup.sh                        # 준비 스크립트 (source ./setup.sh)
├── pyproject.toml, uv.lock, requirements.txt
└── README.md
```

전처리 → 학습 → 평가의 흐름과 누수 방지 위치는 [코드 흐름](docs/06_code_and_spec.md#전처리--학습--평가-흐름)에 있다.

## 설치 방법

Python 3.10 이상에서 동작한다. 개발과 검증은 Python 3.13.18, scikit-learn 1.9.1에서 했다.

**한 번에 준비하기 (Mac의 zsh·bash)**: 저장소 맨 위 폴더에서 실행한다.

```bash
source ./setup.sh
```

[setup.sh](setup.sh)는 [CabinMacSetupFile](https://github.com/Rara-rookie/CabinMacSetupFile)을 `~/.cache/codyssey`에 클론하고, 그 안의 `uv.sh`로 [uv](https://docs.astral.sh/uv/)를 활성화한 뒤 `uv sync --locked`로 라이브러리를 설치한다. uv가 없으면 관리자 권한 없이 `~/.local/bin`에 설치한다. Python은 `.python-version`에 적힌 버전을 uv가 받는다. 터미널 설정을 바꾸므로 `bash`가 아니라 `source`로 실행한다. 준비가 끝나면 이 문서의 `uv run ...` 명령을 그대로 쓴다. 새 터미널을 열어 `uv`를 찾지 못하면 같은 명령을 다시 실행한다.

`uv.sh`는 Python 3.12와 그 pip도 준비하고, 현재 터미널에 바탕 화면으로 가는 별칭 `d`를 만든다. 잠시 꺼 둔 `python`·`pip` 별칭은 `source ./setup.sh off`로 되돌린다.

uv가 이미 있으면 아래 명령만 실행해도 된다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgomp1`은 병렬 계산용이다. 선택 비교용 `uv sync --extra compare`(XGBoost)는 리눅스에서 `nvidia-nccl-cu12`를 함께 받는다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgomp1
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

라이브러리는 scikit-learn, pandas, numpy, matplotlib(필수), imbalanced-learn(SMOTE, 명세가 허용한 선택 라이브러리), joblib(모델 저장, scikit-learn 의존성)이다. XGBoost 2.1.4(명세가 허용한 선택 라이브러리)는 핵심 파이프라인에서는 쓰지 않고, [실제 프레임워크와 비교](docs/04_frameworks.md#비교-방법) 실험에서만 쓴다. 그래서 `pyproject.toml`에는 선택 그룹 `compare`로 두었고, `requirements.txt`에는 버전과 함께 들어 있다. 딥러닝 프레임워크는 쓰지 않는다.

## 실행 방법

모든 코드는 `src/`에 있고, 명령은 **저장소 맨 위 폴더에서** 실행한다. `src/data_gen.py`는 명세 원본 코드라 실행한 폴더에 `finance_data.csv`를 만든다. 그래서 맨 위에서 실행해야 데이터가 맨 위에 생기고, 다른 스크립트가 그 파일을 읽는다(`src/run_all.py`는 자동으로 맨 위에서 실행한다). `logs/`, `figures/`, `models/`, `results/`는 `src/common/config.py`가 저장소 맨 위 기준으로 정하므로 어디서 실행해도 같은 곳에 생긴다. pip으로 설치했다면 가상 환경을 켠 뒤 `uv run`을 빼고 `python ...`으로 실행한다.

```bash
uv run python src/run_all.py
```

위 명령은 아래 순서를 한 번에 실행한다. 단계별로 실행할 수도 있다.

| 순서 | 명령 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `uv run python src/data_gen.py` | 명세 코드로 데이터 생성 | `finance_data.csv` (git 제외) |
| 2 | `uv run python src/steps/explore_data.py` | 기본 통계, 불균형, Accuracy의 함정 | `logs/explore_data.log`, `figures/data_overview.png` |
| 3 | `uv run python src/steps/run_baseline.py` | 규칙 기반 베이스라인 | `logs/baseline.log`, `results/baseline.json` |
| 4 | `uv run python src/steps/check_pipeline.py` | 누수·대치·인코딩·SMOTE 점검 | `logs/check_pipeline.log` |
| 5 | `uv run python src/steps/run_regression.py` | Ridge/Lasso, 계수 그래프 | `logs/regression.log`, `figures/regression_*.png`, `models/credit_score_ridge.joblib` |
| 6 | `uv run python src/steps/run_classification.py` | 분류 모델 7종, GridSearchCV, 혼동 행렬, ROC, 특징 중요도 | `logs/classification.log`, `figures/clf_*.png`, `models/overdue_*.joblib` |
| 7 | `uv run python src/steps/run_policy.py` | 임계값과 3구간 정책 (6 다음에 실행) | `logs/policy.log`, `figures/policy_threshold.png`, `models/policy.json` |
| 8 | `uv run python src/steps/run_bonus.py` | 파생변수 효과, Learning Curve (6 다음에 실행) | `logs/bonus.log`, `figures/bonus_learning_curve.png` |
| 9 | `uv run python src/steps/explain_models.py` | 고객 한 명으로 모델 동작 따라가기 (6, 7 다음에 실행) | `logs/explain_models.log`, `figures/explain_*.png` |
| 10 | `uv run python src/steps/visualize_models.py` | 모델이 경계를 배워 가는 과정 그리기 (9 다음에 실행) | `docs/model_visual.html`, `figures/explain_learning_map.png`, `figures/explain_first_question.png` |

계보 그림([신용 평가와 표 데이터 분류의 계보](docs/05_lineage.md#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가))은 `run_all`에 없고 데이터·학습 없이 따로 만든다: `uv run python src/experiments/plot_lineage.py` → `figures/credit_lineage.png`, `logs/plot_lineage.log`.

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

**추가 수행 (AutoML 비교)**: 위 단계를 마친 뒤 따로 실행한다. 이 컴퓨터에서 약 8분 걸렸다. 설명은 [docs/08_automl.md](docs/08_automl.md)에 있다.

```bash
uv run python src/experiments/run_automl.py
```

**재현 방법 (Seed)**
- 데이터: `src/data_gen.py`의 `np.random.seed(42)`. 누가 실행해도 같은 파일(연체 1,201건)이 나온다.
- 분할: `train_test_split(..., random_state=42, stratify=is_overdue)`. 회귀와 분류가 **같은 행**을 Train/Test로 쓴다.
- 교차검증: 분류는 `StratifiedKFold(5, shuffle=True, random_state=42)`, 회귀는 `KFold(5, shuffle=True, random_state=42)`. 모든 스크립트가 `src/common/data.py`의 `cv_splitter()`로 같은 fold를 쓴다.
- 모델, SMOTE, 순열 중요도: `random_state=42`. 설정은 [src/common/config.py](src/common/config.py)에 모았다.
- 같은 명령을 다시 실행하면 로그의 숫자가 그대로 나온다. 실행 시간(초, ms)만 컴퓨터 상태에 따라 다르다.
