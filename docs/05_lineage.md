# 신용 평가의 계보와 후속 방법

사람이 정한 규칙에서 통계 스코어카드, 트리와 앙상블로 이어진 흐름에서 이 과제의 방법이 어디쯤인지, 그리고 이 과제의 한계를 다음에 어떤 방법으로 풀 수 있는지 알 수 있다.

[← 이전: 실제 프레임워크와 비교](04_frameworks.md) · [README](../README.md) · [다음: 코드 흐름과 명세 대조 →](06_code_and_spec.md)

## 목차

- [신용 평가와 표 데이터 분류의 계보: 이 과제의 방법은 어디쯤인가](#신용-평가와-표-데이터-분류의-계보-이-과제의-방법은-어디쯤인가)
  - [1. 갈래마다 무엇이 바뀌었나](#1-갈래마다-무엇이-바뀌었나)
  - [2. 원문에서 확인한 핵심 문장](#2-원문에서-확인한-핵심-문장)
  - [3. 숫자로 본 흐름](#3-숫자로-본-흐름)
  - [4. 이 과제의 결과와 연결](#4-이-과제의-결과와-연결)
- [이 과제의 한계와 후속·현대 방법](#이-과제의-한계와-후속현대-방법)

## 신용 평가와 표 데이터 분류의 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: "이 고객에게 돈을 빌려줘도 될까?"라는 문제를 예전에는 어떻게 풀었고(사람의 규칙 → 통계 공식 → 트리·앙상블 → 딥러닝), 이 과제가 쓰는 방법이 그 흐름의 어디에 있는지, 그리고 공개 비교 연구의 숫자가 이 과제의 결과(로지스틱 회귀가 1등)와 어떻게 이어지는지.

![신용 평가와 표 데이터 분류의 계보](../figures/credit_lineage.png)

*그림: 가로 위치는 발표 순서다(연도에 비례하지 않음). 정확한 연도는 상자 안 숫자를 본다. 빨간 테두리 + 굵은 글씨가 이 과제가 쓰는 기술, 파란 상자는 여러 방법을 같은 데이터로 비교한 연구다. 실선은 앞 방법을 직접 고치거나 넓힌 관계, 점선은 생각을 물려받거나 비교한 관계다. 대표적인 연결만 그렸다. 그림은 `uv run python src/experiments/plot_lineage.py`로 다시 만든다(데이터·학습 없이 그림만 그린다).*

**이 과제는 계보의 거의 모든 갈래를 한 번씩 밟는다.** 베이스라인(①)은 가장 오래된 방식인 사람의 규칙이고, 최종 모델(②)은 신용 평가에서 지금도 가장 널리 쓰이는 로지스틱 회귀다. 비교 모델(③)은 1984\~2017년의 트리·앙상블이고, 불균형·임계값 처리(④)는 2000년대 초 연구다. ⑤의 표 데이터 딥러닝은 쓰지 않았다. 그 이유가 ⑤의 비교 연구에 있다. ①\~④는 그 방법을 설명한 절에서 이미 읽었을 것이다. 각 방법의 원 논문 인용도 그 절에 함께 있으므로, 여기서는 한눈에 보는 요약과 계보에만 필요한 논문을 더한다.

### 1. 갈래마다 무엇이 바뀌었나

| 갈래 | 한 줄 요약 | 자세히 |
|---|---|---|
| ① 전문가 규칙 | 사람이 경험으로 기준을 정한다. 이 과제의 베이스라인 | [성능 비교 리포트 끝](02_results.md#계보에서-본-자리-전문가-규칙) |
| ② 통계 스코어카드 | 과거 대출 기록으로 가중치를 계산한다(판별함수 1941, 로지스틱 회귀 1958, Ridge 1970, Lasso 1996). 이 과제의 최종 모델 | [모델 구조 2. 선형 모델](01_models.md#계보에서-본-자리-통계-스코어카드) |
| ③ 트리·앙상블 | 공식 대신 질문을 쌓고, 여러 그루를 합친다(1984\~2018). 이 과제의 비교 모델 | [모델 구조 끝](01_models.md#계보에서-본-자리-트리와-앙상블) |
| ④ 불균형·비용·평가 | "몇 % 맞혔나"에서 "어떤 실수를 얼마나"로(1995\~2006). 이 과제의 SMOTE, AUC, 임계값 | [임계값과 정책](03_policy.md#계보에서-본-자리-불균형비용평가) |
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
- **"이미 최고 점수 근처"라는 해석은 이 과제의 다른 숫자와도 맞는다.** 회귀 잔차 표준편차 30.1이 생성 노이즈 30과 같았고, Learning Curve에서 로지스틱 회귀의 검증 AUC가 2,560건부터 0.953\~0.954에 멈췄다([보너스 3](03_policy.md#보너스-3-learning-curve-분석)). 정답 공식이 선형이라 트리가 찾을 곡선·조합 효과가 없다.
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

---

[← 이전: 실제 프레임워크와 비교](04_frameworks.md) · [README](../README.md) · [다음: 코드 흐름과 명세 대조 →](06_code_and_spec.md)
