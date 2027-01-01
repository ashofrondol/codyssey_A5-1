"""추가 수행: scikit-learn과 numpy만으로 만든 작은 AutoML (외부 AutoML 라이브러리는 쓰지 않는다).

AutoML 라이브러리들이 안에서 하는 일을 네 조각으로 나눠 직접 만들었다.
1. 탐색 공간: 모델 종류 + 하이퍼파라미터 + 파생변수 사용 여부를 한 번에 고른다 (auto-sklearn의 CASH).
2. 탐색 방법 4가지
   - random  : 무작위 (비교 기준)
   - halving : 적은 데이터로 여럿을 재고 1/3씩만 남긴다 (auto-sklearn 2.0의 successive halving)
   - tpe     : 좋았던 설정 근처를 더 자주 뽑는다 (Optuna의 기본 방법 TPE를 단순하게 만든 것)
   - flow2   : 싼 설정에서 출발해 한 걸음씩 움직이고, 개선이 싸게 될 모델에 차례를 준다 (FLAML의 FLOW2 + ECI)
3. 평가: 고정된 5-fold 교차검증. 전처리는 fold마다 새로 fit한다(preprocess.make_pipeline). Test는 받지 않는다.
4. 앙상블: 이미 채점한 모델들의 검증 예측을 하나씩 더해 가며 고른다 (AutoGluon, auto-sklearn의 greedy ensemble selection)

예산은 초가 아니라 '비용 단위'로 잰다. 초로 재면 컴퓨터가 바쁠 때마다 결과가 달라진다.
비용 1 = 로지스틱 회귀(또는 Ridge) 한 번의 5-fold 교차검증. 나머지 모델의 비용은 아래 cost 식으로 어림한다.
"""

from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common.config import SEED
from common.data import cv_splitter
from common.preprocess import make_pipeline

# ---------------------------------------------------------------- 1. 탐색 공간
# 파라미터: (최솟값, 최댓값, 로그 눈금인가, 정수인가, 싼 시작값)
REPEAT_COST = 0.2   # 이미 잰 설정을 다시 골랐을 때 매기는 비용
ENGINEER = {"engineer": (0, 1, False, True, 0)}   # 1이면 파생변수 생성기(보너스 1)를 붙인다
TREE = {"max_depth": (2, 16, True, True, 3), "min_samples_leaf": (1, 200, True, True, 30), **ENGINEER}
FOREST = {"n_estimators": (30, 300, True, True, 30), "min_samples_leaf": (1, 100, True, True, 30),
          "max_features": (0.2, 1.0, False, False, 0.4), **ENGINEER}
BOOST = {"max_iter": (30, 400, True, True, 30), "learning_rate": (0.01, 0.3, True, False, 0.1),
         "max_leaf_nodes": (3, 63, True, True, 4), "l2_regularization": (1e-3, 10, True, False, 1.0), **ENGINEER}
SPACES = {
    "clf": {
        "logistic": {"C": (1e-4, 100, True, False, 0.01), "balanced": (0, 1, False, True, 0), **ENGINEER},
        "tree": TREE, "forest": FOREST, "boosting": BOOST,
    },
    "reg": {"ridge": {"alpha": (1e-3, 1000, True, False, 1.0), **ENGINEER},
            "tree": TREE, "forest": FOREST, "boosting": BOOST},
}


def build(task, algo, cfg):
    """설정(dict)을 전처리까지 붙은 Pipeline으로 바꾼다."""
    p = {k: v for k, v in cfg.items() if k != "engineer"}
    clf = task == "clf"
    if algo == "logistic":
        model = LogisticRegression(C=p["C"], class_weight="balanced" if p["balanced"] else None, max_iter=2000)
    elif algo == "ridge":
        model = Ridge(alpha=p["alpha"])
    elif algo == "tree":
        model = (DecisionTreeClassifier if clf else DecisionTreeRegressor)(random_state=SEED, **p)
    elif algo == "forest":
        model = (RandomForestClassifier if clf else RandomForestRegressor)(random_state=SEED, n_jobs=1, **p)
    else:
        model = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
            random_state=SEED, early_stopping=False, **p)
    return make_pipeline(model, engineer=bool(cfg["engineer"]))


def cost(algo, cfg, frac=1.0):
    """5-fold 한 번의 비용 어림값. 실제 시간과의 관계는 run_automl.py가 로그에 남긴다."""
    if algo == "forest":
        c = cfg["n_estimators"] * (0.025 + 0.09 * cfg["max_features"])
    elif algo == "boosting":
        c = 0.75 + cfg["max_iter"] * (0.009 + 0.0007 * cfg["max_leaf_nodes"])
    else:
        return 1.0
    return max(1.0, c * (0.3 + 0.7 * frac))   # 데이터를 줄여도 준비 시간은 남으므로 비용이 0에 가까워지지 않는다


def decode(space, u):
    """0~1 벡터를 실제 설정으로 바꾼다. 모든 탐색 방법이 같은 0~1 공간에서 움직인다."""
    cfg = {}
    for x, (k, (lo, hi, log, integer, _)) in zip(np.clip(u, 0, 1), space.items()):
        v = np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))) if log else lo + x * (hi - lo)
        cfg[k] = int(round(v)) if integer else float(f"{v:.4g}")
    return cfg


def encode_start(space):
    """싼 시작값을 0~1 벡터로 바꾼다 (FLAML의 low-cost initial point)."""
    return np.array([(np.log(s / lo) / np.log(hi / lo)) if log else (s - lo) / (hi - lo)
                     for lo, hi, log, _, s in space.values()])


# ---------------------------------------------------------------- 3. 평가
@dataclass
class Trial:
    algo: str
    cfg: dict
    u: np.ndarray
    score: float             # CV 점수. 클수록 좋다 (분류 AUC, 회귀 −RMSE)
    cost: float
    oof: np.ndarray | None   # 검증 fold 예측을 모은 것. 앙상블이 쓴다
    frac: float = 1.0
    at: float = 0.0          # 이 채점을 마쳤을 때까지 쓴 비용


def _fold(task, algo, cfg, X, y, tr, va):
    m = build(task, algo, cfg).fit(X.iloc[tr], y.iloc[tr])
    return m.predict_proba(X.iloc[va])[:, 1] if task == "clf" else m.predict(X.iloc[va])


def score_folds(task, y, pred, folds):
    """fold마다 점수를 내고 평균한다. cross_val_score와 같은 방식이다."""
    y = np.asarray(y)
    if task == "clf":
        return float(np.mean([roc_auc_score(y[va], pred[va]) for _, va in folds]))
    return -float(np.mean([mean_squared_error(y[va], pred[va]) ** 0.5 for _, va in folds]))


@dataclass
class Evaluator:
    """학습 데이터와 예산을 들고 있는 채점기. 모든 탐색 방법이 이것만 부른다."""
    task: str
    X: object
    y: object
    budget: float
    parallel: Parallel
    spent: float = 0.0
    trials: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.space = SPACES[self.task]
        self.folds = list(cv_splitter(self.task == "clf").split(self.X, self.y))

    @property
    def left(self):
        return self.budget - self.spent

    def __call__(self, algo, u, frac=1.0, rng=None):
        """설정 하나를 채점한다. 예산을 넘기면 None. 이미 잰 설정은 다시 학습하지 않는다."""
        cfg = decode(self.space[algo], u)
        key = (algo, tuple(cfg.items()), frac)
        if key in self.cache:
            # 같은 설정만 되풀이해 고르면 예산이 줄지 않아 끝나지 않는다. 그래서 되풀이에도 작은 비용을 매긴다
            if self.left < REPEAT_COST:
                return None
            self.spent += REPEAT_COST
            return self.cache[key]
        c = cost(algo, cfg, frac)
        if c > self.left:
            return None
        folds = self.folds
        if frac < 1:   # 학습 부분만 줄이고 검증 부분은 그대로 둔다
            folds = [(rng.choice(tr, int(len(tr) * frac), replace=False), va) for tr, va in folds]
        parts = self.parallel(delayed(_fold)(self.task, algo, cfg, self.X, self.y, tr, va) for tr, va in folds)
        oof = np.empty(len(self.y))
        for (_, va), p in zip(folds, parts):
            oof[va] = p
        t = Trial(algo, cfg, np.clip(u, 0, 1), score_folds(self.task, self.y, oof, folds), c,
                  oof if frac == 1 else None, frac, self.spent + c)
        self.spent += c
        self.trials.append(t)
        self.cache[key] = t
        return t

    def full(self):
        """전체 데이터로 채점한 것만. 줄인 데이터의 점수는 서로 비교할 수 없다."""
        return [t for t in self.trials if t.frac == 1]

    def best(self):
        return max(self.full(), key=lambda t: t.score)


# ---------------------------------------------------------------- 2. 탐색 방법
def _random_point(ev, rng):
    algo = str(rng.choice(list(ev.space)))
    return algo, rng.random(len(ev.space[algo]))


def search_random(ev, rng):
    miss = 0
    while miss < 20:   # 남은 예산보다 비싼 설정만 20번 연속 나오면 끝낸다
        miss = miss + 1 if ev(*_random_point(ev, rng)) is None else 0


def search_halving(ev, rng, n=27, eta=3):
    """27개를 1/9 데이터로 → 9개를 1/3 데이터로 → 3개를 전체로. 예산이 남으면 새 27개로 되풀이한다."""
    while ev.left > 5:
        pool = [_random_point(ev, rng) for _ in range(n)]
        for frac in (1 / 9, 1 / 3, 1.0):
            done = [(t.score, i) for i, (a, u) in enumerate(pool) if (t := ev(a, u, frac, rng)) is not None]
            if not done:
                return
            pool = [pool[i] for _, i in sorted(done, reverse=True)[:max(1, len(done) // eta)]]


def search_tpe(ev, rng, startup=10, gamma=0.2, n_candidates=24):
    """지난 시도를 좋은 20%와 나머지로 나눠, 좋은 쪽에서 흔하고 나쁜 쪽에서 드문 설정을 고른다."""
    def log_density(x, pts, bw=0.15):
        """점마다 폭 bw의 종 모양을 세우고 더한다. 균등 분포 하나를 섞어 안 가 본 곳도 0이 되지 않게 한다."""
        z = np.exp(-0.5 * ((x[:, None, :] - pts[None]) / bw) ** 2) / (bw * np.sqrt(2 * np.pi))
        return np.log((z.sum(1) + 1) / (len(pts) + 1)).sum(1)

    miss = 0
    while miss < 20:
        hist = sorted(ev.trials, key=lambda t: -t.score)
        if len(hist) < startup:
            t = ev(*_random_point(ev, rng))
        else:
            k = max(2, int(np.ceil(gamma * len(hist))))
            good, bad = hist[:k], hist[k:]
            names = list(ev.space)
            pg = np.array([sum(t.algo == a for t in good) + 1 for a in names], float)
            pb = np.array([sum(t.algo == a for t in bad) + 1 for a in names], float)
            pg, pb = pg / pg.sum(), pb / pb.sum()
            algo = names[int(np.argmax([pg[i] / pb[i] if i in set(rng.choice(len(names), n_candidates, p=pg)) else -1
                                        for i in range(len(names))]))]
            d = len(ev.space[algo])
            G = np.array([t.u for t in good if t.algo == algo]).reshape(-1, d)
            B = np.array([t.u for t in bad if t.algo == algo]).reshape(-1, d)
            cand = rng.random((n_candidates, d))
            for i in range(n_candidates):
                j = rng.integers(len(G) + 1)
                if j < len(G):
                    cand[i] = np.clip(G[j] + rng.normal(0, 0.15, d), 0, 1)
            t = ev(algo, cand[int(np.argmax(log_density(cand, G) - log_density(cand, B)))])
        miss = miss + 1 if t is None else 0


class Flow2:
    """모델 하나의 지역 탐색. 무작위 방향으로 한 걸음, 나쁘면 반대 방향으로 한 걸음, 계속 실패하면 보폭을 줄인다."""

    def __init__(self, algo, space, rng, task):
        self.algo, self.rng, self.d, self.task = algo, rng, len(space), task
        self.x = encode_start(space)
        self.step, self.fails, self.pending = 0.1 * np.sqrt(self.d), 0, None
        self.best = None                                     # 가장 좋은 Trial
        self.spent = self.at_best = self.at_prev = 0.0       # 지금까지 쓴 비용 / 최고 기록을 세웠을 때 / 그 앞 기록 때
        self.gain = None                                     # 마지막 개선 폭

    def propose(self):
        if self.best is None:
            return self.x
        if self.pending is None:
            u = self.rng.normal(size=self.d)
            self.pending = self.step * u / np.linalg.norm(u)
            self.tried_back = False
            return self.x + self.pending
        self.tried_back = True
        return self.x - self.pending

    def update(self, t, charged):
        self.spent += charged
        if self.best is None or t.score > self.best.score:
            # 첫 채점의 개선 폭은 오차 전체로 본다(FLAML과 같다). 0으로 두면 그 모델은 다시 뽑히지 않는다
            first = 1 - t.score if self.task == "clf" else -t.score
            self.gain = first if self.best is None else t.score - self.best.score
            self.at_prev, self.at_best = self.at_best, self.spent
            self.best, self.x, self.pending, self.fails = t, t.u, None, 0
        elif self.tried_back:
            self.pending, self.fails = None, self.fails + 1
            if self.fails >= 2 ** (self.d - 1):
                self.step, self.fails = max(self.step / 2, 0.01), 0

    def eci(self, top):
        """개선에 들 것으로 어림한 비용(Estimated Cost for Improvement). 작을수록 먼저 차례를 받는다."""
        if self.best is None:
            return 0.0
        since, last = self.spent - self.at_best, self.at_best - self.at_prev
        own = max(since, last)                                # 같은 모델이 다시 좋아지는 데 들 비용
        if self.best is top:
            return own
        gap = top.score - self.best.score
        speed = max(self.gain, 1e-9) / max(last + since, 1e-9)  # 비용 1당 개선 폭
        return max(own, 2 * gap / speed)                      # 1등을 따라잡는 데 들 비용


def search_flow2(ev, rng):
    arms = [Flow2(a, s, rng, ev.task) for a, s in ev.space.items()]
    while arms:
        seen = [a.best for a in arms if a.best is not None]
        top = max(seen, key=lambda t: t.score) if seen else None
        inv = np.array([1 / max(a.eci(top), 1e-9) for a in arms])
        fresh = [i for i, a in enumerate(arms) if a.best is None]
        arm = arms[fresh[0]] if fresh else arms[rng.choice(len(arms), p=inv / inv.sum())]
        before = ev.spent
        t = ev(arm.algo, arm.propose())
        if t is None:
            arms.remove(arm)       # 다음 걸음이 남은 예산보다 비싸면 그 모델은 멈춘다
            continue
        arm.update(t, ev.spent - before)


STRATEGIES = {"random": search_random, "halving": search_halving, "tpe": search_tpe, "flow2": search_flow2}


# ---------------------------------------------------------------- 4. 앙상블
def greedy_ensemble(task, y, folds, trials, rounds=25, top=20):
    """검증 예측의 평균이 가장 좋아지는 모델을 한 번에 하나씩 더한다. 같은 모델을 여러 번 골라도 된다(= 무게).

    반환값: [(Trial, 무게)], 앙상블의 검증 예측
    """
    pool = sorted(trials, key=lambda t: -t.score)[:top]
    total, picks, history = np.zeros(len(y)), [], []
    for r in range(1, rounds + 1):
        scores = [score_folds(task, y, (total + t.oof) / r, folds) for t in pool]
        i = int(np.argmax(scores))
        total += pool[i].oof
        picks.append(i)
        history.append(scores[i])
    n = int(np.argmax(history)) + 1        # 점수가 가장 좋았던 때까지만 쓴다
    used, counts = np.unique(picks[:n], return_counts=True)
    members = [(pool[i], c / n) for i, c in zip(used, counts)]
    return members, sum(w * t.oof for t, w in members)


# ---------------------------------------------------------------- 묶음
class MiniAutoML:
    """fit(X, y)로 탐색 → 앙상블 → 전체 학습 데이터로 재학습. Test는 predict에서만 본다."""

    def __init__(self, task="clf", strategy="flow2", budget=300, seed=SEED, ensemble=True, n_jobs=5):
        self.task, self.strategy, self.budget = task, strategy, budget
        self.seed, self.ensemble, self.n_jobs = seed, ensemble, n_jobs

    def fit(self, X, y):
        with Parallel(n_jobs=self.n_jobs) as pool:
            ev = Evaluator(self.task, X, y, self.budget, pool)
            STRATEGIES[self.strategy](ev, np.random.default_rng(self.seed))
        self.ev_, self.best_ = ev, ev.best()
        self.model_ = build(self.task, self.best_.algo, self.best_.cfg).fit(X, y)
        self.members_ = []
        if self.ensemble:
            chosen, oof = greedy_ensemble(self.task, y, ev.folds, ev.full())
            self.ensemble_score_ = score_folds(self.task, y, oof, ev.folds)
            self.members_ = [(t, w, build(self.task, t.algo, t.cfg).fit(X, y)) for t, w in chosen]
        return self

    def _out(self, m, X):
        return m.predict_proba(X)[:, 1] if self.task == "clf" else m.predict(X)

    def predict_best(self, X):
        return self._out(self.model_, X)

    def predict_ensemble(self, X):
        return sum(w * self._out(m, X) for _, w, m in self.members_)
