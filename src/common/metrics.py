"""평가 지표 모음. 분류와 회귀를 같은 모양의 dict로 돌려준다."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def clf_metrics(y_true, y_pred, score=None):
    """분류 지표. score(연체 확률이나 위험 점수)가 있으면 AUC도 계산한다.

    score가 없으면 0/1 예측으로 AUC를 계산한다. 이때 ROC 곡선은 점 하나뿐이라
    AUC = (Recall + Specificity) / 2 와 같아진다.
    """
    s = y_pred if score is None else score
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, s),
    }


def reg_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }
