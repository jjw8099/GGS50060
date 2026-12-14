"""평가 지표: 논문과 같은 OA, Kappa, AA, OA_b, OA_nb + 클래스별 지표, 혼동행렬.

LCZ 클래스 순서(라벨 0~16): 1~10(건물형), A~G(자연형).
OA_b / OA_nb: 건물형(0~9) / 자연형(10~16)으로 묶은 2분류 관점에서
각 묶음에 속한 표본이 같은 묶음으로 분류된 비율(논문 표의 값이 0.9대인 것과 일치).
"""
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)

LCZ_NAMES = ["1 compact high", "2 compact mid", "3 compact low", "4 open high",
             "5 open mid", "6 open low", "7 lightweight low", "8 large low",
             "9 sparsely built", "10 heavy industry", "A dense trees", "B scattered trees",
             "C bush/scrub", "D low plants", "E bare rock/paved", "F bare soil/sand", "G water"]
BUILT = np.arange(10)


def lcz_metrics(y_true, y_pred, num_classes=17):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(cm) / cm.sum(1)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(num_classes), zero_division=0)
    tb = np.isin(y_true, BUILT); pb = np.isin(y_pred, BUILT)
    out = {
        "OA": float(accuracy_score(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "AA": float(np.nanmean(recall)),
        "OA_b": float((pb[tb]).mean()) if tb.any() else float("nan"),
        "OA_nb": float((~pb[~tb]).mean()) if (~tb).any() else float("nan"),
        "per_class": {LCZ_NAMES[k]: {"precision": float(prec[k]), "recall": float(rec[k]),
                                     "f1": float(f1[k]), "n": int(sup[k])}
                      for k in range(num_classes)},
        "confusion_matrix": cm.tolist(),
    }
    return out
