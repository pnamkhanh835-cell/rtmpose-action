"""Action classifiers + cross-validated evaluation (grouped by person or clip, no leakage)."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import ACTIONS
from .rules import RuleThresholds, classify_window

MODELS = ["rules", "rf", "svm", "mlp"]


class LabelEncoded:
    """Train on integer labels, predict string labels.

    Works around a scikit-learn 1.7 bug: MLPClassifier(early_stopping=True) crashes with
    string class labels ("ufunc 'isnan' not supported").
    """

    def __init__(self, model):
        self.model = model
        self.classes_ = None

    def fit(self, X, y):
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        self.model.fit(X, yi)
        return self

    def predict(self, X):
        return self.classes_[np.asarray(self.model.predict(X), dtype=int)]


def build_model(name: str, seed: int = 0):
    return LabelEncoded(_build_model(name, seed))


def _build_model(name: str, seed: int = 0):
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced"))
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                                                             early_stopping=True, random_state=seed))
    raise ValueError(name)


def metrics(y_true, y_pred, labels=ACTIONS) -> dict:
    present = [l for l in labels if l in set(y_true) | set(y_pred)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class_f1": {l: float(v) for l, v in zip(present, f1_score(
            y_true, y_pred, labels=present, average=None, zero_division=0))},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(labels),
        "n_samples": int(len(y_true)),
    }


def predict_rules(rule_inputs, th: RuleThresholds = RuleThresholds()):
    return np.array([classify_window(a, k, th) for a, k in rule_inputs])


def cross_validate(data: dict, model_name: str, split: str = "person", folds: int = 5, seed: int = 0):
    """Out-of-fold predictions. split='person' (harder, realistic) or 'clip'."""
    y = data["y"]
    if model_name == "rules":
        t0 = time.perf_counter()
        pred = predict_rules(data["rule_inputs"])
        dt = (time.perf_counter() - t0) / len(y) * 1e3
        m = metrics(y, pred)
        m.update(ms_per_window=dt, split=split, folds=0)
        return pred, m

    groups = data[split]
    n_groups = len(np.unique(groups))
    k = min(folds, n_groups)
    if k < 2:
        raise ValueError(f"Need >=2 distinct {split} groups for cross-validation, got {n_groups}. "
                         "Record more people/clips or use --split clip.")
    pred = np.empty_like(y)
    times = []
    for tr, te in GroupKFold(n_splits=k).split(data["X"], y, groups):
        model = build_model(model_name, seed)
        model.fit(data["X"][tr], y[tr])
        t0 = time.perf_counter()
        pred[te] = model.predict(data["X"][te])
        times.append((time.perf_counter() - t0) / len(te) * 1e3)
    m = metrics(y, pred)
    m.update(ms_per_window=float(np.mean(times)), split=split, folds=k)
    return pred, m
