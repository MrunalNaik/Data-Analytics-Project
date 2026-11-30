"""Phase 5: train the models and measure them (metrics, confusion matrix, ROC, CV, feature importance)."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_validate

from ml import config
from ml.data import cv_splitter, split_data
from ml.models import LR_NAME, make_models


def test_metrics(y_true, proba, threshold=0.5):
    """Accuracy, precision, recall, F1 (phishing = positive class) and confusion matrix at a threshold."""
    pred = (proba >= threshold).astype(int)
    return dict(
        Accuracy=accuracy_score(y_true, pred),
        Precision=precision_score(y_true, pred, zero_division=0),
        Recall=recall_score(y_true, pred),
        F1=f1_score(y_true, pred),
    ), confusion_matrix(y_true, pred, labels=[0, 1])


def feature_importance(name, model, X_te, y_te):
    """LR: signed coefficients (+ pushes toward phishing). Boosting: built-in or permutation importance."""
    estimator = model.named_steps["model"]
    if name == LR_NAME:
        return pd.Series(estimator.coef_[0], index=X_te.columns)
    if hasattr(estimator, "feature_importances_"):
        return pd.Series(estimator.feature_importances_, index=X_te.columns)
    pi = permutation_importance(model, X_te, y_te, scoring="f1", n_repeats=5, random_state=config.SEED)
    return pd.Series(pi.importances_mean, index=X_te.columns)


def evaluate_model(name, model, X_tr, X_te, y_tr, y_te, with_cv=True):
    """Fit `model` on the training split and return test, train and (optionally) CV results."""
    res = {}
    if with_cv:  # CV uses only the training split so the test set is never fitted on
        cv = cross_validate(clone(model), X_tr, y_tr, cv=cv_splitter(),
                            scoring=["accuracy", "recall", "f1"])
        res.update(cv_acc=cv["test_accuracy"].mean(), cv_recall=cv["test_recall"].mean(),
                   cv_f1=cv["test_f1"].mean(), cv_f1_std=cv["test_f1"].std())
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    res["fit_time"] = time.perf_counter() - t0
    proba = model.predict_proba(X_te)[:, 1]
    metrics, cm = test_metrics(y_te, proba)
    metrics["AUC"] = roc_auc_score(y_te, proba)
    fpr, tpr, _ = roc_curve(y_te, proba)
    res.update(model=model, proba=proba, metrics=metrics, cm=cm, roc=(fpr, tpr),
               train_acc=accuracy_score(y_tr, model.predict(X_tr)),
               importance=feature_importance(name, model, X_te, y_te))
    return res


def run_experiment(df):
    """Train and evaluate both baseline models on the same split. Returns (results, X_te, y_te)."""
    X_tr, X_te, y_tr, y_te = split_data(df)
    results = {name: evaluate_model(name, m, X_tr, X_te, y_tr, y_te) for name, m in make_models().items()}
    return results, X_te, y_te


def threshold_curve(y_true, proba, thresholds=np.linspace(0.05, 0.95, 19)):
    """Precision, recall and F1 at a range of decision thresholds (for the trade-off chart)."""
    rows = []
    for t in thresholds:
        m, _ = test_metrics(y_true, proba, t)
        rows.append(dict(Threshold=round(float(t), 2), **m))
    return pd.DataFrame(rows)


def random_test_example(X_te, y_te, results, rng):
    """Pick a random held-out row and return its features, true label and each model's phishing probability."""
    i = int(rng.integers(len(X_te)))
    row = X_te.iloc[[i]]
    probs = {name: float(r["model"].predict_proba(row)[:, 1][0]) for name, r in results.items()}
    return row, int(y_te.iloc[i]), probs
