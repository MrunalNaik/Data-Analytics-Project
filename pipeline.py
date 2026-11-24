"""Data loading, model training, tuning and evaluation (no Streamlit code here)."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:  # the app shows a warning and falls back to sklearn boosting
    HAS_CATBOOST = False

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
DATA_PATH = "Phising_Training_Dataset.csv"
TARGET = "Phishing"
LR_NAME = "Logistic Regression"
BOOST_NAME = "CatBoost" if HAS_CATBOOST else "Gradient Boosting"

# GridSearchCV search spaces (section 5.1 of the plan).
PARAM_GRIDS = {
    LR_NAME: {"C": [0.01, 0.1, 1, 10, 100]},
    BOOST_NAME: ({"depth": [4, 6, 8], "learning_rate": [0.03, 0.1, 0.3]} if HAS_CATBOOST
                 else {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.1, 0.3]}),
}
TUNING_SCORING = "f1"  # balances phishing recall and precision; recall alone favours flagging everything


def load_data(source=DATA_PATH):
    """Return a DataFrame of the 30 coded features (-1/0/1) plus `Phishing` (1 = phishing, 0 = legitimate)."""
    df = pd.read_csv(source).drop(columns=["key"])  # `key` is a row id, not a feature
    df[TARGET] = (df["Result"] == -1).astype(int)  # in this dataset Result -1 = phishing, 1 = legitimate
    return df.drop(columns=["Result"])


def split_data(df):
    """Stratified 80/20 train/test split with the fixed seed."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def make_models():
    """Return the two untrained baseline models with the hyperparameters from the plan."""
    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    if HAS_CATBOOST:
        boost = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, random_seed=SEED,
                                   verbose=0, allow_writing_files=False, thread_count=-1)
    else:
        boost = HistGradientBoostingClassifier(random_state=SEED)
    return {LR_NAME: lr, BOOST_NAME: boost}


def cv_splitter():
    """Stratified K-fold splitter shared by cross-validation and grid search."""
    return StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)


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
    if name == LR_NAME:
        return pd.Series(model.coef_[0], index=X_te.columns)
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=X_te.columns)
    pi = permutation_importance(model, X_te, y_te, scoring="f1", n_repeats=5, random_state=SEED)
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


def tune_models(df):
    """GridSearchCV on the training split for each model; returns best params, CV score and test metrics."""
    X_tr, X_te, y_tr, y_te = split_data(df)
    out = {}
    for name, model in make_models().items():
        gs = GridSearchCV(model, PARAM_GRIDS[name], scoring=TUNING_SCORING, cv=cv_splitter(), n_jobs=1)
        gs.fit(X_tr, y_tr)
        res = evaluate_model(name, gs.best_estimator_, X_tr, X_te, y_tr, y_te, with_cv=False)
        out[name] = dict(best_params=gs.best_params_, best_cv=gs.best_score_, metrics=res["metrics"])
    return out


def dedup_check(df):
    """Robustness check: test metrics after removing rows with identical features and label."""
    deduped = df.drop_duplicates()
    X_tr, X_te, y_tr, y_te = split_data(deduped)
    metrics = {name: evaluate_model(name, m, X_tr, X_te, y_tr, y_te, with_cv=False)["metrics"]
               for name, m in make_models().items()}
    return len(deduped), metrics


def phishing_rate_by_value(df):
    """Per feature and coded value (-1/0/1): % of sites that are phishing, and row count."""
    rows = []
    for col in df.columns.drop(TARGET):
        for val, g in df.groupby(col)[TARGET]:
            rows.append(dict(Feature=col, Value=int(val), PhishingRate=g.mean() * 100, Count=len(g)))
    return pd.DataFrame(rows)


def top_features(df, n=10):
    """The `n` features most correlated (absolute Pearson) with the phishing label."""
    corr = df.corr()[TARGET].drop(TARGET).abs()
    return corr.sort_values(ascending=False).head(n).index.tolist()


def random_test_example(X_te, y_te, results, rng):
    """Pick a random held-out row and return its features, true label and each model's phishing probability."""
    i = int(rng.integers(len(X_te)))
    row = X_te.iloc[[i]]
    probs = {name: float(r["model"].predict_proba(row)[:, 1][0]) for name, r in results.items()}
    return row, int(y_te.iloc[i]), probs


def threshold_curve(y_true, proba, thresholds=np.linspace(0.05, 0.95, 19)):
    """Precision, recall and F1 at a range of decision thresholds (for the trade-off chart)."""
    rows = []
    for t in thresholds:
        m, _ = test_metrics(y_true, proba, t)
        rows.append(dict(Threshold=round(float(t), 2), **m))
    return pd.DataFrame(rows)
