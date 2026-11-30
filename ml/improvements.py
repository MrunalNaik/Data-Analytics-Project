"""Phase 6: hyperparameter tuning (GridSearchCV) and the duplicate-row robustness check."""
from sklearn.model_selection import GridSearchCV

from ml.data import cv_splitter, split_data
from ml.evaluation import evaluate_model
from ml.models import BOOST_NAME, HAS_CATBOOST, LR_NAME, make_models

# GridSearchCV search spaces. "model__" targets the model step of the pipeline (after the imputer).
PARAM_GRIDS = {
    LR_NAME: {"model__C": [0.01, 0.1, 1, 10, 100]},
    BOOST_NAME: ({"model__depth": [4, 6, 8], "model__learning_rate": [0.03, 0.1, 0.3]} if HAS_CATBOOST
                 else {"model__max_depth": [4, 6, 8], "model__learning_rate": [0.03, 0.1, 0.3]}),
}
TUNING_SCORING = "f1"  # balances phishing recall and precision; recall alone favours flagging everything


def tune_models(df):
    """GridSearchCV on the training split for each model; returns best params, CV score and test metrics."""
    X_tr, X_te, y_tr, y_te = split_data(df)
    out = {}
    for name, model in make_models().items():
        gs = GridSearchCV(model, PARAM_GRIDS[name], scoring=TUNING_SCORING, cv=cv_splitter(), n_jobs=1)
        gs.fit(X_tr, y_tr)
        res = evaluate_model(name, gs.best_estimator_, X_tr, X_te, y_tr, y_te, with_cv=False)
        best = {k.removeprefix("model__"): v for k, v in gs.best_params_.items()}
        out[name] = dict(best_params=best, best_cv=gs.best_score_, metrics=res["metrics"])
    return out


def dedup_check(df):
    """Robustness check: test metrics after removing rows with identical features and label."""
    deduped = df.drop_duplicates()
    X_tr, X_te, y_tr, y_te = split_data(deduped)
    metrics = {name: evaluate_model(name, m, X_tr, X_te, y_tr, y_te, with_cv=False)["metrics"]
               for name, m in make_models().items()}
    return len(deduped), metrics
