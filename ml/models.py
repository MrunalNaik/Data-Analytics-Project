"""Phase 4: the two models, Logistic Regression and CatBoost, each with a missing-value imputer in front."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml import config

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:  # the app shows a warning and falls back to sklearn boosting
    HAS_CATBOOST = False

LR_NAME = "Logistic Regression"
BOOST_NAME = "CatBoost" if HAS_CATBOOST else "Gradient Boosting"


def with_imputer(model):
    """Wrap a model so missing feature cells are filled with the column's most common value first.

    The imputer is fitted on training data only (inside fit / each CV fold), so no test information leaks.
    Most-frequent is used because features are categories (-1/0/1); a mean such as 0.3 is not a valid code.
    """
    imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True).set_output(transform="pandas")
    return Pipeline([("impute", imputer), ("model", model)])


def make_models():
    """Return the two untrained baseline models (with imputation) and the hyperparameters from the plan."""
    lr = LogisticRegression(max_iter=1000, random_state=config.SEED)
    if HAS_CATBOOST:
        boost = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, random_seed=config.SEED,
                                   verbose=0, allow_writing_files=False, thread_count=-1)
    else:
        boost = HistGradientBoostingClassifier(random_state=config.SEED)
    return {LR_NAME: with_imputer(lr), BOOST_NAME: with_imputer(boost)}
