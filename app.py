"""Start here. Run with:  streamlit run app.py

This file only builds the page frame and the 4 tabs. The work is done elsewhere:
  ml/  -> machine learning (data.py, models.py, evaluation.py, improvements.py, eda.py, config.py)
  ui/  -> one file per tab (tab_data.py, tab_cleaned.py, tab_models.py, tab_try.py, tab_conclusion.py)
          + cache.py, charts.py
"""
import streamlit as st

from ml import config
from ml.models import BOOST_NAME, HAS_CATBOOST
from ui import cache, tab_cleaned, tab_conclusion, tab_data, tab_models, tab_try

st.set_page_config(page_title="Phishing Detection: LR vs CatBoost", layout="wide")

# 1. Load the data and train the models (cached, so this is slow only the first time)
version = cache.data_version()
df = cache.get_data(version)
quality = cache.get_quality(version)
results, X_te, y_te = cache.get_results(version)
cleaned, removed, filled_mask, cleaned_saved = cache.get_cleaned(version)  # also writes the cleaned CSV

# 2. Page header
st.title("Phishing Website Detection")
st.caption(f"Logistic Regression vs {BOOST_NAME} on `{config.DATA_PATH}` "
           f"(80/20 stratified split, seed {config.SEED}). Phishing is the positive class.")
if not HAS_CATBOOST:
    st.warning("catboost is not installed, so scikit-learn HistGradientBoosting is used instead.")

# 3. The five tabs (the active tab is kept in the URL, e.g. ?tab=Conclusion)
TAB_LABELS = ["Dashboard 1: Data & patterns", "Cleaned dataset", "Dashboard 2: Model comparison",
              "Try a website", "Conclusion"]
tab_1, tab_2, tab_3, tab_4, tab_5 = st.tabs(TAB_LABELS, key="tab", bind="query-params")
with tab_1:
    tab_data.render(df, quality)
with tab_2:
    tab_cleaned.render(cleaned, removed, filled_mask, quality, cleaned_saved)
with tab_3:
    tab_models.render(df, results, y_te, version)
with tab_4:
    tab_try.render(X_te, y_te, results)
with tab_5:
    tab_conclusion.render(results)
