# Plan: Phishing Website Detection (Logistic Regression vs CatBoost)

Goal: predict whether a website is phishing or legitimate, compare two algorithms, and present the work in 2 Streamlit dashboards.

## 0. Starting point

The folder `phishing_project/` may already contain a first draft. Check what exists before writing anything, then review, run and improve it rather than rewriting from scratch.

- `pipeline.py`: data loading, training, evaluation (no Streamlit code)
- `app.py`: Streamlit UI with 3 tabs (Dashboard 1, Dashboard 2, Try a website)
- `requirements.txt`
- `Phising_Training_Dataset.csv`

If any of these are missing, create them following sections 3 to 6.

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # streamlit plotly pandas scikit-learn catboost
streamlit run app.py
```

If `catboost` fails to install, fall back to scikit-learn `HistGradientBoostingClassifier` (the code already does this) and tell me.

## 2. Dataset: what to do with it

The zip has two files. Treat them differently.

| File | Rows | Has label? | Use |
|---|---|---|---|
| `Phising_Training_Dataset.csv` | 8,955 | Yes (`Result`) | The only file used for training, validation and testing |
| `Phising_Testing_Dataset.csv` | 2,100 | **No** | Do not use for metrics. Optional: predict on it at the end as a demo |

Facts about the training file (already checked):

- Columns: `key` (row id) + 30 features + `Result`.
- Every feature is coded as `-1`, `0` or `1` (not raw URLs). Some features are only `-1`/`1`.
- `Result`: `-1` = phishing (3,921 rows, 43.8%), `1` = legitimate (5,034 rows, 56.2%). Mild imbalance, so use stratified splits.
- No missing values, no duplicate rows.

Steps:

1. Put `Phising_Training_Dataset.csv` in the project root, next to `app.py`. Keep the original file name.
2. Drop `key` (it is only an id and would leak order information).
3. Create target `Phishing = 1 if Result == -1 else 0`, so phishing is the positive class. This makes precision, recall and F1 describe phishing detection directly. Drop `Result`.
4. No scaling, imputation or encoding is needed. Features are already numeric and complete.
5. Split 80/20 with `stratify=y`, `random_state=42`. Never fit anything on the 20% test part.

Because the data holds pre-computed features and not URLs, a "paste a URL" box is not possible with this dataset, and a URL-length histogram is not possible either. Use per-feature charts instead (section 4).

## 3. Models

Use the same split, same metrics and same random seed for both.

- **Logistic Regression**: `LogisticRegression(max_iter=1000)`. Baseline, interpretable through coefficients.
- **CatBoost**: `CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, verbose=0, random_seed=42, allow_writing_files=False)`.

Evaluation for each model:

- Test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve
- Train accuracy (to check overfitting against test)
- 5-fold stratified cross-validation: mean accuracy, recall, F1 (and F1 std)
- Fit time
- Feature importance: LR signed coefficients (positive pushes toward phishing); CatBoost `feature_importances_`

Main metric to highlight: **recall on the phishing class**. A missed phishing site (false negative) is worse than a false alarm. Say this explicitly in the dashboard and the report.

Sanity check (from a quick run with scikit-learn gradient boosting as a stand-in for CatBoost): LR gets about 0.925 accuracy and 0.897 phishing recall; boosting gets about 0.96 accuracy and 0.95 recall. If your numbers are far from this, look for a bug (for example wrong label direction or `key` left in the features).

## 4. Dashboards (Streamlit + Plotly)

**Dashboard 1: Data and phishing patterns**

- KPI row: total sites, phishing count and %, legitimate count and %
- Donut chart of class distribution
- Grouped bars: phishing rate (%) by feature value (-1, 0, 1) for the 10 most discriminating features
- Feature explorer: dropdown to pick any feature and see counts per class
- Correlation heatmap
- Caption explaining the -1/0/1 coding

Findings worth quoting in the report: `URL_of_Anchor = -1` is about 99% phishing, `SSLfinal_State = -1` about 86%.

**Dashboard 2: Model comparison**

- Metrics table (test metrics, CV F1, CV recall, train accuracy, fit time) with best value per column highlighted
- Grouped bar chart of precision, recall and F1 per model
- Two confusion matrices side by side, with a caption showing false negatives and false alarms
- Feature importance, top 10, per model
- ROC curves for both models on one plot

**Tab 3: Try a website**

- Button picks a random row from the held-out test split, shows the true label and each model's prediction and phishing probability
- Optional bonus: let the user predict on `Phising_Testing_Dataset.csv` (unlabeled) and show the predicted phishing share

## 5. Improvements to add after it works

1. Hyperparameter tuning with `GridSearchCV` (scoring=`recall` or `f1`): LR `C`; CatBoost `depth` and `learning_rate`. Show before/after in a small table.
2. A decision-threshold slider (default 0.5) that updates precision, recall and the confusion matrix live, to show the recall vs precision trade-off.
3. Cache heavy work with `st.cache_data` / `st.cache_resource`.
4. A short "Conclusion" section in the app: recommended model, why, limitations (old dataset from 2015-era features, attackers adapt, some features need page content or WHOIS lookups), and future work (XGBoost or LightGBM, a real URL feature extractor, browser extension).

## 6. Code rules

- Keep ML logic in `pipeline.py` and UI only in `app.py`.
- Constants for seed (42) and test size (0.2) in one place.
- Add a short docstring to each function. No unused code.
- Do not use `Phising_Testing_Dataset.csv` for any reported metric.

## 7. Done when

- [ ] `streamlit run app.py` starts with no errors and no warnings about missing catboost
- [ ] Both dashboards render all charts listed in section 4
- [ ] Metrics are reproducible (same numbers on every run)
- [ ] Phishing recall is shown for both models and discussed
- [ ] README with run instructions and a 5-line summary of results

## 8. Report outline (for the teacher)

1. Problem and motivation
2. Dataset (source, size, features, coding, class balance, quality checks)
3. EDA (Dashboard 1 screenshots)
4. Methodology (split, models, CV, tuning)
5. Results (Dashboard 2 screenshots, metrics table, confusion matrices)
6. Discussion: interpretability (LR) vs accuracy (CatBoost), why boosting wins, recall focus
7. Conclusion, limitations, future work