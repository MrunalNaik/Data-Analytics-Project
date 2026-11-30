# Phishing Website Detection: Logistic Regression vs CatBoost

College data-analysis project. Two models predict whether a website is phishing or legitimate from 30 pre-coded
features. Results are presented in a Streamlit app with two dashboards.

## Run it (Windows)

```powershell
cd C:\projects\phishing_project
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux: use `python3 -m venv .venv` and `source .venv/bin/activate` instead.
Tested with Python 3.13. The app opens at http://localhost:8501. The first load takes about 10 seconds
while both models train; after that, results are cached.

## Files

```
app.py                  Start here: page header + the 4 tabs
ml/                     Machine learning (no Streamlit code)
  config.py             Settings: file path, seed 42, test size 0.2, 5 CV folds, valid values
  data.py               Load, clean, handle missing data, train/test split
  eda.py                Numbers behind Dashboard 1 (phishing rate by value, top features)
  models.py             Logistic Regression and CatBoost (each with a missing-value imputer)
  evaluation.py         Train + measure: metrics, confusion matrix, ROC, CV, feature importance
  improvements.py       GridSearchCV tuning and the duplicate-row check
  cleaned_dataset.py    Builds and saves the cleaned dataset the models actually use
ui/                     Web page (Streamlit), no ML logic
  cache.py              Runs the slow steps once and reuses the results
  charts.py             Colours and shared chart helpers
  tab_data.py           Dashboard 1: data and patterns
  tab_cleaned.py        Cleaned dataset: fixed cells highlighted, removed rows, download
  tab_models.py         Dashboard 2: model comparison, threshold slider, tuning
  tab_try.py            Try a website
  tab_conclusion.py     Conclusion
requirements.txt        Pinned library versions
Phising_Training_Dataset.csv   Labelled data (8,955 rows), the only file used for training and evaluation
Phising_Training_Dataset_cleaned.csv   Created by the app: the cleaned data (overwritten each run, not in git)
```

If the dataset is edited (a cell deleted, text typed in), refresh the browser page: the app re-cleans, retrains,
and overwrites `Phising_Training_Dataset_cleaned.csv`. The **Cleaned dataset** tab shows what was fixed.

## App layout

- **Dashboard 1: Data & patterns** shows class balance, phishing rate by feature value for the top 10 features, a feature explorer, and a correlation heatmap.
- **Dashboard 2: Model comparison** shows the metrics table, precision/recall/F1 bars, ROC curves, confusion matrices, and feature importance. It also has a decision-threshold slider, a GridSearchCV before/after table (button, about 1 minute) and a duplicate-row robustness check.
- **Try a website** picks a random held-out test row and shows both models' predictions.
- **Conclusion** gives the recommended model, the limitations, and future work.

Each tab has its own link (`?tab=...` in the URL), which makes report screenshots easier.

## Method

- Drop `key` (row id). Target: `Phishing = 1` if `Result == -1`, so phishing is the positive class.
- Missing data: blank, non-numeric or out-of-range cells become missing. A row with no valid `Result` is removed;
  a missing feature cell is filled with that column's most common value, learned from the training data only
  (a `SimpleImputer` inside each model's pipeline). The supplied file has no missing values, so this changes nothing
  for the results below, but the app keeps working if a cell is deleted.
- 80/20 stratified train/test split, seed 42. Cross-validation (5-fold stratified) and grid search use only the
  training split; the test split is used only for the reported metrics.
- Logistic Regression (`max_iter=1000`) vs CatBoost (300 iterations, depth 6, learning rate 0.1).

## Results (test set, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9252 | 0.9299 | 0.8967 | 0.9130 | 0.9762 |
| CatBoost | **0.9654** | **0.9750** | **0.9452** | **0.9598** | **0.9960** |

After GridSearchCV (scoring = F1): LR `C=0.1` → recall 0.8992, F1 0.9138; CatBoost `depth=6, learning_rate=0.3` →
recall 0.9503, F1 0.9601. Tuning gives only small gains; the plan's defaults were already close to the best settings.

**Summary**
1. CatBoost beats Logistic Regression on every metric. Phishing recall, the main metric, is 0.945 vs 0.897.
2. That means CatBoost misses 43 of the 784 phishing sites in the test set, compared with 81 for LR.
3. The strongest signals are `URL_of_Anchor` (value -1 → 99% phishing) and `SSLfinal_State` (-1 → 86% phishing).
4. Lowering the decision threshold below 0.5 raises recall further, at the cost of more false alarms.
5. Results hold on de-duplicated data (42% of rows are duplicates once `key` is dropped): CatBoost 0.961 vs LR 0.924 accuracy.
