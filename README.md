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

| File | Contents |
|---|---|
| `pipeline.py` | Data loading, training, cross-validation, GridSearchCV tuning, metrics (no Streamlit code) |
| `app.py` | Streamlit UI only |
| `requirements.txt` | Pinned library versions |
| `Phising_Training_Dataset.csv` | Labelled data (8,955 rows). The only file used for training and evaluation |

## App layout

- **Dashboard 1: Data & patterns** shows class balance, phishing rate by feature value for the top 10 features, a feature explorer, and a correlation heatmap.
- **Dashboard 2: Model comparison** shows the metrics table, precision/recall/F1 bars, ROC curves, confusion matrices, and feature importance. It also has a decision-threshold slider, a GridSearchCV before/after table (button, about 1 minute) and a duplicate-row robustness check.
- **Try a website** picks a random held-out test row and shows both models' predictions.
- **Conclusion** gives the recommended model, the limitations, and future work.

Each tab has its own link (`?tab=...` in the URL), which makes report screenshots easier.

## Method

- Drop `key` (row id). Target: `Phishing = 1` if `Result == -1`, so phishing is the positive class.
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
