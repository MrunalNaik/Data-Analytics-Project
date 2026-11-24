"""Streamlit UI: phishing website detection, Logistic Regression vs CatBoost (UI only; ML lives in pipeline.py)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import pipeline as pl

st.set_page_config(page_title="Phishing Detection: LR vs CatBoost", layout="wide")

# Validated colors: models = blue/orange, classes = violet/aqua (aqua needs visible labels, which every chart has).
MODEL_COLORS = {pl.LR_NAME: "#2a78d6", pl.BOOST_NAME: "#eb6834"}
CLASS_COLORS = {"Phishing": "#6250d6", "Legitimate": "#1baf7a"}
SEQ_BLUE = ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]
DIVERGING = [[0, "#d03b3b"], [0.5, "#f0efec"], [1, "#2a78d6"]]
CLASS_LABELS = {1: "Phishing", 0: "Legitimate"}


@st.cache_data
def get_data():
    """Load and prepare the labelled training dataset once."""
    return pl.load_data()


@st.cache_resource(show_spinner="Training both models (about 10 seconds on first load)...")
def get_results():
    """Train and evaluate both baseline models once per session."""
    return pl.run_experiment(get_data())


@st.cache_data(show_spinner=False)
def get_tuning():
    """Run GridSearchCV for both models (about a minute); cached after the first run."""
    return pl.tune_models(get_data())


@st.cache_data
def get_dedup_check():
    """Test metrics after removing duplicate rows (robustness check)."""
    return pl.dedup_check(get_data())


def plot(fig, **layout):
    """Render a Plotly figure with shared layout defaults."""
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend_title_text="", **layout)
    st.plotly_chart(fig, width="stretch")


def confusion_fig(cm, title):
    """Heatmap of a 2x2 confusion matrix with counts in each cell."""
    labels = ["Legitimate", "Phishing"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale=SEQ_BLUE,
                    labels=dict(x="Predicted", y="Actual", color="Sites"))
    fig.update_layout(title=title, coloraxis_showscale=False)
    return fig


def cm_caption(cm):
    """One-line description of false negatives (missed phishing) and false alarms."""
    tn, fp, fn, tp = cm.ravel()
    return f"Missed phishing (false negatives): **{fn}** · False alarms (false positives): **{fp}**"


df = get_data()
results, X_te, y_te = get_results()

st.title("Phishing Website Detection")
st.caption("Logistic Regression vs " + pl.BOOST_NAME + " on `Phising_Training_Dataset.csv` "
           f"(80/20 stratified split, seed {pl.SEED}). Phishing is the positive class.")
if not pl.HAS_CATBOOST:
    st.warning("catboost is not installed, so scikit-learn HistGradientBoosting is used instead.")

TAB_LABELS = ["Dashboard 1: Data & patterns", "Dashboard 2: Model comparison", "Try a website", "Conclusion"]
tab1, tab2, tab3, tab4 = st.tabs(TAB_LABELS, key="tab", bind="query-params")  # active tab is kept in the URL

# --------------------------------------------------------------------------- Dashboard 1
with tab1:
    n, n_ph = len(df), int(df[pl.TARGET].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total sites", f"{n:,}")
    c2.metric("Phishing", f"{n_ph:,}", f"{n_ph / n:.1%} of sites", delta_color="off", delta_arrow="off")
    c3.metric("Legitimate", f"{n - n_ph:,}", f"{(n - n_ph) / n:.1%} of sites", delta_color="off", delta_arrow="off")
    st.caption("Every feature is pre-coded: **-1** = suspicious, **0** = uncertain, **1** = legitimate-looking "
               "(some features only take -1/1). The data holds no raw URLs. Quality checks: no missing values; "
               f"once the `key` id is dropped, {int(df.duplicated().sum()):,} rows repeat an earlier row exactly "
               "(see the robustness check in Dashboard 2).")

    left, right = st.columns([1, 2])
    with left:
        counts = df[pl.TARGET].map(CLASS_LABELS).value_counts().rename_axis("Class").reset_index(name="Sites")
        fig = px.pie(counts, names="Class", values="Sites", hole=0.55, color="Class",
                     color_discrete_map=CLASS_COLORS)
        fig.update_traces(textinfo="label+percent", marker_line_width=2, marker_line_color="white")
        plot(fig, title="Class distribution", showlegend=True)
    with right:
        top = pl.top_features(df, 10)
        rates = pl.phishing_rate_by_value(df)
        rates = rates[rates.Feature.isin(top)].assign(Value=lambda d: d.Value.astype(str))
        fig = px.bar(rates, x="Feature", y="PhishingRate", color="Value", barmode="group",
                     category_orders={"Feature": top, "Value": ["-1", "0", "1"]},
                     color_discrete_map={"-1": "#184f95", "0": "#3987e5", "1": "#9ec5f4"},  # ordinal blue ramp
                     hover_data={"Count": True, "PhishingRate": ":.1f"},
                     labels={"PhishingRate": "Phishing rate (%)", "Value": "Feature value"})
        fig.update_layout(bargap=0.25, bargroupgap=0.08)
        plot(fig, title="Phishing rate by feature value: 10 most discriminating features")
    rate_of = rates.set_index(["Feature", "Value"]).PhishingRate
    st.markdown(f"**Notable patterns:** sites with `URL_of_Anchor = -1` are {rate_of['URL_of_Anchor', '-1']:.0f}% "
                f"phishing; sites with `SSLfinal_State = -1` are {rate_of['SSLfinal_State', '-1']:.0f}% phishing.")

    st.subheader("Feature explorer")
    feat = st.selectbox("Feature", df.columns.drop(pl.TARGET), index=list(df.columns).index("SSLfinal_State"))
    fx = (df.assign(Class=df[pl.TARGET].map(CLASS_LABELS)).groupby([feat, "Class"]).size()
          .reset_index(name="Sites").assign(**{feat: lambda d: d[feat].astype(str)}))
    fig = px.bar(fx, x=feat, y="Sites", color="Class", barmode="group", text="Sites",
                 color_discrete_map=CLASS_COLORS, category_orders={feat: ["-1", "0", "1"]})
    plot(fig, title=f"Sites per class for each value of {feat}", xaxis_title=f"{feat} value")

    st.subheader("Correlation heatmap")
    corr = df.corr()
    fig = px.imshow(corr, color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
    fig.update_xaxes(tickangle=-60)
    plot(fig, height=750, title="Pearson correlation between features and the Phishing label")
    st.caption("Blue = positive correlation, red = negative, gray = none. The last row/column is the label: "
               "negative values mean a feature's suspicious (-1) value goes with phishing.")

# --------------------------------------------------------------------------- Dashboard 2
with tab2:
    st.info("**Main metric: recall on the phishing class.** A missed phishing site (false negative) can cost a "
            "user their credentials; a false alarm only costs a click. Recall = share of phishing sites caught.")

    table = pd.DataFrame({
        name: {**r["metrics"], "CV F1": r["cv_f1"], "CV F1 std": r["cv_f1_std"], "CV Recall": r["cv_recall"],
               "Train accuracy": r["train_acc"], "Fit time (s)": r["fit_time"]}
        for name, r in results.items()}).T
    lower_is_better = ["CV F1 std", "Fit time (s)"]
    styled = (table.style.format("{:.4f}").format("{:.2f}", subset=["Fit time (s)"])
              .highlight_max(subset=table.columns.difference(lower_is_better), props="font-weight:bold;background-color:rgba(42,120,214,0.18)")
              .highlight_min(subset=lower_is_better, props="font-weight:bold;background-color:rgba(42,120,214,0.18)"))
    st.subheader("Metrics (test set unless marked CV/Train)")
    st.dataframe(styled)
    st.caption("Best value per column is highlighted. CV = 5-fold stratified cross-validation on the training split. "
               "The gap between train and test accuracy shows how much each model overfits.")

    left, right = st.columns(2)
    with left:
        bars = (table[["Precision", "Recall", "F1"]].rename_axis("Model").reset_index()
                .melt(id_vars="Model", var_name="Metric", value_name="Score"))
        fig = px.bar(bars, x="Metric", y="Score", color="Model", barmode="group", text_auto=".3f",
                     color_discrete_map=MODEL_COLORS)
        fig.update_yaxes(range=[0.8, 1])
        plot(fig, title="Precision, recall and F1 (phishing class)", bargap=0.3, bargroupgap=0.08)
    with right:
        fig = go.Figure()
        for name, r in results.items():
            fpr, tpr = r["roc"]
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {r['metrics']['AUC']:.3f})",
                            line=dict(color=MODEL_COLORS[name], width=2))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(color="#a3a29b", width=1, dash="dash"))
        plot(fig, title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate (recall)",
             legend=dict(x=0.45, y=0.1))

    st.subheader("Confusion matrices (threshold 0.5)")
    cols = st.columns(2)
    for col, (name, r) in zip(cols, results.items()):
        with col:
            plot(confusion_fig(r["cm"], name))
            st.markdown(cm_caption(r["cm"]))

    st.subheader("Top 10 features per model")
    cols = st.columns(2)
    for col, (name, r) in zip(cols, results.items()):
        imp = r["importance"]
        top_imp = imp.reindex(imp.abs().sort_values(ascending=False).index).head(10)[::-1]
        signed = name == pl.LR_NAME
        fig = px.bar(x=top_imp.values, y=top_imp.index, orientation="h",
                     color_discrete_sequence=[MODEL_COLORS[name]],
                     labels=dict(x="Coefficient" if signed else "Importance", y=""))
        with col:
            plot(fig, title=name + (" coefficients" if signed else " feature importance"))
            st.caption("Coefficient sign: positive = a higher feature value pushes toward phishing. Since -1 means "
                       "'suspicious', a negative coefficient means the suspicious value raises the phishing risk." if signed
                       else "Higher = the feature is used more by the trees (no direction).")

    st.subheader("Decision threshold: recall vs precision trade-off")
    t_cols = st.columns([1, 2])
    with t_cols[0]:
        model_name = st.radio("Model", list(results), horizontal=True)
        thr = st.slider("Flag a site as phishing when its phishing probability is at least",
                        0.05, 0.95, 0.5, 0.05)
        r = results[model_name]
        m, cm = pl.test_metrics(y_te, r["proba"], thr)
        base, _ = pl.test_metrics(y_te, r["proba"], 0.5)
        mc = st.columns(2)
        for i, k in enumerate(["Recall", "Precision", "F1", "Accuracy"]):
            mc[i % 2].metric(k, f"{m[k]:.3f}", f"{m[k] - base[k]:+.3f} vs 0.5")
        plot(confusion_fig(cm, f"{model_name} at threshold {thr:.2f}"), height=320)
        st.markdown(cm_caption(cm))
    with t_cols[1]:
        curve = pl.threshold_curve(y_te, r["proba"]).melt(id_vars="Threshold", var_name="Metric", value_name="Score")
        curve = curve[curve.Metric.isin(["Precision", "Recall", "F1"])]
        fig = px.line(curve, x="Threshold", y="Score", color="Metric", markers=True,
                      color_discrete_map={"Recall": "#6250d6", "Precision": "#1baf7a", "F1": "#eda100"})
        fig.update_traces(line_width=2, marker_size=8)
        fig.add_vline(x=thr, line_dash="dot", line_color="#52514e", annotation_text=f"threshold {thr:.2f}")
        plot(fig, title=f"{model_name}: metrics across thresholds", hovermode="x unified")
        st.caption("Lowering the threshold catches more phishing (higher recall) at the cost of more false alarms "
                   "(lower precision). For phishing protection a threshold below 0.5 is often the better choice.")

    st.subheader("Hyperparameter tuning (GridSearchCV)")
    grid_desc = "; ".join(f"{k}: {v}" for k, v in pl.PARAM_GRIDS.items())
    st.caption(f"5-fold stratified grid search on the training split, scoring = {pl.TUNING_SCORING}. "
               f"Grids: {grid_desc}. The test set is only used to report the before/after numbers.")
    if st.button("Run tuning (about 1 minute the first time)", type="primary") or st.session_state.get("tuned"):
        st.session_state["tuned"] = True
        with st.spinner("Running GridSearchCV..."):
            tuned = get_tuning()
        rows = []
        for name, r in results.items():
            rows.append({"Model": name, "Version": "Before (plan defaults)", "Params": "default",
                         **r["metrics"]})
            t = tuned[name]
            rows.append({"Model": name, "Version": "After (tuned)", "Params": str(t["best_params"]),
                         **t["metrics"]})
        st.dataframe(pd.DataFrame(rows).style.format("{:.4f}", subset=["Accuracy", "Precision", "Recall", "F1", "AUC"]),
                     hide_index=True)

    with st.expander("Robustness check: remove duplicate rows"):
        n_unique, dedup = get_dedup_check()
        st.write(f"After dropping `key`, only {n_unique:,} of {len(df):,} rows are unique. Duplicates can land "
                 "in both train and test, which could inflate scores. Re-running on the de-duplicated data:")
        st.dataframe(pd.DataFrame(dedup).T.style.format("{:.4f}"))
        st.caption("The numbers barely move and the ranking is unchanged, so duplicates do not explain the results.")

# --------------------------------------------------------------------------- Try a website
with tab3:
    st.write("Pick a random site from the **held-out test split** (never seen during training) and compare "
             "each model's verdict with the true label.")
    if st.button("Pick a random test site", type="primary") or "example_seed" not in st.session_state:
        st.session_state["example_seed"] = int(np.random.default_rng().integers(1_000_000_000))
    row, truth, probs = pl.random_test_example(X_te, y_te, results, np.random.default_rng(st.session_state["example_seed"]))
    st.markdown(f"**True label:** {CLASS_LABELS[truth]}")
    cols = st.columns(len(probs))
    for col, (name, p) in zip(cols, probs.items()):
        verdict = CLASS_LABELS[int(p >= 0.5)]
        col.metric(name, verdict, f"{'correct' if int(p >= 0.5) == truth else 'wrong'} · P(phishing) = {p:.1%}",
                   delta_color="normal" if int(p >= 0.5) == truth else "inverse", delta_arrow="off")
    st.dataframe(row.T.rename(columns=lambda _: "Value"), width=420)

# --------------------------------------------------------------------------- Conclusion
with tab4:
    lr, cb = results[pl.LR_NAME]["metrics"], results[pl.BOOST_NAME]["metrics"]
    lr_fn, cb_fn = results[pl.LR_NAME]["cm"][1, 0], results[pl.BOOST_NAME]["cm"][1, 0]
    st.subheader(f"Recommended model: {pl.BOOST_NAME}")
    st.markdown(f"""
- **Higher phishing recall:** {cb['Recall']:.3f} vs {lr['Recall']:.3f}, so it misses **{cb_fn}** phishing sites in
  the test set compared with **{lr_fn}** for Logistic Regression. It also leads on precision ({cb['Precision']:.3f} vs
  {lr['Precision']:.3f}), F1 ({cb['F1']:.3f} vs {lr['F1']:.3f}) and AUC ({cb['AUC']:.3f} vs {lr['AUC']:.3f}).
- **Why boosting wins:** the features interact (for example, a missing SSL certificate matters more on a young
  domain). Trees capture these combinations; a linear model can only add up the effect of each feature.
- **Logistic Regression is still useful** as a fast, transparent baseline: its signed coefficients explain *why* a
  site looks suspicious, and it trains in a fraction of the time.
- **Threshold:** lowering the decision threshold below 0.5 trades a few false alarms for even higher recall
  (see the slider in Dashboard 2).

**Limitations**
- The dataset is old (features from the mid-2010s); phishing techniques have changed, and attackers adapt to known detectors.
- Features are pre-computed. Several of them (page content, WHOIS age, traffic rank, Google index) need page
  downloads or external lookups, so this model cannot score a raw URL on its own.
- About 42% of rows are exact duplicates once the id is removed. A check on de-duplicated data gives almost the same results.

**Future work**
- Compare with XGBoost or LightGBM.
- Build a real feature extractor that computes these 30 features from a live URL.
- Package the model as a browser extension that warns users in real time.
""")
