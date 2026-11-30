"""Dashboard 2: comparing the two models. Each section of the tab is one function."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml import evaluation, improvements
from ml.models import LR_NAME
from ui import cache
from ui.charts import MODEL_COLORS, cm_caption, confusion_fig, plot


def render(df, results, y_te, version):
    """Draw the whole Dashboard 2 tab."""
    st.info("**Main metric: recall on the phishing class.** A missed phishing site (false negative) can cost a "
            "user their credentials; a false alarm only costs a click. Recall = share of phishing sites caught.")
    table = show_metrics_table(results)
    show_bars_and_roc(results, table)
    show_confusion_matrices(results)
    show_feature_importance(results)
    show_threshold_slider(results, y_te)
    show_tuning(results, version)
    show_duplicate_check(df, version)


def show_metrics_table(results):
    """Table of every metric for both models, best value per column highlighted."""
    table = pd.DataFrame({
        name: {**r["metrics"], "CV F1": r["cv_f1"], "CV F1 std": r["cv_f1_std"], "CV Recall": r["cv_recall"],
               "Train accuracy": r["train_acc"], "Fit time (s)": r["fit_time"]}
        for name, r in results.items()}).T
    lower_is_better = ["CV F1 std", "Fit time (s)"]
    highlight = "font-weight:bold;background-color:rgba(42,120,214,0.18)"
    styled = (table.style.format("{:.4f}").format("{:.2f}", subset=["Fit time (s)"])
              .highlight_max(subset=table.columns.difference(lower_is_better), props=highlight)
              .highlight_min(subset=lower_is_better, props=highlight))
    st.subheader("Metrics (test set unless marked CV/Train)")
    st.dataframe(styled)
    st.caption("Best value per column is highlighted. CV = 5-fold stratified cross-validation on the training split. "
               "The gap between train and test accuracy shows how much each model overfits.")
    return table


def show_bars_and_roc(results, table):
    """Precision/recall/F1 bars on the left, ROC curves on the right."""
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


def show_confusion_matrices(results):
    """The two confusion matrices side by side, each with its missed-phishing / false-alarm count."""
    st.subheader("Confusion matrices (threshold 0.5)")
    for col, (name, r) in zip(st.columns(2), results.items()):
        with col:
            plot(confusion_fig(r["cm"], name))
            st.markdown(cm_caption(r["cm"]))


def show_feature_importance(results):
    """Top 10 features per model: LR signed coefficients, CatBoost importance."""
    st.subheader("Top 10 features per model")
    for col, (name, r) in zip(st.columns(2), results.items()):
        imp = r["importance"]
        top_imp = imp.reindex(imp.abs().sort_values(ascending=False).index).head(10)[::-1]
        signed = name == LR_NAME
        fig = px.bar(x=top_imp.values, y=top_imp.index, orientation="h",
                     color_discrete_sequence=[MODEL_COLORS[name]],
                     labels=dict(x="Coefficient" if signed else "Importance", y=""))
        with col:
            plot(fig, title=name + (" coefficients" if signed else " feature importance"))
            st.caption("Coefficient sign: positive = a higher feature value pushes toward phishing. Since -1 means "
                       "'suspicious', a negative coefficient means the suspicious value raises the phishing risk." if signed
                       else "Higher = the feature is used more by the trees (no direction).")


def show_threshold_slider(results, y_te):
    """Slider that moves the decision threshold and updates the metrics and confusion matrix live."""
    st.subheader("Decision threshold: recall vs precision trade-off")
    t_cols = st.columns([1, 2])
    with t_cols[0]:
        model_name = st.radio("Model", list(results), horizontal=True)
        thr = st.slider("Flag a site as phishing when its phishing probability is at least",
                        0.05, 0.95, 0.5, 0.05)
        r = results[model_name]
        m, cm = evaluation.test_metrics(y_te, r["proba"], thr)
        base, _ = evaluation.test_metrics(y_te, r["proba"], 0.5)
        mc = st.columns(2)
        for i, k in enumerate(["Recall", "Precision", "F1", "Accuracy"]):
            mc[i % 2].metric(k, f"{m[k]:.3f}", f"{m[k] - base[k]:+.3f} vs 0.5")
        plot(confusion_fig(cm, f"{model_name} at threshold {thr:.2f}"), height=320)
        st.markdown(cm_caption(cm))
    with t_cols[1]:
        curve = evaluation.threshold_curve(y_te, r["proba"]).melt(id_vars="Threshold", var_name="Metric",
                                                                  value_name="Score")
        curve = curve[curve.Metric.isin(["Precision", "Recall", "F1"])]
        fig = px.line(curve, x="Threshold", y="Score", color="Metric", markers=True,
                      color_discrete_map={"Recall": "#6250d6", "Precision": "#1baf7a", "F1": "#eda100"})
        fig.update_traces(line_width=2, marker_size=8)
        fig.add_vline(x=thr, line_dash="dot", line_color="#52514e", annotation_text=f"threshold {thr:.2f}")
        plot(fig, title=f"{model_name}: metrics across thresholds", hovermode="x unified")
        st.caption("Lowering the threshold catches more phishing (higher recall) at the cost of more false alarms "
                   "(lower precision). For phishing protection a threshold below 0.5 is often the better choice.")


def show_tuning(results, version):
    """Button that runs GridSearchCV and shows a before/after table."""
    st.subheader("Hyperparameter tuning (GridSearchCV)")
    grid_desc = "; ".join(f"{name}: " + ", ".join(f"{p.removeprefix('model__')} {v}" for p, v in grid.items())
                          for name, grid in improvements.PARAM_GRIDS.items())
    st.caption(f"5-fold stratified grid search on the training split, scoring = {improvements.TUNING_SCORING}. "
               f"Grids: {grid_desc}. The test set is only used to report the before/after numbers.")
    if st.button("Run tuning (about 1 minute the first time)", type="primary") or st.session_state.get("tuned"):
        st.session_state["tuned"] = True
        with st.spinner("Running GridSearchCV..."):
            tuned = cache.get_tuning(version)
        rows = []
        for name, r in results.items():
            rows.append({"Model": name, "Version": "Before (plan defaults)", "Params": "default", **r["metrics"]})
            t = tuned[name]
            rows.append({"Model": name, "Version": "After (tuned)", "Params": str(t["best_params"]), **t["metrics"]})
        st.dataframe(pd.DataFrame(rows).style.format("{:.4f}", subset=["Accuracy", "Precision", "Recall", "F1", "AUC"]),
                     hide_index=True)


def show_duplicate_check(df, version):
    """Expandable section: results after removing duplicate rows."""
    with st.expander("Robustness check: remove duplicate rows"):
        n_unique, dedup = cache.get_dedup_check(version)
        st.write(f"After dropping `key`, only {n_unique:,} of {len(df):,} rows are unique. Duplicates can land "
                 "in both train and test, which could inflate scores. Re-running on the de-duplicated data:")
        st.dataframe(pd.DataFrame(dedup).T.style.format("{:.4f}"))
        st.caption("The numbers barely move and the ranking is unchanged, so duplicates do not explain the results.")
