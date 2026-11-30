"""Dashboard 1: the data and phishing patterns (EDA). Each section of the tab is one function."""
import plotly.express as px
import streamlit as st

from ml import config, eda
from ui.charts import CLASS_COLORS, CLASS_LABELS, DIVERGING, plot


def render(df, quality):
    """Draw the whole Dashboard 1 tab."""
    show_kpis(df)
    show_data_quality(df, quality)
    show_distribution_and_patterns(df)
    show_feature_explorer(df)
    show_correlation_heatmap(df)


def show_kpis(df):
    """Three headline numbers: total sites, phishing count and legitimate count."""
    n, n_ph = len(df), int(df[config.TARGET].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total sites", f"{n:,}")
    c2.metric("Phishing", f"{n_ph:,}", f"{n_ph / n:.1%} of sites", delta_color="off", delta_arrow="off")
    c3.metric("Legitimate", f"{n - n_ph:,}", f"{(n - n_ph) / n:.1%} of sites", delta_color="off", delta_arrow="off")
    st.caption("Every feature is pre-coded: **-1** = suspicious, **0** = uncertain, **1** = legitimate-looking "
               "(some features only take -1/1). The data holds no raw URLs. "
               f"Once the `key` id is dropped, {int(df.duplicated().sum()):,} rows repeat an earlier row exactly "
               "(see the robustness check in Dashboard 2).")


def show_data_quality(df, quality):
    """Green note if the file is clean; yellow note listing what was filled or removed if not."""
    if quality["missing_cells"] or quality["rows_dropped"]:
        cols = ", ".join(f"`{c}` ({n})" for c, n in quality["missing_by_feature"].items()) or "none"
        st.warning(f"**Data quality:** {quality['missing_cells']} missing or invalid feature cell(s) in: {cols}. "
                   "They are filled with the column's most common value, learned from the training data only. "
                   f"{quality['rows_dropped']} row(s) with a missing or invalid `Result` label were removed "
                   f"({quality['rows_in_file']:,} rows in the file, {len(df):,} used).")
    else:
        st.success("**Data quality:** no missing or invalid values. Every cell is -1, 0 or 1, and every "
                   "`Result` is -1 or 1.")


def show_distribution_and_patterns(df):
    """Donut of the class balance, and phishing rate by value for the 10 strongest features."""
    left, right = st.columns([1, 2])
    with left:
        counts = df[config.TARGET].map(CLASS_LABELS).value_counts().rename_axis("Class").reset_index(name="Sites")
        fig = px.pie(counts, names="Class", values="Sites", hole=0.55, color="Class",
                     color_discrete_map=CLASS_COLORS)
        fig.update_traces(textinfo="label+percent", marker_line_width=2, marker_line_color="white")
        plot(fig, title="Class distribution", showlegend=True)
    with right:
        top = eda.top_features(df, 10)
        rates = eda.phishing_rate_by_value(df)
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


def show_feature_explorer(df):
    """Dropdown to pick any feature and see how many sites of each class have each value."""
    st.subheader("Feature explorer")
    feat = st.selectbox("Feature", df.columns.drop(config.TARGET), index=list(df.columns).index("SSLfinal_State"))
    fx = (df.assign(Class=df[config.TARGET].map(CLASS_LABELS)).groupby([feat, "Class"]).size()
          .reset_index(name="Sites").assign(**{feat: lambda d: d[feat].astype(str)}))
    fig = px.bar(fx, x=feat, y="Sites", color="Class", barmode="group", text="Sites",
                 color_discrete_map=CLASS_COLORS, category_orders={feat: ["-1", "0", "1"]})
    plot(fig, title=f"Sites per class for each value of {feat}", xaxis_title=f"{feat} value")


def show_correlation_heatmap(df):
    """Correlation between every pair of features and the label."""
    st.subheader("Correlation heatmap")
    fig = px.imshow(df.corr(), color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
    fig.update_xaxes(tickangle=-60)
    plot(fig, height=750, title="Pearson correlation between features and the Phishing label")
    st.caption("Blue = positive correlation, red = negative, gray = none. The last row/column is the label: "
               "negative values mean a feature's suspicious (-1) value goes with phishing.")
