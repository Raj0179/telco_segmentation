"""Streamlit dashboard: Telco customer segmentation.

Run locally:  streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from data_utils import CAT, NUM, ROOT, load_data

st.set_page_config(page_title="Telco Customer Segmentation", page_icon="📊", layout="wide")

COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
          "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
BLUE = COLORS[0]

# Names were written after reading the k = 3 profiles, so they apply to k = 3 only.
NAMES = {1: "1 · New, at-risk internet users",
         2: "2 · Loyal premium bundlers",
         3: "3 · Basic phone-focused savers"}


@st.cache_data
def get_data():
    df = load_data()
    results = ROOT / "results"
    assign = pd.read_csv(results / "assignments.csv")
    df = df.merge(assign, on="customerID", validate="one_to_one")
    return (df, pd.read_csv(results / "k_selection.csv"),
            pd.read_csv(results / "gamma_sensitivity.csv"),
            pd.read_csv(results / "method_comparison.csv"))


def show(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def churn_rate(s):
    return (s == "Yes").mean() * 100


df, k_sel, gamma_sel, methods = get_data()

st.sidebar.header("Settings")
k = st.sidebar.slider("Number of segments (k)", 2, 8, 3,
                      help="k = 3 is the recommended solution. See the 'Choosing k' tab.")
names = NAMES if k == 3 else {i: f"Segment {i}" for i in range(1, k + 1)}
df["Segment"] = df[f"k{k}"].map(names)
order = [names[i] for i in range(1, k + 1)]
cmap = dict(zip(order, COLORS))
st.sidebar.markdown("**Method:** K-Prototypes  \n**γ:** 0.5  \n**Initialisation:** Huang, "
                    "10 runs  \n**Numeric features:** z-score")

st.title("Telco Customer Segmentation")
st.caption("Cluster analysis of 7,043 customers with mixed numeric and categorical data "
           "(Kaggle: blastchar/telco-customer-churn)")

tabs = st.tabs(["Overview", "Data exploration", "Choosing k", "Segment profiles",
                "Method comparison", "Recommendations"])

summary = df.groupby("Segment").agg(
    Customers=("customerID", "size"),
    Tenure=("tenure", "mean"),
    Monthly=("MonthlyCharges", "mean"),
    Total=("TotalCharges", "mean"),
    Churn=("Churn", churn_rate),
    Revenue=("MonthlyCharges", "sum"),
).reindex(order)
summary["Share"] = summary["Customers"] / len(df) * 100
summary["RevenueShare"] = summary["Revenue"] / summary["Revenue"].sum() * 100
churners = df[df["Churn"] == "Yes"].groupby("Segment").size().reindex(order, fill_value=0)
summary["ChurnShare"] = churners / churners.sum() * 100

# ---------------------------------------------------------------- Overview
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Customers", f"{len(df):,}")
    c[1].metric("Overall churn rate", f"{churn_rate(df['Churn']):.1f}%")
    c[2].metric("Average tenure", f"{df['tenure'].mean():.1f} months")
    c[3].metric("Average monthly charge", f"${df['MonthlyCharges'].mean():.2f}")

    st.subheader(f"The {k} segments")
    st.caption("Tenure, monthly and total charges are averages. Revenue is the share of "
               "total monthly charges.")
    st.dataframe(
        summary[["Customers", "Share", "Tenure", "Monthly", "Total", "Churn", "RevenueShare"]]
        .rename(columns={"Share": "Share (%)", "Tenure": "Tenure (mo)",
                         "Monthly": "Monthly ($)", "Total": "Total ($)",
                         "Churn": "Churn (%)",
                         "RevenueShare": "Revenue (%)"})
        .style.format(precision=1), width="stretch")

    left, right = st.columns(2)
    data = summary.reset_index()
    for col, field, title, suffix in [
            (left, "Customers", "Customers per segment", ""),
            (right, "Churn", "Churn rate per segment (%)", "%")]:
        fig = px.bar(data, x=field, y="Segment", color="Segment", orientation="h",
                     color_discrete_map=cmap, category_orders={"Segment": order},
                     text=field, title=title)
        fig.update_traces(texttemplate="%{text:,.0f}" if not suffix else "%{text:.1f}%",
                          textposition="auto")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        with col:
            show(fig)
    st.info("Churn was **not** used to build the segments. It is compared afterwards, so "
            "differences in churn show that the segments are meaningful for the business.")

# ---------------------------------------------------------------- Exploration
with tabs[1]:
    st.subheader("Data preparation")
    st.markdown(f"""
- **Rows / columns:** 7,043 customers, 21 columns; no duplicate customer IDs.
- **`TotalCharges`:** read as text because of 11 blank values. All 11 have `tenure = 0`, so they were set to 0.
- **Excluded from clustering:** `customerID` (identifier) and `Churn` (outcome).
- **Numeric ({len(NUM)}):** {", ".join(NUM)}, standardised with z-scores.
- **Categorical ({len(CAT)}):** {", ".join(CAT)}.
""")
    num = st.selectbox("Numeric variable", NUM)
    show(px.histogram(df, x=num, nbins=40, title=f"Distribution of {num}",
                      color_discrete_sequence=[BLUE]))
    cat = st.selectbox("Categorical variable", CAT, index=CAT.index("Contract"))
    g = df.groupby(cat)["Churn"].agg(Customers="size", Churn=churn_rate).reset_index()
    left, right = st.columns(2)
    for col, field, title in [(left, "Customers", f"Customers by {cat}"),
                              (right, "Churn", f"Churn rate (%) by {cat}")]:
        fig = px.bar(g, x=cat, y=field, text=field, title=title,
                     color_discrete_sequence=[BLUE])
        fig.update_traces(texttemplate="%{text:,.0f}" if field == "Customers" else "%{text:.1f}%")
        fig.update_layout(yaxis_title="")
        with col:
            show(fig)
    corr = df[NUM].corr().round(2)
    show(px.imshow(corr, text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                   title="Correlation of numeric variables"))
    st.caption("TotalCharges is strongly correlated with tenure, so customer age with the "
               "company carries extra weight in the numeric part of the distance.")
    with st.expander("View the raw data"):
        st.dataframe(df[["customerID"] + NUM + CAT + ["Churn"]], width="stretch")

# ---------------------------------------------------------------- Choosing k
with tabs[2]:
    st.subheader("K-Prototypes dissimilarity (Huang)")
    st.latex(r"d(x_i,q_l)=\sum_{r=1}^{p}(x_{ir}-q_{lr})^2+\gamma\sum_{s=p+1}^{m}\delta(x_{is},q_{ls})")
    left, right = st.columns(2)
    for col, field, title in [(left, "cost", "Elbow method: total cost"),
                              (right, "silhouette", "Average silhouette (Huang distance)")]:
        fig = px.line(k_sel, x="k", y=field, markers=True, title=title,
                      color_discrete_sequence=[BLUE])
        fig.update_traces(line_width=2, marker_size=9)
        fig.add_vline(x=3, line_dash="dash", line_color="#898781", annotation_text="chosen k = 3")
        with col:
            show(fig)
    st.dataframe(k_sel.rename(columns={"smallest_cluster": "Smallest cluster"})
                 .style.format({"cost": "{:,.0f}", "silhouette": "{:.3f}"}),
                 hide_index=True, width="stretch")
    s = k_sel.set_index("k")
    st.success(f"**k = 3 is chosen.** The cost falls sharply up to k = 3 "
               f"({s.cost[2]:,.0f} → {s.cost[3]:,.0f}) and much more slowly after it "
               f"(k = 4: {s.cost[4]:,.0f}). The silhouette is also highest at k = 3 "
               f"({s.silhouette[3]:.3f}).")
    st.subheader("Effect of the weight γ (k = 3)")
    st.dataframe(gamma_sel.rename(columns={
        "gamma": "γ", "silhouette": "Silhouette", "sizes": "Cluster sizes",
        "ari_vs_gamma_0.5": "Agreement with γ = 0.5 (ARI)"}), hide_index=True, width="stretch")
    st.caption("γ = 0.5 is the kmodes default for z-scored data (0.5 × standard deviation). "
               "Each silhouette uses the distance for its own γ, so silhouettes are not "
               "directly comparable between rows. ARI = 1 means identical segments.")

# ---------------------------------------------------------------- Profiles
with tabs[3]:
    st.subheader("Cluster prototypes: mean of numeric, mode of categorical variables")
    proto = df.groupby("Segment")[NUM + CAT].agg(
        {**{c: "mean" for c in NUM}, **{c: lambda s: s.mode().iat[0] for c in CAT}}
    ).reindex(order)
    proto[NUM] = proto[NUM].round(1)
    st.dataframe(proto.T.astype(str), width="stretch", height=700)

    show(px.scatter(df, x="tenure", y="MonthlyCharges", color="Segment", opacity=0.5,
                    color_discrete_map=cmap, category_orders={"Segment": order},
                    title="Tenure vs monthly charges"), 480)
    num = st.selectbox("Compare a numeric variable", NUM, key="profile_num")
    fig = px.box(df, x="Segment", y=num, color="Segment", color_discrete_map=cmap,
                 category_orders={"Segment": order}, title=f"{num} by segment")
    fig.update_layout(showlegend=False, xaxis_title="")
    show(fig, 420)
    cat = st.selectbox("Compare a categorical variable", CAT, index=CAT.index("InternetService"),
                       key="profile_cat")
    ct = pd.crosstab(df["Segment"], df[cat], normalize="index").reindex(order) * 100
    fig = px.bar(ct.reset_index().melt(id_vars="Segment", var_name=cat, value_name="Percent"),
                 x="Percent", y="Segment", color=cat, orientation="h", text="Percent",
                 color_discrete_sequence=COLORS, category_orders={"Segment": order},
                 title=f"Composition of each segment by {cat} (%)")
    fig.update_traces(texttemplate="%{text:.0f}%", marker_line_color="white", marker_line_width=2)
    fig.update_layout(yaxis_title="")
    show(fig)
    st.dataframe(ct.style.format("{:.1f}"), width="stretch")
    st.download_button("Download customers with their segment (CSV)",
                       df[["customerID", "Segment"] + NUM + CAT + ["Churn"]].to_csv(index=False),
                       file_name=f"telco_segments_k{k}.csv", mime="text/csv")

# ---------------------------------------------------------------- Comparison
with tabs[4]:
    st.subheader("Four K-family algorithms, k = 3")
    st.dataframe(methods.rename(columns={
        "method": "Method", "features": "Features used",
        "silhouette_gower": "Silhouette (Gower)", "ari_vs_kprototypes": "ARI vs K-Prototypes",
        "sizes": "Cluster sizes", "churn_by_cluster": "Churn rate by cluster"}),
        hide_index=True, width="stretch")
    fig = px.bar(methods, x="method", y="silhouette_gower", text="silhouette_gower",
                 title="Silhouette on the same Gower distance (higher is better)",
                 color_discrete_sequence=[BLUE])
    fig.update_traces(texttemplate="%{text:.3f}")
    fig.update_layout(xaxis_title="", yaxis_title="")
    show(fig)
    st.markdown("""
**Why K-Prototypes is the main method**
- The data is mixed, so it uses all 19 variables directly: means for numeric, modes for categorical.
- K-Means uses only the 3 numeric variables and scores lowest here.
- K-Medoids (Gower) and K-Modes score **slightly higher** on this silhouette. Note that Gower
  gives each of the 19 variables equal weight, which favours methods driven by categories.
- All mixed or categorical methods find a similar pattern: one high-churn group and two lower-churn groups.
""")

# ---------------------------------------------------------------- Recommendations
with tabs[5]:
    if k != 3:
        st.warning("Recommendations are written for the chosen solution. Set k = 3 in the sidebar.")
    else:
        advice = {
            1: ("Mostly month-to-month contracts, short tenure, DSL or fiber internet with few "
                "add-on services, and electronic check as the most common payment.",
                ["Offer a discount for moving to a one- or two-year contract.",
                 "Bundle Online Security and Tech Support free for a trial period.",
                 "Follow up during the first year and encourage automatic payment."]),
            2: ("Long tenure, highest charges, many services, and often on longer contracts.",
                ["Reward loyalty and offer renewal benefits before contracts end.",
                 "Give priority support to protect this revenue.",
                 "Introduce premium upgrades carefully."]),
            3: ("Almost all have no internet service; low monthly charges and low churn.",
                ["Keep plans simple and price-stable.",
                 "Test an entry-level internet package as a cross-sell.",
                 "Use low-cost communication channels."]),
        }
        for i in (1, 2, 3):
            r = summary.loc[names[i]]
            with st.container(border=True):
                st.subheader(names[i])
                c = st.columns(4)
                c[0].metric("Share of customers", f"{r.Share:.1f}%")
                c[1].metric("Churn rate", f"{r.Churn:.1f}%")
                c[2].metric("Share of all churners", f"{r.ChurnShare:.1f}%")
                c[3].metric("Share of monthly revenue", f"{r.RevenueShare:.1f}%")
                st.write(advice[i][0])
                st.markdown("\n".join(f"- {a}" for a in advice[i][1]))
        st.markdown(f"**Priority:** segment 1 first, because it contains "
                    f"{summary.loc[names[1]].ChurnShare:.1f}% of all customers who churned.")
        st.caption("These are suggestions drawn from descriptive patterns. They do not prove "
                   "cause and effect, so test them (for example with an A/B test) before rollout.")
