"""
Walmart M5 — Pricing & Promotion Intelligence Dashboard
---------------------------------------------------------
Reads `weekly_flagged.parquet` (the item x store x week FOODS panel with
promo flags — built from the raw M5 CSVs per the project roadmap's Phase
1-3 scripts) and renders a vibrant, chart-heavy, single-scroll dashboard:
KPI cards, a department revenue donut, a promo-intensity gauge, a monthly
revenue trend, store/state bars, a discount bar, a sunburst, a treemap, a
department radar profile, a month x department heatmap, a price/units
bubble chart, a promo funnel, and top-item / store tables.

Run:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Walmart M5 — Pricing & Promo Intelligence Dashboard",
    layout="wide",
)

DATA_PATH = "weekly_flagged.parquet"
DEPT_COLORS = {"FOODS_1": "#0071CE", "FOODS_2": "#F5C518", "FOODS_3": "#2ECC71"}
STATE_COLORS = {"CA": "#0071CE", "TX": "#E94560", "WI": "#9B59B6"}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.6rem; padding-bottom: 2rem;}

    .filter-label {
        color: #9AA3B2;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 2px;
    }
    .filter-bar {
        background: #161A25;
        border: 1px solid #262B3A;
        border-radius: 12px;
        padding: 12px 16px 4px 16px;
        margin-bottom: 14px;
    }

    .kpi-card {
        border-radius: 14px;
        padding: 16px 16px 12px 16px;
        text-align: left;
        box-shadow: 0 4px 14px rgba(0,0,0,0.35);
    }
    .kpi-icon {font-size: 1.4rem; opacity: 0.9;}
    .kpi-label {
        color: rgba(255,255,255,0.85);
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-top: 6px;
    }
    .kpi-value {
        color: #FFFFFF;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 2px 0 4px 0;
    }
    .kpi-delta-up {color: #D9FFE9; font-size: 0.76rem; font-weight: 700;}
    .kpi-delta-down {color: #FFE1E6; font-size: 0.76rem; font-weight: 700;}

    .panel {
        background: linear-gradient(180deg, #171B2A 0%, #12151F 100%);
        border: 1px solid #262B3A;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    }
    .panel-title {
        color: #F2F2F2;
        font-size: 1.0rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

KPI_GRADIENTS = [
    "linear-gradient(135deg, #0071CE 0%, #003E73 100%)",
    "linear-gradient(135deg, #2ECC71 0%, #1B8A4D 100%)",
    "linear-gradient(135deg, #F5C518 0%, #A6820C 100%)",
    "linear-gradient(135deg, #E94560 0%, #8E1F35 100%)",
    "linear-gradient(135deg, #FF8C42 0%, #B85C1E 100%)",
    "linear-gradient(135deg, #9B59B6 0%, #5B2C6F 100%)",
    "linear-gradient(135deg, #00C2CB 0%, #037A80 100%)",
]


def kpi_card(label, value, delta_pct, gradient, good_when_up=True):
    up = delta_pct >= 0
    good = up if good_when_up else (not up)
    arrow = "▲" if up else "▼"
    delta_class = "kpi-delta-up" if good else "kpi-delta-down"
    st.markdown(
        f"""
        <div class="kpi-card" style="background:{gradient};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="{delta_class}">{arrow} {abs(delta_pct):.1f}% MoM</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_k(n):
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.0f}K"
    return f"{n:.0f}"


def base_layout(fig, height=280, showlegend=False):
    fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10), height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E6E6E6", showlegend=showlegend,
        legend=dict(orientation="h", y=-0.15, font=dict(size=10)),
    )
    fig.update_xaxes(gridcolor="#242938")
    fig.update_yaxes(gridcolor="#242938")
    return fig


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(path):
    cols = [
        "item_id", "dept_id", "store_id", "state_id", "wm_yr_wk", "units",
        "sell_price", "week_start", "event_week", "snap_days", "revenue",
        "month", "year", "discount_pct", "on_promo", "norm_units",
    ]
    df = pd.read_parquet(path, columns=cols)
    # Plotly (sunburst/treemap/groupby internals) can choke on unordered
    # pandas Categoricals when it needs to sort/compare values, so convert
    # the id-like columns to plain strings.
    for c in ["item_id", "dept_id", "store_id", "state_id"]:
        if c in df.columns and str(df[c].dtype) == "category":
            df[c] = df[c].astype(str)
    return df


try:
    raw = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(
        f"Couldn't find `{DATA_PATH}`. Run the Phase 1-3 pipeline scripts "
        "(build_weekly.py -> promo_flags.py) so this parquet exists next to "
        "`app.py`, then reload."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("## Walmart M5 — Pricing & Promo Intelligence Dashboard")
st.write("")

# ---------------------------------------------------------------------------
# Filter bar (its own row, clearly separated from the title)
# ---------------------------------------------------------------------------
dept_options = ["All"] + sorted(raw["dept_id"].unique().tolist())
store_options = ["All"] + sorted(raw["store_id"].unique().tolist())
year_min, year_max = int(raw["year"].min()), int(raw["year"].max())
price_min, price_max = float(raw["sell_price"].min()), float(raw["sell_price"].max())

st.markdown('<div class="filter-bar">', unsafe_allow_html=True)
f1, f2, f3, f4, f5, f6 = st.columns([1.1, 0.9, 1.1, 1.3, 1.2, 1.4])

with f1:
    st.markdown('<div class="filter-label">Department</div>', unsafe_allow_html=True)
    dept_choice = st.selectbox("Department", dept_options, label_visibility="collapsed", key="dept_filter")
with f2:
    st.markdown('<div class="filter-label">State</div>', unsafe_allow_html=True)
    state_choice = st.selectbox("State", ["All", "CA", "TX", "WI"], label_visibility="collapsed", key="state_filter")
with f3:
    st.markdown('<div class="filter-label">Store</div>', unsafe_allow_html=True)
    store_choice = st.selectbox("Store", store_options, label_visibility="collapsed", key="store_filter")
with f4:
    st.markdown('<div class="filter-label">Year Range</div>', unsafe_allow_html=True)
    year_range = st.slider(
        "Year Range", min_value=year_min, max_value=year_max,
        value=(year_min, year_max), label_visibility="collapsed", key="year_filter",
    )
with f5:
    st.markdown('<div class="filter-label">Promo Status</div>', unsafe_allow_html=True)
    promo_choice = st.selectbox(
        "Promo Status", ["All", "On Promo", "Not on Promo"],
        label_visibility="collapsed", key="promo_filter",
    )
with f6:
    st.markdown('<div class="filter-label">Price Range ($)</div>', unsafe_allow_html=True)
    price_range = st.slider(
        "Price Range", min_value=price_min, max_value=price_max,
        value=(price_min, price_max), label_visibility="collapsed", key="price_filter",
    )
st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------
df = raw.copy()
if dept_choice != "All":
    df = df[df["dept_id"] == dept_choice]
if store_choice != "All":
    df = df[df["store_id"] == store_choice]
elif state_choice != "All":
    df = df[df["state_id"] == state_choice]
df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]
if promo_choice == "On Promo":
    df = df[df["on_promo"]]
elif promo_choice == "Not on Promo":
    df = df[~df["on_promo"]]
df = df[(df["sell_price"] >= price_range[0]) & (df["sell_price"] <= price_range[1])]

if df.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI calculations
# ---------------------------------------------------------------------------
total_revenue = df["revenue"].sum()
total_units = df["units"].sum()
avg_price = df["sell_price"].mean()
promo_share = df["on_promo"].mean()
avg_discount_on_promo = df.loc[df["on_promo"], "discount_pct"].mean() if df["on_promo"].any() else 0
items_analyzed = df["item_id"].nunique()
stores_covered = df["store_id"].nunique()

ym = df[["year", "month"]].drop_duplicates().sort_values(["year", "month"])
periods = list(ym.itertuples(index=False, name=None))


def mom_delta(metric_fn):
    if len(periods) < 2:
        return 0.0
    (y_latest, m_latest), (y_prior, m_prior) = periods[-1], periods[-2]
    v_latest = metric_fn(df[(df["year"] == y_latest) & (df["month"] == m_latest)])
    v_prior = metric_fn(df[(df["year"] == y_prior) & (df["month"] == m_prior)])
    if not v_prior:
        return 0.0
    return (v_latest - v_prior) / v_prior * 100


d_revenue = mom_delta(lambda d: d["revenue"].sum())
d_units = mom_delta(lambda d: d["units"].sum())
d_price = mom_delta(lambda d: d["sell_price"].mean() if len(d) else 0)
d_promo = mom_delta(lambda d: d["on_promo"].mean() if len(d) else 0)
d_discount = mom_delta(lambda d: d.loc[d["on_promo"], "discount_pct"].mean() if d["on_promo"].any() else 0)
d_items = mom_delta(lambda d: d["item_id"].nunique())
d_stores = mom_delta(lambda d: d["store_id"].nunique())

kpis = st.columns(7)
kpi_specs = [
    ("Total Revenue", f"${fmt_k(total_revenue)}", d_revenue, True),
    ("Total Units Sold", fmt_k(total_units), d_units, True),
    ("Avg Sell Price", f"${avg_price:.2f}", d_price, True),
    ("Promo Weeks %", f"{promo_share*100:.1f}%", d_promo, True),
    ("Avg Discount", f"{avg_discount_on_promo*100:.0f}%", d_discount, True),
    ("Items Analyzed", fmt_k(items_analyzed), d_items, True),
    ("Stores Covered", str(stores_covered), d_stores, True),
]
for col, (label, value, delta, good_up), gradient in zip(kpis, kpi_specs, KPI_GRADIENTS):
    with col:
        kpi_card(label, value, delta, gradient, good_when_up=good_up)

st.write("")

# ---------------------------------------------------------------------------
# Row 2: revenue donut | promo gauge | monthly revenue trend
# ---------------------------------------------------------------------------
r2c1, r2c2, r2c3 = st.columns([1, 1, 1.3])

with r2c1:
    st.markdown('<div class="panel"><div class="panel-title">Revenue by Department</div>', unsafe_allow_html=True)
    dept_rev = df.groupby("dept_id", observed=True)["revenue"].sum().sort_index()
    fig = go.Figure(go.Pie(
        labels=dept_rev.index, values=dept_rev.values, hole=0.6,
        marker=dict(colors=[DEPT_COLORS.get(d, "#888") for d in dept_rev.index], line=dict(color="#0E1117", width=2)),
        textinfo="percent", textfont=dict(size=13, color="white"), sort=False,
    ))
    st.plotly_chart(base_layout(fig, height=260, showlegend=True), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r2c2:
    st.markdown('<div class="panel"><div class="panel-title">Promo Week Intensity</div>', unsafe_allow_html=True)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=promo_share * 100,
        number={"suffix": "%", "font": {"size": 38, "color": "#F2F2F2"}},
        gauge={
            "axis": {"range": [0, 50], "tickcolor": "#E6E6E6"},
            "bar": {"color": "#0071CE"},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [0, 15], "color": "#1B3A5C"},
                {"range": [15, 30], "color": "#5C4A12"},
                {"range": [30, 50], "color": "#5C1B27"},
            ],
        },
    ))
    st.plotly_chart(base_layout(fig, height=260), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r2c3:
    st.markdown('<div class="panel"><div class="panel-title">Monthly Revenue Trend</div>', unsafe_allow_html=True)
    monthly = df.groupby(["year", "month"])["revenue"].sum().reset_index()
    monthly["period"] = pd.to_datetime(monthly["year"].astype(str) + "-" + monthly["month"].astype(str) + "-01")
    monthly = monthly.sort_values("period")
    fig = go.Figure(go.Scatter(
        x=monthly["period"], y=monthly["revenue"], mode="lines",
        line=dict(color="#0071CE", width=2.5, shape="spline"),
        fill="tozeroy", fillcolor="rgba(0,113,206,0.25)",
    ))
    st.plotly_chart(base_layout(fig, height=260), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Row 3: revenue by store | units by state | discount by dept
# ---------------------------------------------------------------------------
r3c1, r3c2, r3c3 = st.columns(3)

with r3c1:
    st.markdown('<div class="panel"><div class="panel-title">Revenue by Store</div>', unsafe_allow_html=True)
    store_rev = df.groupby("store_id")["revenue"].sum().sort_values(ascending=False)
    fig = go.Figure(go.Bar(
        x=store_rev.index, y=store_rev.values,
        marker_color=[STATE_COLORS.get(s.split("_")[0], "#888") for s in store_rev.index],
        text=[fmt_k(v) for v in store_rev.values], textposition="outside",
    ))
    st.plotly_chart(base_layout(fig, height=250), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r3c2:
    st.markdown('<div class="panel"><div class="panel-title">Units Sold by State</div>', unsafe_allow_html=True)
    state_units = df.groupby("state_id")["units"].sum().reindex(["CA", "TX", "WI"]).dropna()
    fig = go.Figure(go.Bar(
        x=state_units.index, y=state_units.values,
        marker_color=[STATE_COLORS[s] for s in state_units.index],
        text=[fmt_k(v) for v in state_units.values], textposition="outside",
    ))
    st.plotly_chart(base_layout(fig, height=250), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r3c3:
    st.markdown('<div class="panel"><div class="panel-title">Avg Discount % by Department (promo wks)</div>', unsafe_allow_html=True)
    promo_only = df[df["on_promo"]]
    disc_by_dept = promo_only.groupby("dept_id", observed=True)["discount_pct"].mean().sort_index() * 100
    fig = go.Figure(go.Bar(
        y=disc_by_dept.index, x=disc_by_dept.values, orientation="h",
        marker_color=[DEPT_COLORS.get(d, "#888") for d in disc_by_dept.index],
        text=[f"{v:.0f}%" for v in disc_by_dept.values], textposition="outside",
    ))
    st.plotly_chart(base_layout(fig, height=250), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Row 4: sunburst | treemap
# ---------------------------------------------------------------------------
r4c1, r4c2 = st.columns(2)

with r4c1:
    st.markdown('<div class="panel"><div class="panel-title">State → Store → Department Revenue</div>', unsafe_allow_html=True)
    sun_df = df.groupby(["state_id", "store_id", "dept_id"], observed=True)["revenue"].sum().reset_index()
    fig = px.sunburst(
        sun_df, path=["state_id", "store_id", "dept_id"], values="revenue",
        color="dept_id", color_discrete_map={**DEPT_COLORS, "(?)": "#333"},
    )
    st.plotly_chart(base_layout(fig, height=340), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r4c2:
    st.markdown('<div class="panel"><div class="panel-title">Revenue by Department & Store</div>', unsafe_allow_html=True)
    tree_df = df.groupby(["dept_id", "store_id"], observed=True)["revenue"].sum().reset_index()
    fig = px.treemap(
        tree_df, path=["dept_id", "store_id"], values="revenue",
        color="revenue", color_continuous_scale=["#12151F", "#0071CE", "#00C2CB"],
    )
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(base_layout(fig, height=340), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Row 5: radar profile | month x dept heatmap
# ---------------------------------------------------------------------------
r5c1, r5c2 = st.columns(2)

with r5c1:
    st.markdown('<div class="panel"><div class="panel-title">Department Profile</div>', unsafe_allow_html=True)
    profile_cols = ["sell_price", "discount_pct", "units", "snap_days"]
    prof = df.groupby("dept_id", observed=True)[profile_cols].mean()
    prof_norm = (prof - df[profile_cols].min()) / (df[profile_cols].max() - df[profile_cols].min() + 1e-9)
    fig = go.Figure()
    for d in sorted(prof_norm.index):
        fig.add_trace(go.Scatterpolar(
            r=prof_norm.loc[d].tolist() + [prof_norm.loc[d].tolist()[0]],
            theta=["Price", "Discount", "Units", "SNAP days"] + ["Price"],
            fill="toself", name=d,
            line=dict(color=DEPT_COLORS.get(d, "#888")),
            opacity=0.6,
        ))
    fig.update_layout(polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(visible=True, showticklabels=False, gridcolor="#242938"),
        angularaxis=dict(gridcolor="#242938"),
    ))
    st.plotly_chart(base_layout(fig, height=340, showlegend=True), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r5c2:
    st.markdown('<div class="panel"><div class="panel-title">Revenue — Month × Department</div>', unsafe_allow_html=True)
    heat = df.groupby(["month", "dept_id"], observed=True)["revenue"].sum().reset_index()
    heat_pivot = heat.pivot(index="month", columns="dept_id", values="revenue").reindex(
        columns=sorted(df["dept_id"].unique()))
    fig = go.Figure(go.Heatmap(
        z=heat_pivot.values, x=heat_pivot.columns, y=[f"M{m}" for m in heat_pivot.index],
        colorscale=[[0, "#12151F"], [0.5, "#1B4F91"], [1, "#00C2CB"]],
        colorbar=dict(title="Revenue", tickfont=dict(color="#E6E6E6")),
    ))
    st.plotly_chart(base_layout(fig, height=340), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Row 6: price/units bubble | promo funnel
# ---------------------------------------------------------------------------
r6c1, r6c2 = st.columns([1.4, 1])

with r6c1:
    st.markdown('<div class="panel"><div class="panel-title">Avg Price vs. Avg Units (bubble = revenue)</div>', unsafe_allow_html=True)
    item_agg = (
        df.groupby(["item_id", "dept_id"], observed=True)
        .agg(avg_price=("sell_price", "mean"), avg_units=("units", "mean"), revenue=("revenue", "sum"))
        .reset_index()
    )
    sample = item_agg.sample(min(500, len(item_agg)), random_state=1)
    fig = go.Figure()
    for d in sorted(sample["dept_id"].unique()):
        s = sample[sample["dept_id"] == d]
        fig.add_trace(go.Scatter(
            x=s["avg_price"], y=s["avg_units"], mode="markers", name=d,
            marker=dict(size=s["revenue"], sizemode="area",
                        sizeref=2. * max(sample["revenue"]) / (18 ** 2),
                        color=DEPT_COLORS.get(d, "#888"), opacity=0.65,
                        line=dict(width=0.5, color="#0E1117")),
        ))
    fig.update_layout(xaxis_title="Avg sell price ($)", yaxis_title="Avg weekly units")
    st.plotly_chart(base_layout(fig, height=320, showlegend=True), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r6c2:
    st.markdown('<div class="panel"><div class="panel-title">Promo Funnel</div>', unsafe_allow_html=True)
    total_weeks = len(df)
    promo_weeks = int(df["on_promo"].sum())
    lift_1_5x = int((df["on_promo"] & (df["norm_units"] >= 1.5)).sum())
    lift_2x = int((df["on_promo"] & (df["norm_units"] >= 2.0)).sum())
    funnel_vals = [total_weeks, promo_weeks, lift_1_5x, lift_2x]
    funnel_labels = ["Total Item-Weeks", "On Promo", "Lift ≥ 1.5×", "Lift ≥ 2×"]
    fig = go.Figure(go.Funnel(
        y=funnel_labels, x=funnel_vals,
        marker=dict(color=["#0071CE", "#2ECC71", "#F5C518", "#E94560"]),
        textinfo="value+percent initial",
    ))
    st.plotly_chart(base_layout(fig, height=320), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Row 7: store performance table
# ---------------------------------------------------------------------------
st.markdown('<div class="panel"><div class="panel-title">Store Performance</div>', unsafe_allow_html=True)
store_perf = (
    df.groupby(["store_id", "state_id"], observed=True)
    .agg(total_revenue=("revenue", "sum"), avg_price=("sell_price", "mean"),
         promo_share=("on_promo", "mean"))
    .reset_index().sort_values("total_revenue", ascending=False)
)
store_perf["avg_price"] = store_perf["avg_price"].round(2)
store_perf["promo_share"] = (store_perf["promo_share"] * 100).round(1)
store_perf["total_revenue"] = store_perf["total_revenue"].round(0)


def state_color(val):
    colors = {"CA": "background-color: #0071CE; color: white;",
              "TX": "background-color: #E94560; color: white;",
              "WI": "background-color: #9B59B6; color: white;"}
    return colors.get(val, "")


st.dataframe(
    store_perf.rename(columns={
        "avg_price": "Avg Price", "total_revenue": "Total Revenue", "promo_share": "Promo %",
    }).style.map(state_color, subset=["state_id"]),
    use_container_width=True, hide_index=True, height=280,
)
st.markdown("</div>", unsafe_allow_html=True)

st.caption("Data: M5 Forecasting Accuracy (Walmart), FOODS category, item × store × week panel with inferred promo flags.")