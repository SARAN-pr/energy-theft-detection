import streamlit as st
import pandas as pd
import plotly.express as px
import folium
from streamlit_folium import st_folium
import os

# ── Page config ───────────────────────────────────
st.set_page_config(
    page_title="TANGEDCO Theft Detection",
    page_icon="⚡",
    layout="wide"
)

# ── Load data ─────────────────────────────────────
@st.cache_data
def load_data():
    path = os.path.expanduser(
        "~/energy_theft_detection/phase3_ml/results/theft_flags.csv"
    )
    df = pd.read_csv(path)
    return df

df = load_data()

# ── Sidebar filters ───────────────────────────────
st.sidebar.title("⚡ TANGEDCO")
st.sidebar.subheader("Energy Theft Detection")
st.sidebar.divider()

selected_zone = st.sidebar.selectbox(
    "Filter by Zone",
    ["All Zones"] + sorted(df["zone_id"].unique().tolist())
)

selected_risk = st.sidebar.multiselect(
    "Filter by Risk Level",
    ["High Risk", "Medium Risk", "Low Risk"],
    default=["High Risk", "Medium Risk", "Low Risk"]
)

st.sidebar.divider()
st.sidebar.markdown("**About**")
st.sidebar.caption(
    "AI-powered energy theft detection "
    "using Isolation Forest algorithm "
    "on TANGEDCO smart meter data."
)

# ── Apply filters ─────────────────────────────────
filtered = df.copy()
if selected_zone != "All Zones":
    filtered = filtered[filtered["zone_id"] == selected_zone]
if selected_risk:
    filtered = filtered[filtered["risk_level"].isin(selected_risk)]

# ── Title ─────────────────────────────────────────
st.title("⚡ TANGEDCO — Energy Theft Detection Dashboard")
st.caption("Real-time grid loss prevention using AI anomaly detection")
st.divider()

# ── Metric cards ──────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

total_meters = df["meter_id"].nunique()
high_risk    = df[df["risk_level"] == "High Risk"]["meter_id"].nunique()
medium_risk  = df[df["risk_level"] == "Medium Risk"]["meter_id"].nunique()
avg_prob     = round(df[df["risk_level"] == "High Risk"]["theft_probability"].mean(), 1)

col1.metric("Total Meters",     f"{total_meters}")
col2.metric("High Risk Meters", f"{high_risk}",   delta=f"{round(high_risk/total_meters*100,1)}% of total", delta_color="inverse")
col3.metric("Medium Risk",      f"{medium_risk}")
col4.metric("Avg Risk Score",   f"{avg_prob}%")

st.divider()

# ── Map + Top chart side by side ──────────────────
left, right = st.columns([1.2, 1])

with left:
    st.subheader("📍 Chennai Zone Map — Theft Hotspots")

    m = folium.Map(
        location=[13.0827, 80.2707],
        zoom_start=11,
        tiles="CartoDB positron"
    )

    color_map = {
        "High Risk":   "#E24B4A",
        "Medium Risk": "#EF9F27",
        "Low Risk":    "#1D9E75"
    }

    # Plot one point per meter (average position)
    meter_summary = filtered.groupby("meter_id").agg(
        zone_id=("zone_id", "first"),
        risk_level=("risk_level", "first"),
        theft_probability=("theft_probability", "mean"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first")
    ).reset_index()

    for _, row in meter_summary.iterrows():
        color = color_map.get(row["risk_level"], "#888")
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=5 if row["risk_level"] == "High Risk" else 3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(
                f"<b>Meter:</b> {row['meter_id']}<br>"
                f"<b>Zone:</b> {row['zone_id']}<br>"
                f"<b>Risk:</b> {row['risk_level']}<br>"
                f"<b>Score:</b> {round(row['theft_probability'],1)}%",
                max_width=200
            )
        ).add_to(m)

    st_folium(m, width=500, height=400)

with right:
    st.subheader("🔴 Top 20 Highest Risk Meters")

    top20 = df.groupby("meter_id").agg(
        zone=("zone_id", "first"),
        avg_prob=("theft_probability", "mean"),
        risk=("risk_level", "first")
    ).sort_values("avg_prob", ascending=False).head(20).reset_index()

    top20["color"] = top20["risk"].map(color_map)

    fig = px.bar(
        top20,
        x="avg_prob",
        y="meter_id",
        orientation="h",
        color="risk",
        color_discrete_map=color_map,
        labels={
            "avg_prob": "Theft Probability %",
            "meter_id": "Meter ID"
        },
        height=400
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        legend_title="Risk Level",
        showlegend=True
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Zone loss table ───────────────────────────────
st.subheader("📊 Zone-wise Grid Loss Summary")

zone_summary = df.groupby(["zone_id", "zone_name"]).agg(
    total_meters=("meter_id", "nunique"),
    high_risk=("risk_level", lambda x: (x == "High Risk").sum()),
    avg_consumption=("units_consumed_kwh", "mean"),
    avg_billing=("billing_amount_inr", "mean"),
    total_units=("units_consumed_kwh", "sum"),
    total_billed=("billing_amount_inr", "sum")
).reset_index()

zone_summary["loss_pct"] = round(
    zone_summary["high_risk"] /
    (zone_summary["total_meters"] * 12) * 100, 2
)
zone_summary["avg_consumption"] = zone_summary["avg_consumption"].round(2)
zone_summary["avg_billing"]     = zone_summary["avg_billing"].round(2)

zone_summary = zone_summary.sort_values("loss_pct", ascending=False)
zone_summary.columns = [
    "Zone ID", "Zone Name", "Total Meters",
    "High Risk Records", "Avg Consumption (kWh)",
    "Avg Billing (₹)", "Total Units", "Total Billed", "Loss %"
]

st.dataframe(
    zone_summary[[
        "Zone ID", "Zone Name", "Total Meters",
        "High Risk Records", "Avg Consumption (kWh)",
        "Avg Billing (₹)", "Loss %"
    ]],
    use_container_width=True,
    hide_index=True
)

st.divider()

# ── Flagged meters table ──────────────────────────
st.subheader("🚨 Flagged Meters — Full List")

flagged = filtered[filtered["risk_level"] == "High Risk"].groupby("meter_id").agg(
    zone=("zone_id", "first"),
    zone_name=("zone_name", "first"),
    consumer_type=("consumer_type", "first"),
    avg_prob=("theft_probability", "mean"),
    suspicious_months=("risk_level", lambda x: (x == "High Risk").sum()),
    avg_consumption=("units_consumed_kwh", "mean")
).sort_values("avg_prob", ascending=False).reset_index()

flagged["avg_prob"]        = flagged["avg_prob"].round(1)
flagged["avg_consumption"] = flagged["avg_consumption"].round(2)

flagged.columns
