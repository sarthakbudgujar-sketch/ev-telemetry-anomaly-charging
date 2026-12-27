"""Interactive Streamlit + Plotly Dashboard for Real-Time EV Anomaly Detection & Charging Clustering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import run_pipeline

st.set_page_config(page_title="EV Anomaly Detection & Charging ML", layout="wide")
st.title("Real-Time EV Telemetry Anomaly Detection & Charging Profiles")
st.caption("Simulated 12,000-reading sensor stream & 900 charging sessions using IsolationForest, MAD Z-score & KMeans.")

metrics_path = ROOT / "outputs" / "metrics.json"
if not metrics_path.exists():
    run_pipeline(ROOT)

report = json.loads(metrics_path.read_text(encoding="utf-8"))
stream_df = pd.read_csv(ROOT / "outputs" / "stream_scored.csv")
charge_df = pd.read_csv(ROOT / "outputs" / "charging_clustered.csv")

ad = report["anomaly_detection"]
cc = report["charging_clustering"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sensor Readings", f"{ad['total_readings']:,}")
c2.metric("IsolationForest F1", ad["isolation_forest"]["f1"])
c3.metric("Z-Score F1", ad["zscore"]["f1"])
c4.metric("Optimal Clusters (k)", cc["optimal_k"])
c5.metric("Silhouette Score", cc["best_silhouette"])

tab1, tab2, tab3 = st.tabs(["Anomaly Detection", "Charging Archetypes", "Grid Load Curve"])

with tab1:
    l, r = st.columns(2)
    with l:
        sample = stream_df.sample(min(2000, len(stream_df)), random_state=42)
        fig1 = px.scatter(
            sample,
            x="pack_voltage_v",
            y="pack_temp_c",
            color=sample["iforest_alert"].map({0: "Normal", 1: "Alert"}),
            color_discrete_map={"Normal": "#455A64", "Alert": "#C62828"},
            opacity=0.6,
            title="Pack Temp vs Voltage (IsolationForest Alerts)",
        )
        st.plotly_chart(fig1, width="stretch")
    with r:
        st.subheader("Detector Benchmark vs Injected Faults")
        cmp_df = pd.DataFrame([
            {"Detector": "MAD Z-Score (>3.5)", **ad["zscore"]},
            {"Detector": "IsolationForest", **ad["isolation_forest"]},
        ])
        st.dataframe(cmp_df, width="stretch", hide_index=True)

with tab2:
    l, r = st.columns(2)
    with l:
        fig2 = px.scatter(
            charge_df,
            x="duration_min",
            y="c_rate",
            color="charging_profile",
            title="Charging Behavior Clusters (KMeans)",
            labels={"duration_min": "Duration (min)", "c_rate": "C-Rate"},
        )
        st.plotly_chart(fig2, width="stretch")
    with r:
        st.subheader("Cluster Profiles")
        st.dataframe(pd.DataFrame(cc["profiles"]), width="stretch", hide_index=True)

with tab3:
    charge_df["hour_bin"] = charge_df["start_hour"].astype(int)
    load = charge_df.groupby(["hour_bin", "charging_profile"], as_index=False)["peak_kw"].sum()
    fig3 = px.area(load, x="hour_bin", y="peak_kw", color="charging_profile", title="Hourly Fleet Charging Load (kW)")
    st.plotly_chart(fig3, width="stretch")
