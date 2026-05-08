from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from monitoring import compute_drift_metrics, compute_window_metrics, generate_synthetic_monitoring_data

st.set_page_config(page_title="Churn Prediction Monitoring Dashboard", layout="wide")
st.title("Churn Prediction Monitoring Dashboard")
st.caption("Monitor churn risk quality, customer scoring usage, drift, and stability after deployment.")


@st.cache_data(show_spinner=False)
def load_data(seed: int, days: int, samples: int) -> pd.DataFrame:
    return generate_synthetic_monitoring_data(days=days, samples_per_day=samples, seed=seed)


def enrich_operational_signals(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    # Simulate practical production dimensions for filtering and operations monitoring.
    conditions = [
        enriched["timestamp"] < (enriched["timestamp"].min() + pd.Timedelta(days=40)),
        enriched["timestamp"] < (enriched["timestamp"].min() + pd.Timedelta(days=85)),
    ]
    enriched["model_version"] = np.select(conditions, ["v1.0", "v1.1"], default="v1.2")
    enriched["environment"] = np.where(enriched["timestamp"].dt.dayofweek >= 5, "staging", "prod")
    enriched["latency_ms"] = np.clip(90 + (1 - enriched["y_score"]) * 60 + np.random.normal(0, 12, len(enriched)), 30, 350)
    enriched["is_error"] = (np.random.random(len(enriched)) < (0.008 + (enriched["latency_ms"] > 200) * 0.02)).astype(int)
    return enriched


def compute_quality_checks(df: pd.DataFrame) -> dict[str, float]:
    missing_pct = float(df[["timestamp", "y_true", "y_score", "x1", "x2"]].isna().mean().mean() * 100)
    invalid_scores = float(((df["y_score"] < 0) | (df["y_score"] > 1)).mean() * 100)
    duplicate_pct = float(df.duplicated(subset=["timestamp", "y_score", "y_true"]).mean() * 100)
    return {
        "missing_pct": missing_pct,
        "invalid_scores_pct": invalid_scores,
        "duplicate_pct": duplicate_pct,
    }


def threshold_metrics(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    pred = (df["y_score"] >= threshold).astype(int)
    tp = int(((pred == 1) & (df["y_true"] == 1)).sum())
    fp = int(((pred == 1) & (df["y_true"] == 0)).sum())
    fn = int(((pred == 0) & (df["y_true"] == 1)).sum())
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    return {
        "precision": precision,
        "recall": recall,
        "flagged": int(pred.sum()),
    }


with st.sidebar:
    st.header("Dashboard Controls")
    source = st.radio("Data Source", ["Synthetic", "Upload CSV"], horizontal=False)
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42)
    days = st.slider("History (days)", min_value=30, max_value=365, value=120, step=10)
    samples = st.slider("Samples / day", min_value=50, max_value=1000, value=250, step=50)
    time_window = st.selectbox("Aggregation Window", options=["daily", "weekly", "monthly"], index=1)
    st.divider()
    st.subheader("Live Mode")
    auto_refresh = st.toggle("Auto-refresh dashboard", value=False)
    refresh_seconds = st.slider("Refresh every (seconds)", 5, 60, 15, 5)
    st.divider()
    st.subheader("Alert Thresholds")
    psi_alert = st.slider("PSI alert threshold", 0.05, 0.50, 0.20, 0.01)
    brier_alert = st.slider("Brier score alert threshold", 0.10, 0.45, 0.28, 0.01)
    latency_alert = st.slider("Latency alert threshold (ms)", 80, 300, 180, 5)
    high_risk_threshold = st.slider("High churn risk threshold", 0.50, 0.95, 0.75, 0.01)
    missing_alert = st.slider("Missing data alert (%)", 0.0, 10.0, 1.0, 0.1)

if source == "Upload CSV":
    file = st.file_uploader("Upload CSV with timestamp,y_true,y_score,x1,x2", type=["csv"])
    if file is None:
        st.info("Upload a CSV to use real monitoring data, or switch back to Synthetic.")
        st.stop()
    df = pd.read_csv(file)
    required = {"timestamp", "y_true", "y_score", "x1", "x2"}
    if not required.issubset(set(df.columns)):
        st.error(f"CSV missing required columns: {sorted(required)}")
        st.stop()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["y_pred"] = (df["y_score"] >= 0.5).astype(int)
else:
    df = load_data(int(seed), int(days), int(samples))

df = enrich_operational_signals(df)

with st.sidebar:
    versions = ["All"] + sorted(df["model_version"].unique().tolist())
    envs = ["All"] + sorted(df["environment"].unique().tolist())
    selected_version = st.selectbox("Model Version", versions, index=0)
    selected_env = st.selectbox("Environment", envs, index=0)

filtered_df = df.copy()
if selected_version != "All":
    filtered_df = filtered_df[filtered_df["model_version"] == selected_version]
if selected_env != "All":
    filtered_df = filtered_df[filtered_df["environment"] == selected_env]

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

metrics_df = compute_window_metrics(filtered_df, window=time_window)

if metrics_df.empty:
    st.warning("No metric windows available. Adjust controls to generate more data.")
    st.stop()

latest = metrics_df.iloc[-1]
first = metrics_df.iloc[0]

delta_ap = latest["average_precision"] - first["average_precision"]
delta_auc = latest["auc"] - first["auc"]
delta_brier = latest["brier_score"] - first["brier_score"]
delta_conf = latest["avg_confidence"] - first["avg_confidence"]

st.subheader("Health Overview")
top_1, top_2, top_3, top_4 = st.columns(4)
top_1.metric("Churn PR-AUC", f"{latest['average_precision']:.3f}", f"{delta_ap:+.3f}")
top_2.metric("ROC AUC", f"{latest['auc']:.3f}", f"{delta_auc:+.3f}")
top_3.metric("Risk Calibration (Brier)", f"{latest['brier_score']:.3f}", f"{delta_brier:+.3f}")
top_4.metric("Avg Churn Risk", f"{latest['avg_confidence']:.3f}", f"{delta_conf:+.3f}")

st.divider()
st.subheader("Active Usage and Live Changes")

usage = filtered_df.set_index("timestamp").resample("h").agg(
    requests=("y_true", "size"),
    avg_latency=("latency_ms", "mean"),
    error_rate=("is_error", "mean"),
)
usage = usage.reset_index()
recent_usage = usage.tail(24)

high_risk_share = float((filtered_df["y_score"] >= high_risk_threshold).mean())
u1, u2, u3 = st.columns(3)
u1.metric("Requests (last hour)", f"{int(recent_usage['requests'].iloc[-1]):,}", f"{int(recent_usage['requests'].iloc[-1] - recent_usage['requests'].iloc[-2]):+d}" if len(recent_usage) > 1 else None)
u2.metric("High-Risk Customers", f"{high_risk_share * 100:.2f}%")
u3.metric("Latency P50 (ms)", f"{filtered_df['latency_ms'].median():.1f}", f"{(recent_usage['avg_latency'].iloc[-1] - recent_usage['avg_latency'].iloc[-2]):+.1f}" if len(recent_usage) > 1 else None)

alert_messages: list[str] = []
if not pd.isna(latest["brier_score"]) and latest["brier_score"] > brier_alert:
    alert_messages.append(f"Calibration risk: Brier score {latest['brier_score']:.3f} > {brier_alert:.3f}")
if recent_usage["avg_latency"].iloc[-1] > latency_alert:
    alert_messages.append(f"Latency spike: {recent_usage['avg_latency'].iloc[-1]:.1f}ms > {latency_alert}ms")
if high_risk_share > 0.35:
    alert_messages.append(f"High-risk surge: {high_risk_share * 100:.1f}% customers above threshold {high_risk_threshold:.2f}")
if len(usage) >= 24:
    baseline_requests = usage["requests"].iloc[:-1]
    std_requests = max(float(baseline_requests.std()), 1.0)
    z_score = (float(usage["requests"].iloc[-1]) - float(baseline_requests.mean())) / std_requests
    if z_score > 2.5:
        alert_messages.append(f"Usage spike anomaly: request z-score {z_score:.2f}")

if alert_messages:
    st.error("Active alerts: " + " | ".join(alert_messages))
else:
    st.success("No active alerts under current thresholds.")

usage_fig = go.Figure()
usage_fig.add_trace(go.Bar(x=recent_usage["timestamp"], y=recent_usage["requests"], name="Requests / hour"))
usage_fig.add_trace(go.Scatter(x=recent_usage["timestamp"], y=recent_usage["avg_latency"], mode="lines+markers", yaxis="y2", name="Avg Latency (ms)"))
usage_fig.update_layout(
    title="Real-Time Scoring Throughput and Latency",
    xaxis_title="Time",
    yaxis_title="Requests",
    yaxis2=dict(title="Latency (ms)", overlaying="y", side="right"),
    legend_title="Signal",
)
st.plotly_chart(usage_fig, use_container_width=True)

risk_hourly = filtered_df.assign(high_risk=(filtered_df["y_score"] >= high_risk_threshold).astype(int))
risk_hourly = risk_hourly.set_index("timestamp").resample("h").agg(
    high_risk_share=("high_risk", "mean"),
    observed_churn_rate=("y_true", "mean"),
)
risk_hourly = risk_hourly.reset_index().tail(48)
risk_fig = go.Figure()
risk_fig.add_trace(
    go.Scatter(
        x=risk_hourly["timestamp"],
        y=risk_hourly["high_risk_share"],
        mode="lines+markers",
        name="Predicted High-Risk Share",
    )
)
risk_fig.add_trace(
    go.Scatter(
        x=risk_hourly["timestamp"],
        y=risk_hourly["observed_churn_rate"],
        mode="lines+markers",
        name="Observed Churn Rate",
    )
)
risk_fig.update_layout(
    title="High-Risk Population vs Observed Churn (Hourly)",
    xaxis_title="Time",
    yaxis_title="Rate",
)
st.plotly_chart(risk_fig, use_container_width=True)

st.divider()
tabs = st.tabs(
    [
        "Churn Model Performance",
        "Risk Confidence & Thresholds",
        "Drift Analysis",
        "Data Quality & Segments",
        "Business Impact",
        "Raw Metrics",
    ]
)

with tabs[0]:
    perf_fig = go.Figure()
    perf_fig.add_trace(go.Scatter(x=metrics_df["window"], y=metrics_df["average_precision"], mode="lines+markers", name="Avg Precision"))
    perf_fig.add_trace(go.Scatter(x=metrics_df["window"], y=metrics_df["auc"], mode="lines+markers", name="ROC AUC"))
    perf_fig.update_layout(title="Churn Ranking Performance Over Time", xaxis_title="Window", yaxis_title="Score", legend_title="Metric")
    st.plotly_chart(perf_fig, use_container_width=True)

with tabs[1]:
    row_b_left, row_b_right = st.columns(2)
    with row_b_left:
        calib_fig = go.Figure()
        calib_fig.add_trace(go.Scatter(x=metrics_df["window"], y=metrics_df["brier_score"], mode="lines+markers", name="Brier Score"))
        calib_fig.add_trace(go.Scatter(x=metrics_df["window"], y=metrics_df["avg_confidence"], mode="lines+markers", name="Avg Confidence"))
        calib_fig.update_layout(title="Churn Risk Calibration Stability", xaxis_title="Window", yaxis_title="Value", legend_title="Metric")
        st.plotly_chart(calib_fig, use_container_width=True)
    with row_b_right:
        pr_op_fig = go.Figure()
        pr_op_fig.add_trace(go.Scatter(x=metrics_df["window"], y=metrics_df["precision_at_50_recall"], mode="lines+markers", name="Precision @ 50% Recall"))
        pr_op_fig.add_trace(go.Scatter(x=metrics_df["window"], y=metrics_df["recall_at_80_precision"], mode="lines+markers", name="Recall @ 80% Precision"))
        pr_op_fig.update_layout(title="Churn Threshold Operating Point Movement", xaxis_title="Window", yaxis_title="Metric Value")
        st.plotly_chart(pr_op_fig, use_container_width=True)

    confidence_by_label = pd.DataFrame(
        {
            "window": np.repeat(metrics_df["window"], 2),
            "label": ["Positive" if i % 2 == 0 else "Negative" for i in range(len(metrics_df) * 2)],
            "mean_confidence": np.ravel(np.column_stack((metrics_df["avg_positive_confidence"], metrics_df["avg_negative_confidence"]))),
        }
    )
    group_fig = px.line(
        confidence_by_label,
        x="window",
        y="mean_confidence",
        color="label",
        markers=True,
        title="Risk Separation: Churned vs Retained Customers",
    )
    st.plotly_chart(group_fig, use_container_width=True)

with tabs[2]:
    feature = st.selectbox("Feature to Monitor", options=["x1", "x2"], index=0)
    min_ts = filtered_df["timestamp"].min().to_pydatetime()
    max_ts = filtered_df["timestamp"].max().to_pydatetime()
    default_mid = min_ts + (max_ts - min_ts) / 2

    col_1, col_2 = st.columns(2)
    with col_1:
        baseline_range = st.date_input(
            "Baseline Range",
            value=(min_ts.date(), default_mid.date()),
            min_value=min_ts.date(),
            max_value=max_ts.date(),
            key="baseline_range",
        )
    with col_2:
        comparison_range = st.date_input(
            "Comparison Range",
            value=(default_mid.date(), max_ts.date()),
            min_value=min_ts.date(),
            max_value=max_ts.date(),
            key="comparison_range",
        )

    if isinstance(baseline_range, tuple) and len(baseline_range) == 2 and isinstance(comparison_range, tuple) and len(comparison_range) == 2:
        drift = compute_drift_metrics(
            filtered_df,
            feature=feature,
            baseline_start=pd.Timestamp(baseline_range[0]),
            baseline_end=pd.Timestamp(baseline_range[1]) + pd.Timedelta(hours=23, minutes=59, seconds=59),
            comparison_start=pd.Timestamp(comparison_range[0]),
            comparison_end=pd.Timestamp(comparison_range[1]) + pd.Timedelta(hours=23, minutes=59, seconds=59),
        )

        d1, d2, d3 = st.columns(3)
        d1.metric("PSI", f"{drift['psi']:.3f}")
        d2.metric("Wasserstein", f"{drift['wasserstein']:.3f}")
        d3.metric("Mean Shift", f"{drift['mean_shift']:+.3f}")
        if not pd.isna(drift["psi"]) and drift["psi"] > psi_alert:
            st.warning(f"Drift alert: PSI {drift['psi']:.3f} crossed threshold {psi_alert:.3f}")

        baseline_mask = (filtered_df["timestamp"] >= pd.Timestamp(baseline_range[0])) & (
            filtered_df["timestamp"] <= pd.Timestamp(baseline_range[1]) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        )
        compare_mask = (filtered_df["timestamp"] >= pd.Timestamp(comparison_range[0])) & (
            filtered_df["timestamp"] <= pd.Timestamp(comparison_range[1]) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        )
        drift_frame = pd.concat(
            [
                pd.DataFrame({"value": filtered_df.loc[baseline_mask, feature], "segment": "Baseline"}),
                pd.DataFrame({"value": filtered_df.loc[compare_mask, feature], "segment": "Comparison"}),
            ]
        )
        hist_fig = px.histogram(
            drift_frame,
            x="value",
            color="segment",
            nbins=40,
            barmode="overlay",
            opacity=0.55,
            title=f"Distribution Shift for {feature}",
        )
        st.plotly_chart(hist_fig, use_container_width=True)

with tabs[3]:
    st.subheader("Data Quality Checks")
    quality = compute_quality_checks(filtered_df)
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing Values", f"{quality['missing_pct']:.2f}%")
    q2.metric("Invalid Score Range", f"{quality['invalid_scores_pct']:.2f}%")
    q3.metric("Duplicate Events", f"{quality['duplicate_pct']:.2f}%")
    if quality["missing_pct"] > missing_alert:
        st.warning(
            f"Data quality alert: missing values {quality['missing_pct']:.2f}% exceed threshold {missing_alert:.2f}%"
        )

    st.subheader("Segment Monitoring")
    segment_df = (
        filtered_df.assign(high_risk=(filtered_df["y_score"] >= high_risk_threshold).astype(int))
        .groupby(["model_version", "environment"], as_index=False)
        .agg(
            events=("y_true", "size"),
            churn_rate=("y_true", "mean"),
            avg_risk=("y_score", "mean"),
            high_risk_share=("high_risk", "mean"),
            latency_ms=("latency_ms", "mean"),
        )
        .sort_values("events", ascending=False)
    )
    st.dataframe(segment_df, use_container_width=True)

    seg_fig = px.bar(
        segment_df,
        x="model_version",
        y="high_risk_share",
        color="environment",
        barmode="group",
        title="High-Risk Share by Model Version and Environment",
    )
    st.plotly_chart(seg_fig, use_container_width=True)

with tabs[4]:
    st.subheader("Threshold Simulator")
    decision_threshold = st.slider("Decision threshold for retention action", 0.10, 0.95, 0.65, 0.01)
    tm = threshold_metrics(filtered_df, decision_threshold)
    t1, t2, t3 = st.columns(3)
    t1.metric("Precision at threshold", f"{tm['precision']:.3f}")
    t2.metric("Recall at threshold", f"{tm['recall']:.3f}")
    t3.metric("Customers flagged", f"{tm['flagged']:,}")

    st.subheader("Retention ROI Estimator")
    c1, c2, c3 = st.columns(3)
    with c1:
        avg_value = st.number_input("Average monthly customer value ($)", min_value=10.0, value=120.0, step=5.0)
    with c2:
        save_rate = st.slider("Campaign save rate on true churners", 0.01, 0.90, 0.25, 0.01)
    with c3:
        offer_cost = st.number_input("Offer/contact cost per flagged customer ($)", min_value=0.0, value=8.0, step=1.0)

    flagged = tm["flagged"]
    expected_true_churners = tm["precision"] * flagged
    estimated_saved = expected_true_churners * save_rate
    estimated_gain = estimated_saved * avg_value
    campaign_cost = flagged * offer_cost
    estimated_net = estimated_gain - campaign_cost

    r1, r2, r3 = st.columns(3)
    r1.metric("Estimated customers saved", f"{estimated_saved:,.0f}")
    r2.metric("Estimated campaign cost", f"${campaign_cost:,.0f}")
    r3.metric("Estimated net monthly impact", f"${estimated_net:,.0f}")

    alerts_df = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp.utcnow()] * len(alert_messages) if alert_messages else [pd.Timestamp.utcnow()],
            "severity": ["high"] * len(alert_messages) if alert_messages else ["info"],
            "message": alert_messages if alert_messages else ["No active alerts under current thresholds."],
        }
    )
    st.subheader("Alert Log Export")
    st.dataframe(alerts_df, use_container_width=True)
    st.download_button(
        "Download alerts CSV",
        data=alerts_df.to_csv(index=False),
        file_name="churn_alert_log.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download monitoring snapshot CSV",
        data=filtered_df.to_csv(index=False),
        file_name="churn_monitoring_snapshot.csv",
        mime="text/csv",
    )

with tabs[5]:
    st.subheader("Window-Level Metrics Table")
    st.dataframe(metrics_df, use_container_width=True)
    st.subheader("Latest Events")
    st.dataframe(
        filtered_df.sort_values("timestamp", ascending=False)[
            ["timestamp", "model_version", "environment", "y_true", "y_score", "latency_ms", "is_error"]
        ].head(150),
        use_container_width=True,
    )

if auto_refresh:
    st.caption(f"Auto-refresh enabled: updating every {refresh_seconds}s")
    time.sleep(refresh_seconds)
    st.rerun()
