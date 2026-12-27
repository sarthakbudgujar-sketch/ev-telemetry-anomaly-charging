"""Real-Time EV Telemetry Anomaly Detection & Charging Behavior Clustering.

Simulates streaming sensor telemetry across a commercial EV fleet, stores records in SQLite,
runs statistical rolling Z-score + IsolationForest fault detection against injected fault labels,
and segments charging archetypes via KMeans (silhouette-selected k).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42


def generate_stream_and_charging(n_ticks: int = 12000, n_vehicles: int = 60, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # 1. Minute-level telemetry stream with ~2.5% labeled injected faults
    vid = rng.integers(1, n_vehicles + 1, size=n_ticks)
    ts = pd.date_range("2026-11-01", periods=n_ticks, freq="min")
    pack_temp_c = rng.normal(33.5, 2.8, size=n_ticks)
    pack_voltage_v = rng.normal(52.4, 1.3, size=n_ticks)
    discharge_curr_a = np.clip(rng.normal(46.0, 14.0, size=n_ticks), 0.0, 115.0)
    cell_delta_mv = np.clip(rng.normal(24.0, 7.5, size=n_ticks), 6.0, 60.0)
    soc_pct = np.clip(rng.uniform(15.0, 96.0, size=n_ticks), 5.0, 100.0)

    is_fault = np.zeros(n_ticks, dtype=int)
    fault_type = np.full(n_ticks, "NORMAL", dtype=object)

    fault_idx = rng.choice(n_ticks, size=int(n_ticks * 0.025), replace=False)
    for i, idx in enumerate(fault_idx):
        kind = i % 3
        is_fault[idx] = 1
        if kind == 0:
            pack_temp_c[idx] += rng.uniform(13.0, 22.0)
            fault_type[idx] = "THERMAL_SPIKE"
        elif kind == 1:
            pack_voltage_v[idx] -= rng.uniform(6.2, 10.5)
            discharge_curr_a[idx] += rng.uniform(22.0, 40.0)
            fault_type[idx] = "VOLTAGE_SAG"
        else:
            cell_delta_mv[idx] += rng.uniform(48.0, 92.0)
            fault_type[idx] = "CELL_IMBALANCE"

    stream_df = pd.DataFrame(
        {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "vehicle_id": [f"EV-{v:03d}" for v in vid],
            "pack_temp_c": np.round(pack_temp_c, 2),
            "pack_voltage_v": np.round(pack_voltage_v, 2),
            "discharge_curr_a": np.round(discharge_curr_a, 2),
            "cell_delta_mv": np.round(cell_delta_mv, 1),
            "soc_pct": np.round(soc_pct, 1),
            "is_fault": is_fault,
            "fault_type": fault_type,
        }
    )

    # 2. Charging session behavior table (3 natural archetypes)
    session_rows: list[dict[str, Any]] = []
    archetypes = [
        ("Overnight Depot", 22.5, 0.38, 18.0, 74.0, 310.0),   # start_hr, c_rate, start_soc, end_soc, duration_min
        ("Mid-Day Fast", 13.5, 1.35, 32.0, 82.0, 42.0),
        ("Heavy-Load Top-Up", 18.0, 0.95, 14.0, 91.0, 78.0),
    ]
    for s_idx in range(900):
        arch_idx = s_idx % 3
        _, hr, crate, s_soc, e_soc, dur = archetypes[arch_idx]
        start_hr = float((hr + rng.normal(0, 1.4)) % 24)
        c_rate = float(np.clip(crate + rng.normal(0, 0.14), 0.2, 1.9))
        start_soc = float(np.clip(s_soc + rng.normal(0, 6.0), 5.0, 65.0))
        end_soc = float(np.clip(e_soc + rng.normal(0, 5.0), start_soc + 15.0, 100.0))
        duration_min = float(np.clip(dur + rng.normal(0, 12.0), 18.0, 420.0))
        energy_kwh = float(round(((end_soc - start_soc) / 100.0) * 12.8, 2))
        peak_kw = float(round(c_rate * 12.8, 2))
        session_rows.append(
            {
                "session_id": f"CHG-{s_idx+1:04d}",
                "vehicle_id": f"EV-{rng.integers(1, n_vehicles + 1):03d}",
                "start_hour": round(start_hr, 2),
                "c_rate": round(c_rate, 3),
                "start_soc_pct": round(start_soc, 1),
                "end_soc_pct": round(end_soc, 1),
                "dod_charged_pct": round(end_soc - start_soc, 1),
                "duration_min": round(duration_min, 1),
                "energy_kwh": energy_kwh,
                "peak_kw": peak_kw,
            }
        )
    charge_df = pd.DataFrame(session_rows)
    return stream_df, charge_df


def detect_anomalies(stream_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run statistical Z-score and IsolationForest real-time anomaly detection."""
    df = stream_df.copy()
    sensor_cols = ["pack_temp_c", "pack_voltage_v", "discharge_curr_a", "cell_delta_mv"]

    # Robust rolling/global Z-score rule (real-time alert baseline)
    z_flags = np.zeros(len(df), dtype=bool)
    for col in sensor_cols:
        med = df[col].median()
        mad = np.median(np.abs(df[col] - med)) * 1.4826
        z = np.abs((df[col] - med) / (mad if mad > 0 else 1.0))
        z_flags |= z > 3.5
    df["zscore_alert"] = z_flags.astype(int)

    # IsolationForest multivariate detector
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[sensor_cols])
    iso = IsolationForest(n_estimators=150, contamination=0.025, random_state=SEED)
    iso.fit(X_scaled)
    df["iforest_score"] = np.round(-iso.decision_function(X_scaled), 4)
    df["iforest_alert"] = (iso.predict(X_scaled) == -1).astype(int)

    y_true = df["is_fault"].to_numpy()
    metrics = {
        "total_readings": int(len(df)),
        "true_faults": int(y_true.sum()),
        "fault_rate_pct": round(float(y_true.mean() * 100), 2),
        "zscore": {
            "alerts": int(df["zscore_alert"].sum()),
            "precision": round(float(precision_score(y_true, df["zscore_alert"])), 4),
            "recall": round(float(recall_score(y_true, df["zscore_alert"])), 4),
            "f1": round(float(f1_score(y_true, df["zscore_alert"])), 4),
        },
        "isolation_forest": {
            "alerts": int(df["iforest_alert"].sum()),
            "precision": round(float(precision_score(y_true, df["iforest_alert"])), 4),
            "recall": round(float(recall_score(y_true, df["iforest_alert"])), 4),
            "f1": round(float(f1_score(y_true, df["iforest_alert"])), 4),
        },
    }
    return df, metrics


def cluster_charging_behavior(charge_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select optimal k via Silhouette score and cluster EV charging sessions."""
    df = charge_df.copy()
    feat_cols = ["c_rate", "start_soc_pct", "end_soc_pct", "duration_min"]
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feat_cols])

    sil_scores: dict[int, float] = {}
    best_k = 3
    best_sil = -1.0
    for k in (2, 3, 4, 5):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(X)
        sil = float(silhouette_score(X, labels))
        sil_scores[k] = round(sil, 4)
        if sil > best_sil:
            best_sil = sil
            best_k = k

    final_km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED)
    df["cluster"] = final_km.fit_predict(X)

    summary = (
        df.groupby("cluster", as_index=False)
        .agg(
            sessions=("session_id", "count"),
            avg_c_rate=("c_rate", "mean"),
            avg_start_soc=("start_soc_pct", "mean"),
            avg_duration_min=("duration_min", "mean"),
            avg_peak_kw=("peak_kw", "mean"),
            total_kwh=("energy_kwh", "sum"),
        )
        .sort_values("avg_c_rate")
    )

    # Label clusters deterministically by average C-rate
    labels_map: dict[int, str] = {}
    rank_names = ["Slow Depot Chargers", "Heavy-Load Top-Up", "Mid-Day Fast Chargers", "Cluster 4", "Cluster 5"]
    for rank, cid in enumerate(summary["cluster"].tolist()):
        labels_map[cid] = rank_names[rank] if rank < len(rank_names) else f"Cluster {rank + 1}"
    df["charging_profile"] = df["cluster"].map(labels_map)
    summary["charging_profile"] = summary["cluster"].map(labels_map)
    for col in ("avg_c_rate", "avg_start_soc", "avg_duration_min", "avg_peak_kw", "total_kwh"):
        summary[col] = summary[col].round(2)

    return df, {
        "sessions": int(len(df)),
        "optimal_k": int(best_k),
        "best_silhouette": round(best_sil, 4),
        "silhouette_by_k": sil_scores,
        "profiles": summary.to_dict(orient="records"),
    }


def persist_sqlite(stream_df: pd.DataFrame, charge_df: pd.DataFrame, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        stream_df.to_sql("telemetry_stream", conn, index=False)
        charge_df.to_sql("charging_sessions", conn, index=False)
    finally:
        conn.close()


def run_pipeline(base_dir: Path | None = None) -> dict[str, Any]:
    root = base_dir or Path(__file__).resolve().parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = root / "data" / "ev_stream.db"

    stream_raw, charge_raw = generate_stream_and_charging()
    stream_scored, anom_metrics = detect_anomalies(stream_raw)
    charge_clustered, cluster_metrics = cluster_charging_behavior(charge_raw)
    persist_sqlite(stream_scored, charge_clustered, db_path)

    report = {"anomaly_detection": anom_metrics, "charging_clustering": cluster_metrics}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    stream_scored.to_csv(out_dir / "stream_scored.csv", index=False)
    charge_clustered.to_csv(out_dir / "charging_clustered.csv", index=False)
    return report


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
