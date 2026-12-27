# Real-Time EV Telemetry Anomaly Detection & Charging Behavior Clustering

An end-to-end **EV sensor streaming analytics, fault detection, and charging-load segmentation pipeline** combining **SQLite**, **statistical MAD Z-score + Scikit-learn `IsolationForest`**, **silhouette-tuned `KMeans` clustering**, and an **interactive Streamlit + Plotly operations dashboard**.

> **Note:** Uses deterministic **synthetic EV sensor & charging session data (`seed=42`)** for portfolio demonstration.

## Architecture

```mermaid
flowchart LR
    A[12K Telemetry Stream + 900 Charging Sessions] --> B[SQLite Persistence]
    A --> C[MAD Z-Score >3.5 & IsolationForest]
    C --> D[Fault Alerts: Thermal / Voltage Sag / Cell Delta]
    A --> E[StandardScaler + KMeans (Silhouette-tuned k)]
    E --> F[Charging Archetypes & Hourly kW Load Curve]
    D --> G[Streamlit + Plotly Ops Dashboard]
    F --> G
```

## Verified Results
### Real-Time Fault Detection (`12,000` readings · `300` labeled faults, `2.5%`)
| Detector | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| **MAD Z-Score (>3.5)** | 313 | **0.9489** | **0.9900** | **0.9690** |
| IsolationForest (`contamination=0.025`) | 300 | 0.8400 | 0.8400 | 0.8400 |

### Charging Behavior Archetypes (`900` sessions · Silhouette = `0.566`, optimal `k = 3`)
| Profile | Sessions | Avg C-Rate | Avg Start SoC | Avg Duration (min) | Avg Peak kW |
|---|---:|---:|---:|---:|---:|
| Slow Depot Chargers | 300 | 0.39 | 18.1% | 310.7 | 5.02 |
| Heavy-Load Top-Up | 300 | 0.95 | 14.3% | 77.0 | 12.15 |
| Mid-Day Fast Chargers | 300 | 1.33 | 32.2% | 43.4 | 17.03 |

## Quickstart
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.pipeline
streamlit run dashboard/app.py
```
