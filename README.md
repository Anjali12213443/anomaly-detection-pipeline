# Anomaly Detection Pipeline — Industrial Sensor Monitoring

An end-to-end anomaly detection system comparing three approaches — Statistical (Z-Score), Isolation Forest, and a PyTorch Autoencoder — on real industrial sensor telemetry data, with an interactive Plotly Dash monitoring dashboard.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Plotly Dash](https://img.shields.io/badge/Plotly-Dash%20Dashboard-green)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

---

## Project Overview

| Item | Detail |
|---|---|
| **Dataset** | SKAB (Skoltech Anomaly Benchmark) — water circulation system |
| **Readings** | 745 sensor readings at 1-second intervals |
| **Sensors** | 8 sensors — accelerometers, current, pressure, temperature, thermocouple, voltage, flow rate |
| **Anomalies** | 188 confirmed anomalies (25.2% of data) |
| **Models** | Z-Score Statistical, Isolation Forest, PyTorch Autoencoder |
| **Best Model** | Autoencoder — AUC-ROC 0.976, F1 0.730, Recall 1.000 |

---

## Model Comparison

| Model | F1 Score | AUC-ROC | Anomalies Detected |
|---|---|---|---|
| Z-Score Statistical | 0.142 | 0.630 | 23 / 188 |
| Isolation Forest | 0.444 | 0.738 | 186 / 188 |
| **Autoencoder (Deep Learning)** | **0.730** | **0.976** | **188 / 188** |

**Key finding:** The Autoencoder achieved perfect recall (1.000) — catching every single anomaly. Z-Score failed because real industrial anomalies are subtle pattern shifts, not extreme value outliers.

---

## Project Structure

```
anomaly_detection_pipeline/
├── data/
│   ├── raw/                         # SKAB dataset
│   └── processed/                   # Cleaned data and saved models
├── notebooks/
│   ├── 01_data_exploration.ipynb    # EDA and sensor visualization
│   └── 02_anomaly_models.ipynb      # Model training and comparison
├── src/
│   └── dashboard.py                 # Plotly Dash monitoring dashboard
└── README.md
```

---

## Key Features

- **3-model comparison** — Z-Score, Isolation Forest, and PyTorch Autoencoder evaluated side by side with F1, AUC-ROC, precision, and recall
- **Autoencoder trained on normal data only** — learns what healthy sensor behavior looks like; high reconstruction error = anomaly
- **Perfect recall (1.000)** — Autoencoder caught all 188 confirmed anomalies
- **Interactive Plotly Dash dashboard** — sensor selector, anomaly flags, model comparison charts, KPI cards
- **Labeled ground truth** — SKAB provides confirmed anomaly labels for rigorous evaluation

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/Anjali12213443/anomaly-detection-pipeline.git
cd anomaly-detection-pipeline
```

### 2. Install dependencies

```bash
python3 -m venv env
source env/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn torch plotly dash jupyter scipy
```

### 3. Run the notebooks

```bash
jupyter notebook
```

Open `notebooks/01_data_exploration.ipynb` then `notebooks/02_anomaly_models.ipynb`

### 4. Launch the dashboard

```bash
cd src
python dashboard.py
```

Open **http://127.0.0.1:8050** in your browser.

---

## Dashboard Features

- KPI cards — total readings, anomalies detected, anomaly rate, best AUC-ROC
- Interactive sensor selector — view any of 8 sensors with anomaly flags highlighted in red
- Model comparison bar chart — F1 and AUC-ROC side by side
- Anomaly timeline — shows exactly when the fault occurred

---

## Why Autoencoder Wins

The Autoencoder is trained **only on normal data**. It learns to reconstruct healthy sensor patterns accurately. When it sees anomalous data, reconstruction error is high — flagging it as an anomaly. This approach works where Z-Score fails because:

- Industrial anomalies are **subtle pattern shifts**, not extreme value spikes
- The Autoencoder captures **multivariate relationships** between sensors
- No contamination assumption needed — unlike Isolation Forest

---

## Tech Stack

- **Python** — Pandas, NumPy, Scikit-learn, SciPy
- **Deep Learning** — PyTorch (Autoencoder)
- **ML** — Isolation Forest, Z-Score Statistical Method
- **Visualization** — Plotly, Dash, Matplotlib, Seaborn
- **Dataset** — SKAB (Skoltech Anomaly Benchmark)
