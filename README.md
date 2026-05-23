# AURORA-DB: Autonomous Real-time Operational Reliability Agent for Databases

AURORA-DB is an end-to-end autonomous closed-loop MLOps and DevOps reliability framework designed to detect multi-dimensional system anomalies and execute self-healing mitigation sequences in database clusters. 

Instead of relying on classic, static alerting thresholds (e.g., triggering a warning only when CPU utilization crosses 80%), AURORA-DB utilizes an artificial neural network trained strictly on healthy steady-state telemetry to flag complex regression and restore database health without human intervention.

---

## 🚀 Core Architecture & Features

- **No-Framework Machine Learning:** Built entirely from scratch using vanilla `numpy` vector math—no heavy dependencies like PyTorch or TensorFlow.
- **Dynamic Anomaly Thresholding:** Automatically derives baseline variance standard deviations to establish structural boundary limits.
- **Self-Healing Automation Engine:** Features an internal finite state machine that maps anomaly severity streaks into real-time operational corrections (`clear_cache`, `restart_service`).
- **Root-Cause Explainability Layer:** Translates raw neural network reconstruction losses back into natural, human-readable descriptions showing exactly which metric (e.g., query latency) triggered the system panic.

---

## 🛠️ System Components & Module Functions

The workspace decouples operations into five highly isolated layers:

1. **`modules/monitor.py` (Database Probe & Metric Collector):** Intercepts and queries live database transactions. It samples a 4-dimensional real-time telemetry vector row containing:
   - `query_latency` (ms)
   - `error_count`
   - `cpu_usage` (%)
   - `memory_usage` (%)

2. **`modules/anomaly_detector.py` (The Neural Network Core):**
   Implements a 4-layer fully-connected Deep Autoencoder Neural Network topology ($4 \rightarrow 8 \rightarrow 2 \rightarrow 8 \rightarrow 4$). It uses **Z-Score standardization** on streaming features:
   $$x'_i = \frac{x_i - \mu_i}{\sigma_i + \epsilon}$$
   It flags anomalies whenever the calculated mean squared reconstruction loss crosses a dynamic statistical limit:
   $$\tau = \mu_{\text{train}} + 2.5 \cdot \sigma_{\text{train}}$$

3. **`modules/recovery.py` (Decision & Mitigation Engine):**
   Tracks sequential anomaly detection windows. If a disruption persists beyond the configured window limit, it acts safely by triggering targeted system interventions while enforcing strict cool-down delays to protect system stability.

4. **`modules/explainability.py` (The Explainer):**
   Deconstructs high-dimensional vector variances to isolate the exact metrics driving the network's reconstruction error, generating descriptive text for DevOps engineers.

5. **`modules/evaluator.py` (Performance Suite):**
   Aggregates processing metrics against timeline variables to calculate precise reliability, time-to-detection, and remediation statistics.

---

## 📦 Project Directory Layout

```text
AURORA-DB/
│
├── config/
│   └── config.yaml           # YAML parameters for model, DB, and limits
│
├── data/
│   ├── normal_data.csv       # Baseline training metrics matrix
│   └── autoencoder_model.pkl # Pickled numpy weights and biases configuration
│
├── modules/
│   ├── anomaly_detector.py   # Numpy Multi-layer Autoencoder Neural Network logic
│   ├── evaluator.py          # Framework reporting and json/csv metrics compilers
│   ├── explainability.py     # Root-cause feature extraction explainer
│   ├── monitor.py            # Live database probes and environment metric loop
│   └── recovery.py           # Finite state machine automated healing engine
│
├── scripts/
│   ├── generate_normal_data.py # Generates synthetic steady-state profiles
│   ├── train_model.py          # Calibrates network parameters and boundaries
│   └── run_experiment.py       # Orchestrates the runtime fault-injection pipeline
│
└── results/                  # Saved JSON evaluation metrics and summary CSV sheets
```
