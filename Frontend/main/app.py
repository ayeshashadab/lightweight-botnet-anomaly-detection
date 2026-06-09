"""
==============================================================================
  Network Botnet & Anomaly Detection - Gradio Frontend
  Project: COC6919 | Ayesha Shadab | Faculty No: 25CPMEA127
  Framework: Hybrid (Autoencoder + Random Forest + LR + DT)
  Dataset: CIC-IDS2017
==============================================================================

HOW TO RUN:
    1. Install dependencies:
       pip install gradio scikit-learn tensorflow pandas numpy joblib

    2. Make sure your trained model files are in the same folder:
         - autoencoder.keras       (Keras autoencoder)
         - random_forest_model.pkl
         - logistic_regression_model.pkl (optional)
         - decision_tree_model.pkl       (optional)
         - scaler.pkl

    3. Run:
       python app.py

    4. Open http://localhost:7860 in your browser
==============================================================================
"""

import gradio as gr
import numpy as np
import pandas as pd
import joblib
import os
import json

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠️  TensorFlow not found. Autoencoder predictions will be disabled.")

# ─────────────────────────────────────────────────────────────────────────────
# TOP-15 FEATURES (feature importance analysis in the notebook)
# Update this list if you selected different features
# ─────────────────────────────────────────────────────────────────────────────
TOP_FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Total",
]

NUM_FEATURES = len(TOP_FEATURES)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

def load_models():
    models = {}

    # Scaler (required)
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    if os.path.exists(scaler_path):
        models["scaler"] = joblib.load(scaler_path)
    else:
        models["scaler"] = None
        print("⚠️  scaler.pkl not found – using identity transform.")

    # Autoencoder
    ae_path = os.path.join(MODEL_DIR, "autoencoder.keras")
    if TF_AVAILABLE and os.path.exists(ae_path):
        models["autoencoder"] = tf.keras.models.load_model(ae_path)
    else:
        models["autoencoder"] = None

    # Random Forest
    rf_path = os.path.join(MODEL_DIR, "random_forest_model.pkl")
    models["rf"] = joblib.load(rf_path) if os.path.exists(rf_path) else None

    # Logistic Regression
    lr_path = os.path.join(MODEL_DIR, "logistic_regression_model.pkl")
    models["lr"] = joblib.load(lr_path) if os.path.exists(lr_path) else None

    # Decision Tree
    dt_path = os.path.join(MODEL_DIR, "decision_tree_model.pkl")
    models["dt"] = joblib.load(dt_path) if os.path.exists(dt_path) else None

    return models


MODELS = load_models()

# ─────────────────────────────────────────────────────────────────────────────
# AE THRESHOLD  (set dynamically once AE is loaded, or override here)
# ─────────────────────────────────────────────────────────────────────────────
AE_THRESHOLD = 0.05   # default; user can override in the UI


# ─────────────────────────────────────────────────────────────────────────────
# CORE PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def predict_sample(raw: np.ndarray, ae_threshold: float):
    """
    Takes a raw feature vector (1 × N), scales it, runs all available models,
    and returns a dict of results.
    """
    results = {}
    scaler = MODELS["scaler"]

    # Scale
    if scaler is not None:
        try:
            X = scaler.transform(raw)
        except Exception:
            # If saved scaler has different n_features, warn and skip
            X = raw
            results["scaler_warning"] = "⚠️  Scaler mismatch – raw features used."
    else:
        X = raw

    # ── Autoencoder ──────────────────────────────────────────────────────────
    ae = MODELS["autoencoder"]
    if ae is not None:
        try:
            recon = ae.predict(X, verbose=0)
            error = float(np.mean((X - recon) ** 2))
            ae_label = "ANOMALY" if error > ae_threshold else " NORMAL"
            results["autoencoder"] = {
                "label": ae_label,
                "reconstruction_error": round(error, 6),
                "threshold": round(ae_threshold, 6),
            }
        except Exception as e:
            results["autoencoder"] = {"error": str(e)}
    else:
        results["autoencoder"] = {"error": "Model not loaded"}

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf = MODELS["rf"]
    if rf is not None:
        try:
            pred = int(rf.predict(X)[0])
            proba = rf.predict_proba(X)[0]
            results["random_forest"] = {
                "label": "ANOMALY" if pred == 1 else "NORMAL",
                "confidence": round(float(max(proba)) * 100, 2),
                "proba_normal": round(float(proba[0]) * 100, 2),
                "proba_attack": round(float(proba[1]) * 100, 2),
            }
        except Exception as e:
            results["random_forest"] = {"error": str(e)}
    else:
        results["random_forest"] = {"error": "Model not loaded"}

    # ── Logistic Regression ───────────────────────────────────────────────────
    lr = MODELS["lr"]
    if lr is not None:
        try:
            pred = int(lr.predict(X)[0])
            proba = lr.predict_proba(X)[0]
            results["logistic_regression"] = {
                "label": "ANOMALY" if pred == 1 else "NORMAL",
                "confidence": round(float(max(proba)) * 100, 2),
            }
        except Exception as e:
            results["logistic_regression"] = {"error": str(e)}
    else:
        results["logistic_regression"] = {"error": "Model not loaded"}

    # ── Decision Tree ─────────────────────────────────────────────────────────
    dt = MODELS["dt"]
    if dt is not None:
        try:
            pred = int(dt.predict(X)[0])
            proba = dt.predict_proba(X)[0]
            results["decision_tree"] = {
                "label": "ANOMALY" if pred == 1 else "NORMAL",
                "confidence": round(float(max(proba)) * 100, 2),
            }
        except Exception as e:
            results["decision_tree"] = {"error": str(e)}
    else:
        results["decision_tree"] = {"error": "Model not loaded"}

    return results


# ─────────────────────────────────────────────────────────────────────────────
# FORMAT OUTPUT AS HTML CARD
# ─────────────────────────────────────────────────────────────────────────────
def format_result_html(results: dict, sample_info: str = "") -> str:
    ae = results.get("autoencoder", {})
    rf = results.get("random_forest", {})
    lr = results.get("logistic_regression", {})
    dt = results.get("decision_tree", {})

    def badge(label):
        if "ANOMALY" in label:
            return f'<span style="background:#ff4b4b;color:white;padding:4px 12px;border-radius:12px;font-weight:bold;font-size:15px;">{label}</span>'
        elif "NORMAL" in label:
            return f'<span style="background:#21c45d;color:white;padding:4px 12px;border-radius:12px;font-weight:bold;font-size:15px;">{label}</span>'
        else:
            return f'<span style="background:#888;color:white;padding:4px 12px;border-radius:12px;">{label}</span>'

    def model_row(name, icon, data):
        if "error" in data:
            return f"""
            <tr>
              <td style="padding:10px"><b>{icon} {name}</b></td>
              <td colspan="2" style="color:#aaa;padding:10px">⚠️ {data['error']}</td>
            </tr>"""
        label = data.get("label", "—")
        detail = ""
        if "reconstruction_error" in data:
            detail = f"Reconstruction Error: <b>{data['reconstruction_error']}</b> | Threshold: <b>{data['threshold']}</b>"
        elif "confidence" in data:
            detail = f"Confidence: <b>{data['confidence']}%</b>"
            if "proba_normal" in data:
                detail += f" | Normal: {data['proba_normal']}% | Attack: {data['proba_attack']}%"
        return f"""
        <tr style="border-bottom:1px solid #222">
          <td style="padding:10px 14px"><b>{icon} {name}</b></td>
          <td style="padding:10px 14px">{badge(label)}</td>
          <td style="padding:10px 14px;color:#ccc;font-size:13px">{detail}</td>
        </tr>"""

    # Hybrid verdict: majority vote among available classifiers
    votes = []
    for d in [ae, rf, lr, dt]:
        lbl = d.get("label", "")
        if "ANOMALY" in lbl:
            votes.append(1)
        elif "NORMAL" in lbl:
            votes.append(0)

    if votes:
        verdict = "ANOMALY DETECTED" if sum(votes) > len(votes) / 2 else "NORMAL TRAFFIC"
        verdict_color = "#ff4b4b" if "ANOMALY" in verdict else "#21c45d"
    else:
        verdict = "⚠️ Insufficient models"
        verdict_color = "#888"

    html = f"""
    <div style="font-family:'Segoe UI',sans-serif;background:#1a1a2e;border-radius:16px;padding:24px;color:#eee;max-width:900px">

      <div style="text-align:center;margin-bottom:20px">
        <h2 style="margin:0;color:#a78bfa">Network Traffic Classification</h2>
        <p style="color:#888;margin:4px 0 0">{sample_info}</p>
      </div>

      <!-- Hybrid Verdict -->
      <div style="background:{verdict_color}22;border:2px solid {verdict_color};border-radius:12px;
                  text-align:center;padding:18px;margin-bottom:20px">
        <div style="font-size:22px;font-weight:bold;color:{verdict_color}">{verdict}</div>
        <div style="color:#aaa;font-size:13px;margin-top:4px">Hybrid Majority-Vote Decision ({sum(v==1 for v in votes)}/{len(votes)} models flagged as anomaly)</div>
      </div>

      <!-- Per-model table -->
      <table style="width:100%;border-collapse:collapse;background:#16213e;border-radius:10px;overflow:hidden">
        <thead>
          <tr style="background:#0f3460;color:#a78bfa;text-align:left">
            <th style="padding:10px 14px">Model</th>
            <th style="padding:10px 14px">Prediction</th>
            <th style="padding:10px 14px">Details</th>
          </tr>
        </thead>
        <tbody>
          {model_row("Autoencoder","🧠" ,ae)}
          {model_row("Random Forest", "🌲", rf)}
          {model_row("Logistic Regression", "📈", lr)}
          {model_row("Decision Tree","🌳", dt)}
        </tbody>
      </table>

      {"<p style='color:#f59e0b;font-size:13px;margin-top:10px'>⚠️ " + results.get('scaler_warning','') + "</p>" if results.get('scaler_warning') else ""}

      <p style="color:#555;font-size:11px;text-align:right;margin-top:12px">
        COC6919 | Ayesha Shadab | Hybrid ML Framework for Network Anomaly Detection
      </p>
    </div>
    """
    return html


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO HANDLERS
# ─────────────────────────────────────────────────────────────────────────────

def predict_from_csv(file, ae_threshold, row_index):
    """Load a CSV file, pick a row, and classify it."""
    if file is None:
        return "<p style='color:red'>Please upload a CSV file.</p>", ""

    try:
        df = pd.read_csv(file.name)
        df.columns = df.columns.str.strip()

        # Drop label column if present
        for lcol in ["Label", "label"]:
            if lcol in df.columns:
                true_label = df[lcol].iloc[int(row_index)]
                df = df.drop(columns=[lcol])
                break
        else:
            true_label = "Unknown"

        df = df.select_dtypes(include=[np.number])
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        idx = int(row_index) % len(df)
        raw = df.iloc[idx].values.reshape(1, -1)

        results = predict_sample(raw, float(ae_threshold))
        info = f"Row {idx} | True Label: <b>{true_label}</b> | {raw.shape[1]} features"
        html = format_result_html(results, info)

        # Show feature values as a small table
        feat_html = df.iloc[idx].to_frame(name="Value").head(20).to_html(
            classes="", border=0,
        )

        return html, f"<div style='font-size:12px;color:#aaa'>{feat_html}</div>"

    except Exception as e:
        return f"<p style='color:red'> Error: {e}</p>", ""


def predict_from_manual(ae_threshold, *values):
    """Classify from manually entered feature values."""
    try:
        raw = np.array([float(v) if v not in ("", None) else 0.0 for v in values]).reshape(1, -1)
        results = predict_sample(raw, float(ae_threshold))
        html = format_result_html(results, f"Manual Input | {len(values)} features")
        return html
    except Exception as e:
        return f"<p style='color:red'> Error: {e}</p>"


def predict_from_json(json_text, ae_threshold):
    """Classify from pasted JSON (dict or list of values)."""
    try:
        data = json.loads(json_text)
        if isinstance(data, dict):
            raw = np.array(list(data.values()), dtype=float).reshape(1, -1)
        elif isinstance(data, list):
            raw = np.array(data, dtype=float).reshape(1, -1)
        else:
            return "<p style='color:red'>JSON must be a dict or list.</p>"
        results = predict_sample(raw, float(ae_threshold))
        return format_result_html(results, f"JSON Input | {raw.shape[1]} features")
    except Exception as e:
        return f"<p style='color:red'> Error: {e}</p>"


# 
# GRADIO UI
# 

THEME = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif"],
).set(
    body_background_fill="#0f0f1a",
    body_text_color="#e2e8f0",
    block_background_fill="#1a1a2e",
    block_border_color="#2d2d4e",
    input_background_fill="#16213e",
    button_primary_background_fill="#7c3aed",
    button_primary_background_fill_hover="#6d28d9",
    button_primary_text_color="white",
)

MODEL_STATUS_MD = f"""
### Loaded Models
| Model | Status |
|---|---|
| Autoencoder | {"Loaded" if MODELS['autoencoder'] else "❌ Not Found"} |
| Random Forest | {"Loaded" if MODELS['rf'] else "❌ Not Found"} |
| Logistic Regression | {"Loaded" if MODELS['lr'] else "❌ Not Found"} |
| Decision Tree | {"Loaded" if MODELS['dt'] else "❌ Not Found"} |
| Scaler | {"Loaded" if MODELS['scaler'] else "⚠️ Missing"} |

"""

with gr.Blocks(theme=THEME, title="Network Anomaly Detector") as demo:

    #  Header 
    gr.HTML("""
    <div style="text-align:center;padding:24px 0 8px;font-family:'Inter',sans-serif">
      <h1 style="color:#a78bfa;font-size:28px;margin:0">
         Network Botnet & Anomaly Detection
      </h1>
      <p style="color:#64748b;margin:6px 0 0;font-size:14px">
        Hybrid ML Framework · Autoencoder + Random Forest · CIC-IDS2017
        <br>COC6919 | Ayesha Shadab | M.Tech CSE
      </p>
    </div>
    """)

    with gr.Row():
        # Sidebar: model status + threshold
        with gr.Column(scale=1, min_width=240):
            gr.Markdown(MODEL_STATUS_MD)
            ae_threshold = gr.Slider(
                minimum=0.001, maximum=0.5, value=0.05, step=0.001,
                label="AE Reconstruction Threshold",
                info="Samples with error > threshold → ANOMALY",
            )
            gr.Markdown("""
---
**How it works:**
1. Upload CSV / paste JSON / enter values manually
2. The hybrid framework runs all loaded models
3. A majority-vote verdict is shown

**Hybrid Framework:**
- Autoencoder → reconstruction error
- Random Forest → ensemble classification
- LR & DT → supporting classifiers
            """)

        # ── Main panel: tabs ───────────────────────────────────────────────────
        with gr.Column(scale=3):
            with gr.Tabs():

                # ── Tab 1: CSV Upload ─────────────────────────────────────────
                with gr.Tab("CSV Upload"):
                    gr.Markdown("Upload any CIC-IDS2017 CSV (or compatible dataset). The app will classify row by row.")
                    with gr.Row():
                        csv_file = gr.File(label="Upload CSV file", file_types=[".csv"])
                        row_idx = gr.Number(value=0, label="Row Index to Classify", precision=0)
                    csv_btn = gr.Button("Classify Row", variant="primary")
                    csv_result = gr.HTML(label="Result")
                    csv_features = gr.HTML(label="Feature Preview (first 20 cols)")
                    csv_btn.click(
                        predict_from_csv,
                        inputs=[csv_file, ae_threshold, row_idx],
                        outputs=[csv_result, csv_features],
                    )

                # ── Tab 2: JSON Paste ─────────────────────────────────────────
                with gr.Tab("Paste JSON"):
                    gr.Markdown("""
Paste a JSON dict (feature_name → value) or a list of numeric values.

**Example dict:**
```json
{"Destination Port": 80, "Flow Duration": 120000, "Total Fwd Packets": 5, ...}
```
**Example list:**
```json
[80, 120000, 5, 3, 1400, 200, 1460, 40, 1460, 66.7, 58333.3, 41.7, 2400, 3500, 120000]
```
                    """)
                    json_input = gr.Textbox(
                        label="Feature JSON",
                        placeholder='{"Destination Port": 80, "Flow Duration": 120000, ...}',
                        lines=8,
                    )
                    json_btn = gr.Button("Classify", variant="primary")
                    json_result = gr.HTML(label="Result")
                    json_btn.click(
                        predict_from_json,
                        inputs=[json_input, ae_threshold],
                        outputs=[json_result],
                    )

                # ── Tab 4: About ──────────────────────────────────────────────
                with gr.Tab("ℹAbout"):
                    gr.Markdown("""
##
> *"A Lightweight Machine Learning-Based Framework for Network Botnet and
> Anomaly Detection in Resource-Constrained Environments"*

**Student:** Ayesha Shadab | Faculty No: 25CPMEA127 | Enrollment: GR3386
**Supervisor:** Mr. Mohammad Abdul Qadeer
**Co-Supervisor:** Mr. Muneeb H. Khan

---

### Framework Architecture
```
Network Traffic
      │
Feature Extraction (CIC-IDS2017 features)
      │
Preprocessing - StandardScaler
      │
      ├ Autoencoder ─ Reconstruction Error > Threshold? → ANOMALY/NORMAL
      │
      ├ Random Forest ─ Class Prediction (0=Benign, 1=Attack)
      │
      ├ Logistic Regression ─ Class Prediction
      │
      └ Decision Tree ─ Class Prediction
                │
        Majority-Vote Hybrid Verdict
```

### Dataset
- **CIC-IDS2017** (Canadian Institute for Cybersecurity)
- Contains: Benign traffic + DDoS, PortScan, Bot, Web Attacks, etc.
- ~2.8M records, 78 features (top 15 selected via Random Forest importance)

### Detection Performance
| Model | Accuracy | Notes |
|---|---|---|
| Random Forest | ~99% | Ensemble, balanced weights |
| Autoencoder | ~85% | Unsupervised, threshold-based |
| Logistic Regression | ~88% | Fast baseline |
| Decision Tree | ~99% | Interpretable |
                    """)

    gr.HTML("""
    <div style="text-align:center;padding:12px 0 4px;color:#334155;font-size:12px">
      COC6919 · Hybrid ML Framework · Network Anomaly Detection · 2026
    </div>
    """)

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,         # set share=True to get a public Gradio link
        inbrowser=True,
    )
