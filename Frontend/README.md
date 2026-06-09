# Network Botnet & Anomaly Detection —  UI
## COC6919 | Ayesha Shadab | M.Tech CSE

---

### 1.Dependencies
```bash
pip install -r requirements.txt
```

### 2. Trained Models
 files in the **same folder** as `app.py`:

| File | Description |
|---|---|
| `autoencoder.keras` | trained Keras autoencoder (save with `model.save("autoencoder.keras")`) |
| `random_forest_model.pkl` | Trained RF (`joblib.dump(rf, "random_forest_model.pkl")`) |
| `logistic_regression_model.pkl` | Trained LR (optional) |
| `decision_tree_model.pkl` | Trained DT (optional) |
| `scaler.pkl` | **Required** StandardScaler (`joblib.dump(scaler, "scaler.pkl")`) |

### 3. Run
```bash
python app.py
```

Open → **http://localhost:7860**

---

## 

| Tab | What it does |
|---|---|
|  CSV Upload | Upload any CIC-IDS2017 CSV; classify any row by index |
|  Paste JSON | Paste `{"feature": value, ...}` or `[v1, v2, ...]` |
| ℹAbout | Project info & framework architecture |

---

##  Autoencoder Threshold

The sidebar slider controls the **reconstruction error threshold**.
- Samples with `MSE > threshold` → **ANOMALY**
- Default: `0.05`
- Recommended: Set it to the **95th percentile** of errors on training set (benign-only)

From notebook:
```python
threshold = np.percentile(y_score_ae, 95)
```

---

## Folder Structure
```
your_project/
├── app.py                          ← Gradio frontend (this file)
├── requirements.txt
├── autoencoder.keras               ← trained autoencoder
├── random_forest_model.pkl         ← trained RF
├── logistic_regression_model.pkl   ← trained LR
├── decision_tree_model.pkl         ← trained DT
└── scaler.pkl                      ← fitted StandardScaler
```

---

## Public Sharing
Set `share=True` in the last line of `app.py` to get a public Gradio link:
```python
demo.launch(share=True)
```

---

*COC6919 · Hybrid ML Framework · Network Anomaly Detection · 2025*
