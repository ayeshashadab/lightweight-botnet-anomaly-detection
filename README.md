# Lightweight ML Framework for Network Botnet and Anomaly Detection

## Overview

This project presents a lightweight machine learning framework for detecting botnet activity and anomalous network behavior in resource-constrained environments. The system leverages network traffic features and machine learning algorithms to identify malicious activities while maintaining low computational overhead.

The framework is designed to support efficient deployment in environments where computing resources are limited, making it suitable for edge devices, IoT environments, and lightweight security monitoring systems.

---

## Features

- Network traffic analysis and preprocessing
- Botnet traffic detection
- Network anomaly detection
- Lightweight machine learning models
- Feature engineering and data cleaning
- Performance evaluation using standard classification metrics
- Interactive web interface using Gradio
- Resource-efficient implementation suitable for constrained environments

---

## Tech Stack

### Programming Language
- Python

### Machine Learning
- Scikit-learn
  - sklearn.ensemble
  - sklearn.metrics
  - sklearn.model_selection
  - sklearn.preprocessing

### Data Processing
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn

### User Interface
- Gradio

### Development Tools
- Jupyter Notebook
- VS Code
- Git
- GitHub

---

## Dataset

This project utilizes network intrusion detection datasets containing both benign and malicious traffic records.

Dataset includes:
- Normal Network Traffic
- Botnet Traffic
- Various Network Attack Patterns

> Note: Large datasets are not included in this repository due to GitHub storage limitations.

---

## Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Dataset Balancing and Reduction
5. Model Training
6. Botnet and Anomaly Detection
7. Performance Evaluation
8. Deployment through Gradio Interface

---

## Project Structure

```text
lightweight-botnet-anomaly-detection/
│
├── notebooks/
│   ├── project_notebook.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── prediction.py
│
├── screenshots/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### Clone Repository

```bash
git clone https://github.com/ayeshashadab/lightweight-botnet-anomaly-detection.git
cd lightweight-botnet-anomaly-detection
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Launch the Gradio application:

```bash
python app.py
```

After execution, a local Gradio interface will be available in your browser.

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Performance metrics help assess the effectiveness of botnet and anomaly detection across different traffic classes.

---

## Results

The framework successfully identifies malicious network behavior while maintaining a lightweight computational footprint.

Key outcomes:

- Efficient network traffic classification
- Reduced computational overhead
- Suitable for deployment in resource-constrained environments
- Interactive prediction interface through Gradio

---

## Future Enhancements

- Real-time network packet capture
- Deep learning-based detection models
- Federated learning support
- Edge device deployment
- Cloud-integrated monitoring dashboard
- Explainable AI (XAI) integration

---

## Author

**Ayesha Shadab**

M.Tech (Software Engineering)

---

## License

This project is intended for academic and research purposes.
