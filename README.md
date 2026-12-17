# ⚙️ Predictive Maintenance Intelligence
### Machine Failure Prediction | Anomaly Detection | Failure Diagnostics

An end-to-end Machine Learning application that predicts potential machine failures, identifies unusual sensor behaviour, and estimates failure mechanisms using industrial sensor data.

Built with Python, Scikit-learn, Pandas and Streamlit, this project combines supervised learning, unsupervised anomaly detection and an interactive analytics dashboard into a unified predictive maintenance system.

---

## 📌 Project Overview

Unexpected equipment failures can lead to production downtime, maintenance expenses and operational inefficiencies.

**Predictive Maintenance Intelligence** explores how machine learning can help identify potential equipment failures before they occur.

The application analyzes machine operating parameters, estimates failure probability, detects unusual sensor patterns and provides diagnostic signals for different failure mechanisms.

The system provides:

- Machine failure probability prediction.
- Configurable classification decision threshold.
- Unsupervised anomaly detection.
- Four independent failure mechanism diagnostic models.
- Risk categorization and maintenance recommendations.
- Interactive machine health dashboard.
- Batch assessment of multiple machines using CSV files.
- Model performance reporting and sensor analytics.

> **Dataset note:** This project uses the AI4I 2020 Predictive Maintenance Dataset, a synthetic benchmark dataset. It is an academic and portfolio project, not a deployment connected to real industrial machinery.

---

## 🖥️ Application Screenshots

<!-- Add your dashboard screenshots inside docs/screenshots/ -->

| Dashboard | Description |
|---|---|
| Dashboard Overview | Machine configuration, failure prediction and risk assessment |
| Sensor Analytics | Visualization of machine sensor readings |
| Failure Diagnostics | Failure mechanism model scores |
| Model Performance | Classification and diagnostic evaluation reports |
| Batch Analysis | CSV-based assessment of multiple machines |
| Dataset Information | Dataset characteristics and project limitations |

<!-- Suggested screenshot files:
docs/screenshots/dashboard.png
docs/screenshots/sensor-analytics.png
docs/screenshots/failure-diagnostics.png
docs/screenshots/model-performance.png
docs/screenshots/batch-analysis.png
docs/screenshots/dataset-information.png
-->

---

## 🏗️ System Architecture

```text
                  MACHINE SENSOR INPUTS
                           |
                           v
                 DATA PREPROCESSING
                           |
                           v
                FEATURE PREPARATION
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
       CLASSIFICATION   ANOMALY       DIAGNOSTIC
          MODEL         DETECTION       MODELS
             |             |             |
             v             v             v
       Failure          Unusual       TWF / HDF
       Probability      Patterns      PWF / OSF
             |             |             |
             +-------------+-------------+
                           |
                           v
                 UNIFIED PREDICTION
                       ENGINE
                           |
                           v
                  RISK ASSESSMENT
                           |
                           v
                  STREAMLIT DASHBOARD
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          Machine       Analytics      CSV Reports
          Assessment    Dashboard      and Exports
```

---

## 🧠 Machine Learning Components

### 1. Machine Failure Classification

The primary objective is to predict whether a machine is likely to experience a failure.

Models experimented with:

- Logistic Regression
- Random Forest Classifier

The Random Forest model was selected for the main prediction pipeline.

**Threshold optimization**

The default classification threshold was 0.50. A separate validation-based optimization process selected a threshold of approximately 0.2259 to improve failure recall.

This allows the system to identify more potential failures at the cost of additional false-positive alerts.

#### Tuned Random Forest — Test Results

| Metric | Result |
|---|---:|
| Accuracy | 96.25% |
| Precision | 47.06% |
| Recall | 82.35% |
| F1 Score | 59.89% |
| ROC-AUC | 97.06% |
| PR-AUC | 76.68% |
| Decision Threshold | 0.2259 |

**Confusion Matrix**

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1,869 | 63 |
| Actual Failure | 12 | 56 |

The tuned model detects 56 of the 68 failure cases in the held-out test set.

### 2. Anomaly Detection

Isolation Forest is used to identify unusual machine sensor patterns.

Unlike the supervised classifier, this model identifies observations that differ from learned normal operating patterns.

Configuration:

- Algorithm: Isolation Forest
- Estimators: 200
- Contamination parameter: 0.034
- Training data: Normal machine records only

**Test results**

| Metric | Result |
|---|---:|
| Accuracy | 93.95% |
| Failure-class Precision | 14% |
| Failure-class Recall | 15% |
| Failure-class F1 | 14% |

Anomaly detection is treated as an independent signal, not a replacement for the primary failure classifier.

### 3. Failure Mechanism Diagnostics

Four independent Random Forest models estimate the likelihood of different failure mechanism labels.

| Mechanism | Precision | Recall | F1 Score | PR-AUC |
|---|---:|---:|---:|---:|
| TWF | 0.00 | 0.00 | 0.00 | 0.0458 |
| HDF | 0.7037 | 0.6552 | 0.6786 | 0.7812 |
| PWF | 0.8000 | 0.9231 | 0.8571 | 0.9380 |
| OSF | 0.9231 | 0.7500 | 0.8276 | 0.9039 |

These results use an initial threshold of 0.50.

**Failure mechanism definitions**

- TWF — Tool Wear Failure
- HDF — Heat Dissipation Failure
- PWF — Power Failure
- OSF — Overstrain Failure

TWF is marked experimental because its test-set performance is weak.

RNF (Random Failures) is excluded from the diagnostic classifiers because it is random by definition and is not reliably predictable from the available sensor inputs.

Diagnostic outputs are model estimates, not confirmed physical diagnoses.

---

## 📊 Dataset Information

**AI4I 2020 Predictive Maintenance Dataset**

Source: UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

| Dataset Property | Value |
|---|---:|
| Records | 10,000 |
| Original Features | 14 |
| Machine Failure Records | 339 |
| Machine Failure Rate | 3.39% |
| Missing Values | 0 |
| Duplicate Records | 0 |

### Sensor Features

| Feature | Description |
|---|---|
| Air temperature [K] | Ambient air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Rotational speed |
| Torque [Nm] | Machine torque |
| Tool wear [min] | Tool usage duration |
| Type | Machine quality type (L, M, H) |

### Target Variables

- Machine failure
- TWF
- HDF
- PWF
- OSF
- RNF

**Preprocessing approach**

- Excluded identifiers from model features.
- Encoded machine type using one-hot encoding.
- Excluded failure mechanism flags from the overall failure classifier to prevent target leakage.
- Used stratified train/test splitting.
- Maintained a separate test set for final evaluation.

Dataset licensing and attribution: The AI4I dataset is distributed under CC BY 4.0. Refer to the UCI dataset page for its attribution and license information.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Data Analysis | Matplotlib |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
predictive-maintenance-anomaly-detection/
│
├── data/
│   ├── raw/
│   │   ├── ai4i2020.csv
│   │   └── ai4i2020.zip
│   │
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── models/
│   ├── classification/
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   ├── random_forest_tuned.joblib
│   │   └── decision_threshold.json
│   │
│   ├── anomaly/
│   │   └── isolation_forest.joblib
│   │
│   └── diagnostics/
│       ├── twf_model.joblib
│       ├── hdf_model.joblib
│       ├── pwf_model.joblib
│       └── osf_model.joblib
│
├── src/
│   ├── data/
│   │   ├── eda.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── train_classifier.py
│   │   ├── tune_threshold.py
│   │   ├── validate_classifier.py
│   │   ├── analyze_errors.py
│   │   ├── train_diagnostics.py
│   │   ├── evaluate_diagnostics.py
│   │   └── analyze_diagnostic_features.py
│   │
│   ├── anomaly/
│   │   └── train_anomaly.py
│   │
│   ├── utils/
│   │   ├── risk_engine.py
│   │   └── prediction_engine.py
│   │
│   └── dashboard/
│       ├── app.py
│       └── app_backup.py
│
├── reports/
│   ├── classification_model_comparison.csv
│   ├── anomaly_detection_results.csv
│   ├── diagnostic_model_comparison.csv
│   ├── diagnostic_threshold_analysis.csv
│   ├── diagnostic_feature_importance.csv
│   ├── classifier_test_predictions.csv
│   ├── classifier_prediction_errors.csv
│   └── error_analysis_summary.csv
│
├── notebooks/
├── tests/
├── docs/
│   └── screenshots/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above documents the intended project layout. Update filenames if your local folder differs.*

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or newer (use a Python version compatible with your installed dependencies).
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/predictive-maintenance-anomaly-detection.git

cd predictive-maintenance-anomaly-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the AI4I 2020 dataset from:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Place the extracted CSV in:

```text
data/raw/ai4i2020.csv
```

### 5. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

Open the local application:

```text
http://localhost:8501
```

Pre-trained model files must also be available in their corresponding `models/` directories. If they are not included in the repository, train the models using the project's training scripts before launching the dashboard.

---

## 📥 Batch Machine Assessment

The application supports CSV uploads for multiple machine records.

Required columns:

```csv
Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min],Type
300.5,310.2,1500,45,180,M
302.0,311.0,1400,60,240,L
299.8,309.5,1600,38,90,H
```

The batch assessment processes each record through the unified prediction engine and produces downloadable predictions.

---

## ⚠️ Limitations and Responsible Use

1. The AI4I 2020 dataset is synthetic and does not represent direct measurements from an actual factory deployment.
2. The dataset is relatively small and has an imbalanced failure distribution.
3. TWF diagnostic performance is poor and should be considered experimental.
4. Anomaly detection and supervised failure prediction solve different problems and may produce different signals.
5. Failure mechanism scores have not been established as calibrated probabilities.
6. Risk categories and recommendations are preliminary application rules, not validated industrial maintenance standards.
7. The model should not be used as the sole basis for real-world safety or maintenance decisions.

The application is intended for educational, experimental and portfolio demonstration purposes.

---

## 🔮 Future Enhancements

- Real-time IoT sensor integration.
- MQTT-based sensor communication.
- FastAPI prediction service.
- Docker-based deployment.
- Cloud model hosting.
- Historical machine monitoring.
- Time-series forecasting.
- Advanced model explainability using SHAP.
- Maintenance scheduling and alert notifications.
- Model monitoring and retraining pipeline.

---

## 👨‍💻 Author

**Parag Kulkarni**

B.Tech — Artificial Intelligence and Machine Learning

- GitHub: https://github.com/kulkarniparag
- LinkedIn: https://www.linkedin.com/in/parag-kulkarni-/

---

## 📜 License and Attribution

This project is an independent academic and portfolio implementation.

The AI4I 2020 Predictive Maintenance Dataset is sourced from the UCI Machine Learning Repository and is distributed under CC BY 4.0. Please retain the dataset's attribution and comply with its license when redistributing the data.

---

**Built with Python, Machine Learning and Streamlit.**
