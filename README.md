# IndustrialGuard AI

**Deep-learning predictive maintenance and equipment-health intelligence prototype.**

IndustrialGuard AI demonstrates machine-failure risk classification and unsupervised anomaly detection using the UCI AI4I 2020 Predictive Maintenance benchmark.

> **Scope and safety:** AI4I 2020 is a synthetic benchmark. This project is a portfolio and research prototype, not a validated industrial maintenance system. Do not use its outputs for safety-critical or real-world maintenance decisions without independent validation on representative plant data.

## Project results

The executed notebook used 10,000 observations, eight model input features and an 80/20 train/test split. The held-out test set contained 2,000 observations, including 68 machine-failure cases.

| MLP evaluation metric | Result |
|---|---:|
| ROC-AUC | 0.9611 |
| Average precision | 0.5716 |
| Failure-class precision | 0.27 |
| Failure-class recall | 0.87 |
| Failure-class F1-score | 0.41 |
| Overall accuracy | 0.92 |

The model ranked failure and non-failure cases well and detected a high proportion of failure cases, but its failure precision was only 0.27. False alarms remain a substantial issue. Accuracy alone is misleading because machine failures are rare (3.39% of the full dataset).

The autoencoder was trained on non-failure training observations. With a reconstruction-error threshold of approximately 0.06542, it flagged 28 of 2,000 test observations (1.4%). Anomaly flags are not equivalent to confirmed machine failures.

## Application features

The Streamlit dashboard supports:
- CSV upload with validation for raw AI4I sensor files and preprocessed model-feature files.
- MLP-based failure probability estimates and an adjustable exploratory classification threshold.
- Four selectable interface themes: Midnight, Industrial Green, Light and Ocean Blue.
- Equipment-risk overview with probability distribution and illustrative risk-band charts.
- Optional autoencoder reconstruction-error analysis, anomaly flags and threshold visualization.
- Label-aware model validation with ROC-AUC, average precision, precision, recall, F1, confusion matrix and ROC curve.
- Exploratory threshold comparison showing precision, recall, F1, false alarms and missed failures.
- Ranked high-risk observations and downloadable prediction results.
- Methodology, dataset and limitations documentation inside the application.

The risk bands are interface categories, not calibrated operational thresholds. The classification threshold control affects the binary evaluation and predicted-failure flag; it does not change the fixed illustrative risk-band definitions.

## Repository contents

- `IndustrialGuard_AI.ipynb` — reproducible model-training and evaluation notebook.
- `app.py` — Streamlit application source.
- `requirements.txt` — Python dependencies.
- `artifacts/` — trained model files and feature preprocessing assets (required for deployment).
- `IndustrialGuard_AI.html` — standalone executed notebook report.

## Required model artifacts

Place the following files in an `artifacts/` directory at the repository root:

```text
artifacts/
├── industrialguard_mlp.keras
├── feature_scaler.joblib
├── feature_columns.json
└── industrialguard_autoencoder.keras   # optional for anomaly detection
```

The first three files are required for the dashboard. The autoencoder file enables the anomaly-detection section. `test_predictions.csv` is a supporting research output and is not required by the app.

## Export artifacts from Google Colab

After successfully running the notebook, package the files from the notebook's `artifacts/` directory:

```python
from pathlib import Path
import zipfile
from google.colab import files

artifact_dir = Path("/content/artifacts")
required = [
    "industrialguard_mlp.keras",
    "feature_scaler.joblib",
    "feature_columns.json",
    "industrialguard_autoencoder.keras",
]
missing = [name for name in required if not (artifact_dir / name).exists()]
if missing:
    raise FileNotFoundError(f"Missing model artifacts: {missing}")

with zipfile.ZipFile("/content/industrialguard_artifacts.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in required:
        z.write(artifact_dir / name, arcname=f"artifacts/{name}")

files.download("/content/industrialguard_artifacts.zip")
```

The trained artifacts are already stored in the repository's `artifacts/` directory. Keep filenames unchanged when replacing or retraining models. The repository's `.gitignore` is configured to allow the model artifacts while excluding raw data and credentials.

## Deploy on Streamlit Community Cloud

1. Ensure `app.py`, `requirements.txt`, and the required `artifacts/` files are committed to the `main` branch.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
3. Create an app from repository `mustaf2007/industrialguard-ai`, branch `main`, main file `app.py`.
4. Deploy and wait for dependency installation and startup.
5. Upload a CSV containing the six sensor fields below and verify predictions.

If deployment fails, inspect the app logs for dependency or model-loading errors.

## Expected CSV columns

- `Type` (L, M, or H)
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

Additional columns are accepted; known identifiers, target labels and failure-mode columns are excluded from model inputs.

## Methodology

- MLP binary classifier for supervised machine-failure prediction.
- Autoencoder trained on non-failure examples for anomaly detection.
- Eight input features after one-hot encoding machine type.
- Identifier fields and failure-mode outcome columns (TWF, HDF, PWF, OSF, RNF) are excluded from predictors to reduce target leakage.
- Evaluation includes ROC-AUC, average precision, classification metrics, confusion matrix and ROC curve.

## Limitations and next steps

- Failure labels are highly imbalanced; thresholds should reflect the operational costs of false alarms and missed failures.
- Failure precision (0.27) indicates substantial false-positive risk at the evaluated threshold.
- The autoencoder's 99th-percentile threshold is a baseline, not a calibrated operational threshold.
- The project does not estimate Remaining Useful Life (RUL).
- The benchmark is synthetic and does not establish performance on Saudi industrial assets.
- Before operational use, validate with representative, time-ordered plant data and maintenance records; assess calibration, drift and the costs of false positives and false negatives.

## Local development

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Dataset

UCI Machine Learning Repository: [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

## License

Add a license file before presenting this repository as open source. Review the dataset page for the dataset's own terms.
