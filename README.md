# IndustrialGuard AI

Deep-learning predictive maintenance research prototype using the UCI AI4I 2020 Predictive Maintenance dataset.

## What it demonstrates
- MLP-based machine-failure classification
- Autoencoder-based anomaly detection
- Imbalance-aware model evaluation
- Streamlit equipment-risk dashboard

## Quick start: Google Colab
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `IndustrialGuard_AI.ipynb`.
3. Run cells from top to bottom.
4. The notebook fetches dataset 601 from the UCI Machine Learning Repository.
5. Models and predictions are saved in `artifacts/`.

## Local setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook IndustrialGuard_AI.ipynb
```

To launch the dashboard after training:
```bash
streamlit run app.py
```

## Dataset
[UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The dataset is synthetic. It is useful for prototyping but is not evidence of performance on Saudi industrial assets.

## Methodology
The notebook excludes the identifier fields and failure-mode outcome columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from predictors to reduce target leakage. It trains an MLP classifier and an autoencoder that learns from non-failure training observations.

## Limitations
- Failure labels are highly imbalanced; accuracy alone is insufficient.
- The autoencoder threshold is a baseline percentile of normal-training reconstruction errors.
- The experiment does not estimate Remaining Useful Life (RUL).
- Results must be validated on real plant data before operational use.
- This is a research demonstration, not a safety-critical maintenance system.
