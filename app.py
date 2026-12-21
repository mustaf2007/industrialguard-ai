import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf\n

st.set_page_config(page_title="IndustrialGuard AI", page_icon="🏭", layout="wide")
REPOSITORY_DIR = Path(__file__).parent
ARTIFACT_DIR = REPOSITORY_DIR / "artifacts"
# Support legacy root-level artifacts while the repository transitions to artifacts/.
def artifact_path(filename):
    nested = ARTIFACT_DIR / filename
    root_level = REPOSITORY_DIR / filename
    return nested if nested.exists() else root_level

MODEL_PATH = artifact_path("industrialguard_mlp.keras")
SCALER_PATH = artifact_path("feature_scaler.joblib")
COLUMNS_PATH = artifact_path("feature_columns.json")
AUTOENCODER_PATH = artifact_path("industrialguard_autoencoder.keras")
ANOMALY_THRESHOLD = 0.0654196651

REQUIRED_COLUMNS = ["Type", "Air temperature [K]", "Process temperature [K]",
                    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
DROP_COLUMNS = ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]

st.title("🏭 IndustrialGuard AI")
st.caption("Deep-learning predictive maintenance and equipment-health intelligence")
st.warning(
    "Research prototype only. The UCI AI4I 2020 benchmark is synthetic. "
    "Predictions are not validated for real assets and must not guide safety-critical decisions."
)

missing_artifacts = [p.name for p in [MODEL_PATH, SCALER_PATH, COLUMNS_PATH] if not p.exists()]
if missing_artifacts:
    st.error("Required model artifacts are missing: " + ", ".join(missing_artifacts))
    st.markdown("Add the trained files to the repository's artifacts/ directory, then restart the app.")
    st.stop()

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)
    columns = json.loads(COLUMNS_PATH.read_text(encoding="utf-8"))
    autoencoder = tf.keras.models.load_model(AUTOENCODER_PATH, compile=False) if AUTOENCODER_PATH.exists() else None
    return model, scaler, columns, autoencoder

try:
    model, scaler, feature_columns, autoencoder = load_assets()
except Exception as exc:
    st.error(f"Could not load model assets: {exc}")
    st.stop()

with st.sidebar:
    st.header("Project information")
    st.markdown("**Benchmark:** UCI AI4I 2020")
    st.markdown("**Classifier:** Keras MLP")
    st.markdown("**Optional detector:** Autoencoder")
    st.markdown("---")
    st.caption("Illustrative risk bands: Low <30%, Medium 30–70%, High >70%.")

uploaded = st.file_uploader("Upload an AI4I-format CSV", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV containing the six sensor columns to run equipment-health analysis.")
    st.markdown("**Required columns**")
    st.code("\n".join(REQUIRED_COLUMNS))
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Unable to read the CSV: {exc}")
    st.stop()

if df.empty:
    st.error("The uploaded CSV contains no data rows.")
    st.stop()

# Accept either the original AI4I sensor schema or the project's exported
# preprocessed test_predictions.csv schema.
if all(c in df.columns for c in feature_columns):
    # Already one-hot encoded and named exactly as the training features.
    features = df[feature_columns].copy()
else:
    # Normalize common AI4I column names (with or without units).
    aliases = {
        "Air temperature": "Air temperature [K]",
        "Process temperature": "Process temperature [K]",
        "Rotational speed": "Rotational speed [rpm]",
        "Torque": "Torque [Nm]",
        "Tool wear": "Tool wear [min]",
    }
    normalized = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns}).copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in normalized.columns]
    if missing:
        st.error("The uploaded CSV must contain either the six raw sensor columns or all eight model feature columns. Missing: " + ", ".join(missing))
        st.info("Tip: The repository's test_predictions.csv already contains the eight model feature columns and is supported.")
        st.stop()
    if not normalized["Type"].astype(str).isin(["L", "M", "H"]).all():
        st.error("The Type column must contain only L, M, or H.")
        st.stop()
    features = normalized.drop(columns=[c for c in DROP_COLUMNS if c in normalized.columns], errors="ignore").copy()
    features = pd.get_dummies(features, columns=["Type"], drop_first=False)
    features = features.reindex(columns=feature_columns, fill_value=0)

features = features.apply(pd.to_numeric, errors="coerce")
if features.isna().any().any():
    bad_cols = features.columns[features.isna().any()].tolist()
    st.error("Missing or non-numeric sensor values found in: " + ", ".join(bad_cols))
    st.stop()

try:
    scaled = scaler.transform(features)
    probabilities = model.predict(scaled, verbose=0).reshape(-1)
except Exception as exc:
    st.error(f"Prediction failed. Check that the CSV matches the training schema. Details: {exc}")
    st.stop()

out = df.copy()
out["failure_probability"] = probabilities
out["illustrative_risk"] = pd.cut(
    probabilities, bins=[-0.001, 0.30, 0.70, 1.0],
    labels=["Low", "Medium", "High"]
).astype(str)

st.subheader("Equipment risk overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records analysed", f"{len(out):,}")
c2.metric("High illustrative risk", f"{(out['illustrative_risk'] == 'High').sum():,}")
c3.metric("Medium illustrative risk", f"{(out['illustrative_risk'] == 'Medium').sum():,}")
c4.metric("Mean failure probability", f"{probabilities.mean():.1%}")

left, right = st.columns(2)
with left:
    st.plotly_chart(px.histogram(out, x="failure_probability", nbins=30,
                     title="Predicted failure probability distribution"), use_container_width=True)
with right:
    risk_counts = out["illustrative_risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    risk_df = risk_counts.rename_axis("Risk band").reset_index(name="Records")
    st.plotly_chart(px.bar(risk_df, x="Risk band", y="Records",
                     title="Illustrative risk-band counts"), use_container_width=True)

if autoencoder is not None:
    try:
        reconstruction = autoencoder.predict(scaled, verbose=0)
        anomaly_scores = np.mean(np.square(scaled - reconstruction), axis=1)
        out["anomaly_score"] = anomaly_scores
        out["anomaly_flag"] = anomaly_scores > ANOMALY_THRESHOLD
        st.subheader("Anomaly detection")
        a1, a2 = st.columns(2)
        a1.metric("Anomalies flagged", f"{int(out['anomaly_flag'].sum()):,}")
        a2.metric("Anomaly threshold", f"{ANOMALY_THRESHOLD:.5f}")
        st.caption("Anomaly flags identify unusual sensor patterns, not confirmed machine failures.")
        st.plotly_chart(px.histogram(out, x="anomaly_score", nbins=30,
                         title="Reconstruction-error distribution"), use_container_width=True)
    except Exception as exc:
        st.warning(f"Autoencoder analysis was skipped because it failed: {exc}")
else:
    st.info("Optional autoencoder artifact not found. Failure-risk classification remains available.")

# Show supervised evaluation only when the uploaded file includes ground-truth labels.
label_col = next((c for c in ["actual_failure", "Machine failure", "machine_failure"] if c in df.columns), None)
if label_col is not None:
    from sklearn.metrics import (
        average_precision_score, classification_report, confusion_matrix,
        precision_recall_curve, roc_auc_score, roc_curve
    )

    labels = pd.to_numeric(df[label_col], errors="coerce")
    valid = labels.notna() & labels.isin([0, 1])
    y_true = labels[valid].astype(int).to_numpy()
    y_score = probabilities[valid.to_numpy()]
    if len(y_true) and len(np.unique(y_true)) == 2:
        y_pred = (y_score >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        st.subheader("Model performance & validation")
        st.caption(
            f"Evaluation uses {len(y_true):,} rows with observed binary labels and a "
            "0.50 classification threshold. Metrics describe this labelled dataset, "
            "not guaranteed performance on new industrial assets."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ROC-AUC", f"{roc_auc_score(y_true, y_score):.3f}")
        m2.metric("Average precision", f"{average_precision_score(y_true, y_score):.3f}")
        m3.metric("Failure precision", f"{tp / (tp + fp):.1%}" if tp + fp else "N/A")
        m4.metric("Failure recall", f"{tp / (tp + fn):.1%}" if tp + fn else "N/A")

        e1, e2 = st.columns(2)
        with e1:
            cm = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=["Actual: no failure", "Actual: failure"],
                columns=["Predicted: no failure", "Predicted: failure"]
            )
            st.plotly_chart(px.imshow(
                cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                title="Confusion matrix (threshold = 0.50)"
            ), use_container_width=True)
        with e2:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_df = pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr})
            st.plotly_chart(px.line(
                roc_df, x="False positive rate", y="True positive rate",
                title="ROC curve"
            ), use_container_width=True)

        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_df = pd.DataFrame({"Recall": recall, "Precision": precision})
        st.plotly_chart(px.line(
            pr_df, x="Recall", y="Precision", title="Precision–recall curve"
        ), use_container_width=True)

        st.markdown("**Operational error profile at the 0.50 threshold**")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("True positives", f"{tp:,}")
        q2.metric("False alarms", f"{fp:,}")
        q3.metric("Missed failures", f"{fn:,}")
        q4.metric("True negatives", f"{tn:,}")
        with st.expander("Detailed classification report"):
            report = classification_report(
                y_true, y_pred, labels=[0, 1],
                target_names=["No failure", "Failure"], output_dict=True,
                zero_division=0
            )
            st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
    else:
        st.info("Ground-truth labels were found, but both classes (0 and 1) are required for ROC-AUC and precision–recall evaluation.")

st.subheader("Highest predicted-risk observations")
st.dataframe(out.sort_values("failure_probability", ascending=False).head(50),
             use_container_width=True, hide_index=True)
st.download_button("Download prediction results", out.to_csv(index=False).encode("utf-8"),
                   file_name="industrialguard_predictions.csv", mime="text/csv")

with st.expander("Methodology and limitations"):
    st.markdown(
        "- MLP estimates machine-failure probability from sensor inputs and machine type.\n"
        "- Autoencoder flags unusual sensor patterns using reconstruction error.\n"
        "- Risk bands are illustrative, not calibrated maintenance thresholds.\n"
        "- Synthetic benchmark results require validation on representative industrial data.\n"
        "- This prototype does not estimate Remaining Useful Life (RUL)."
    )
