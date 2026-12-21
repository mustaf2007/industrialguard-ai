import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="IndustrialGuard AI | Equipment Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Theme system
# ---------------------------------------------------------------------
THEMES = {
    "Midnight": {
        "page": "#07111f", "surface": "#101e30", "surface2": "#14263b",
        "text": "#e8f0fa", "muted": "#9db0c7", "accent": "#35d39a",
        "accent2": "#42a5f5", "border": "#243a52", "plot": "plotly_dark",
    },
    "Industrial Green": {
        "page": "#071a16", "surface": "#102820", "surface2": "#17372b",
        "text": "#e8f5ed", "muted": "#a8c4b2", "accent": "#39d98a",
        "accent2": "#7bc8a4", "border": "#28513d", "plot": "plotly_dark",
    },
    "Light": {
        "page": "#f4f7fb", "surface": "#ffffff", "surface2": "#edf2f8",
        "text": "#172334", "muted": "#617187", "accent": "#16845b",
        "accent2": "#2878c7", "border": "#dce4ee", "plot": "plotly_white",
    },
    "Ocean Blue": {
        "page": "#071827", "surface": "#10283c", "surface2": "#17364e",
        "text": "#e9f4fc", "muted": "#a8c1d4", "accent": "#35c6b5",
        "accent2": "#55a9f5", "border": "#28506a", "plot": "plotly_dark",
    },
}
with st.sidebar:
    st.markdown("## 🏭 IndustrialGuard AI")
    st.caption("Equipment health intelligence")
    theme_name = st.selectbox("Interface theme", list(THEMES), index=0)
theme = THEMES[theme_name]

st.markdown(
    f"""
    <style>
    :root {{ color-scheme: {'light' if theme_name == 'Light' else 'dark'}; }}
    .stApp {{ background: {theme['page']}; color: {theme['text']}; }}
    [data-testid="stSidebar"] {{ background: {theme['surface']}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stMetric"] {{
        background: {theme['surface']}; border: 1px solid {theme['border']};
        padding: 16px 18px; border-radius: 14px;
    }}
    [data-testid="stMetricLabel"] p {{ color: {theme['muted']} !important; }}
    [data-testid="stMetricValue"] {{ color: {theme['text']} !important; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: {theme['border']} !important; border-radius: 14px;
    }}
    .hero {{
        background: linear-gradient(115deg, {theme['surface']} 0%, {theme['surface2']} 100%);
        border: 1px solid {theme['border']}; border-radius: 20px;
        padding: 28px 30px; margin: 8px 0 20px 0;
    }}
    .hero h1 {{ color: {theme['text']}; font-size: 2.25rem; margin: 0 0 6px 0; }}
    .hero p {{ color: {theme['muted']}; margin: 0; font-size: 1.02rem; }}
    .eyebrow {{ color: {theme['accent']} !important; text-transform: uppercase;
        letter-spacing: .13em; font-size: .75rem !important; font-weight: 700; }}
    .section-note {{ color: {theme['muted']}; font-size: .9rem; }}
    .stButton button, .stDownloadButton button {{
        border-radius: 10px; border: 1px solid {theme['accent']};
    }}
    h2, h3 {{ color: {theme['text']} !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------
REPOSITORY_DIR = Path(__file__).parent
ARTIFACT_DIR = REPOSITORY_DIR / "artifacts"


def artifact_path(filename):
    nested = ARTIFACT_DIR / filename
    root_level = REPOSITORY_DIR / filename
    return nested if nested.exists() else root_level


MODEL_PATH = artifact_path("industrialguard_mlp.keras")
SCALER_PATH = artifact_path("feature_scaler.joblib")
COLUMNS_PATH = artifact_path("feature_columns.json")
AUTOENCODER_PATH = artifact_path("industrialguard_autoencoder.keras")
ANOMALY_THRESHOLD = 0.0654196651

RAW_COLUMNS = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
DROP_COLUMNS = [
    "UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF",
]

with st.sidebar:
    st.divider()
    st.markdown("### Model configuration")
    st.markdown("**Benchmark** · UCI AI4I 2020")
    st.markdown("**Classifier** · TensorFlow / Keras MLP")
    st.markdown("**Anomaly detector** · Autoencoder")
    st.caption("Risk bands are illustrative and are not validated maintenance thresholds.")

missing_artifacts = [
    path.name for path in [MODEL_PATH, SCALER_PATH, COLUMNS_PATH] if not path.exists()
]
if missing_artifacts:
    st.error("Required model artifacts are missing: " + ", ".join(missing_artifacts))
    st.info("Place the trained artifacts in the repository's artifacts/ folder.")
    st.stop()


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)
    columns = json.loads(COLUMNS_PATH.read_text(encoding="utf-8"))
    detector = (
        tf.keras.models.load_model(AUTOENCODER_PATH, compile=False)
        if AUTOENCODER_PATH.exists() else None
    )
    return model, scaler, columns, detector


try:
    model, scaler, feature_columns, autoencoder = load_assets()
except Exception as exc:
    st.error(f"Model assets could not be loaded: {exc}")
    st.exception(exc)
    st.stop()

# ---------------------------------------------------------------------
# Header and upload
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <p class="eyebrow">Predictive maintenance · Industrial AI</p>
      <h1>IndustrialGuard AI</h1>
      <p>Deep-learning predictive maintenance and equipment-health intelligence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Research prototype only. The UCI AI4I 2020 benchmark is synthetic. "
    "This model has not been validated on real industrial assets and must not "
    "be used for safety-critical or maintenance decisions."
)

with st.container(border=True):
    st.markdown("### Upload equipment data")
    st.caption(
        "Upload either the original AI4I sensor CSV or a preprocessed CSV containing "
        "the eight model input features. A labelled test file can also show evaluation metrics."
    )
    uploaded = st.file_uploader("Choose CSV file", type=["csv"], label_visibility="collapsed")
    threshold = st.slider(
        "Failure classification threshold",
        min_value=0.05, max_value=0.95, value=0.50, step=0.05,
        help="A lower threshold generally increases failure recall and false alarms. "
             "This is an exploratory setting, not an operational recommendation.",
    )

if uploaded is None:
    st.info("Upload a CSV to begin equipment-health analysis.")
    with st.expander("Accepted input formats"):
        st.markdown("**Raw AI4I sensor columns**")
        st.code("\n".join(RAW_COLUMNS))
        st.markdown("**Preprocessed model columns**")
        st.code("\n".join(feature_columns))
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Unable to read the uploaded CSV: {exc}")
    st.stop()

if df.empty:
    st.error("The uploaded CSV contains no data rows.")
    st.stop()

# Accept raw or preprocessed feature schemas.
if all(column in df.columns for column in feature_columns):
    features = df[feature_columns].copy()
else:
    aliases = {
        "Air temperature": "Air temperature [K]",
        "Process temperature": "Process temperature [K]",
        "Rotational speed": "Rotational speed [rpm]",
        "Torque": "Torque [Nm]",
        "Tool wear": "Tool wear [min]",
    }
    normalized = df.rename(
        columns={key: value for key, value in aliases.items() if key in df.columns}
    ).copy()
    missing = [column for column in RAW_COLUMNS if column not in normalized.columns]
    if missing:
        st.error(
            "CSV schema not recognized. Provide all six raw sensor columns or all "
            "eight preprocessed model features. Missing raw columns: " + ", ".join(missing)
        )
        st.stop()
    if not normalized["Type"].astype(str).isin(["L", "M", "H"]).all():
        st.error("The Type column must contain only L, M, or H.")
        st.stop()
    features = normalized.drop(
        columns=[column for column in DROP_COLUMNS if column in normalized.columns],
        errors="ignore",
    ).copy()
    features = pd.get_dummies(features, columns=["Type"], drop_first=False)
    features = features.reindex(columns=feature_columns, fill_value=0)

features = features.apply(pd.to_numeric, errors="coerce")
if features.isna().any().any():
    bad_columns = features.columns[features.isna().any()].tolist()
    st.error("Missing or non-numeric values in: " + ", ".join(bad_columns))
    st.stop()

try:
    scaled = scaler.transform(features)
    probabilities = model.predict(scaled, verbose=0).reshape(-1)
except Exception as exc:
    st.error(f"Prediction failed. Check the uploaded feature schema. Details: {exc}")
    st.stop()

out = df.copy()
out["failure_probability"] = probabilities
out["predicted_failure_at_threshold"] = (probabilities >= threshold).astype(int)
out["illustrative_risk_band"] = pd.cut(
    probabilities,
    bins=[-0.001, 0.30, 0.70, 1.001],
    labels=["Low", "Medium", "High"],
).astype(str)

# ---------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------
st.markdown("## Equipment health overview")
st.caption(f"Analysis of {len(out):,} uploaded records · Classification threshold: {threshold:.2f}")

risk_counts = (
    out["illustrative_risk_band"].value_counts()
    .reindex(["Low", "Medium", "High"], fill_value=0)
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Records analysed", f"{len(out):,}")
k2.metric("High illustrative risk", f"{int(risk_counts['High']):,}")
k3.metric("Medium illustrative risk", f"{int(risk_counts['Medium']):,}")
k4.metric("Mean failure probability", f"{probabilities.mean():.1%}")

tab_overview, tab_validation, tab_records, tab_method = st.tabs(
    ["Overview", "Model validation", "Records & export", "Methodology"]
)

plot_template = theme["plot"]
with tab_overview:
    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            out, x="failure_probability", nbins=35,
            title="Predicted failure probability distribution",
            color_discrete_sequence=[theme["accent2"]], template=plot_template,
        )
        fig.update_layout(margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        risk_df = risk_counts.rename_axis("Risk band").reset_index(name="Records")
        fig = px.bar(
            risk_df, x="Risk band", y="Records", title="Illustrative risk distribution",
            color="Risk band", color_discrete_map={
                "Low": theme["accent"], "Medium": "#e6ad4b", "High": "#e06464"
            }, template=plot_template,
        )
        fig.update_layout(margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("### Anomaly detection")
    if autoencoder is not None:
        try:
            reconstruction = autoencoder.predict(scaled, verbose=0)
            anomaly_scores = np.mean(np.square(scaled - reconstruction), axis=1)
            out["anomaly_score"] = anomaly_scores
            out["anomaly_flag"] = (anomaly_scores > ANOMALY_THRESHOLD).astype(int)
            a1, a2, a3 = st.columns(3)
            a1.metric("Anomalies flagged", f"{int(out['anomaly_flag'].sum()):,}")
            a2.metric("Share flagged", f"{out['anomaly_flag'].mean():.1%}")
            a3.metric("Reconstruction threshold", f"{ANOMALY_THRESHOLD:.5f}")
            anomaly_fig = px.histogram(
                out, x="anomaly_score", nbins=35, title="Autoencoder reconstruction-error distribution",
                color_discrete_sequence=[theme["accent"]], template=plot_template,
            )
            anomaly_fig.add_vline(
                x=ANOMALY_THRESHOLD, line_dash="dash", line_color="#e6ad4b",
                annotation_text="Anomaly threshold",
            )
            anomaly_fig.update_layout(margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(anomaly_fig, width="stretch")
            st.caption(
                "Anomaly flags identify unusual sensor patterns. They are not confirmed "
                "machine failures and should be investigated independently."
            )
        except Exception as exc:
            st.warning(f"Autoencoder analysis was skipped: {exc}")
    else:
        st.info("The optional autoencoder artifact is unavailable; classification remains active.")

with tab_validation:
    label_column = next(
        (column for column in ["actual_failure", "Machine failure", "machine_failure"]
         if column in df.columns),
        None,
    )
    if label_column is None:
        st.info(
            "No ground-truth failure column was found. Upload a labelled test dataset "
            "containing actual_failure or Machine failure to calculate validation metrics."
        )
    else:
        from sklearn.metrics import (
            accuracy_score, average_precision_score, classification_report,
            confusion_matrix, f1_score, precision_score, recall_score,
            roc_auc_score, roc_curve,
        )
        labels = pd.to_numeric(df[label_column], errors="coerce")
        valid = labels.notna() & labels.isin([0, 1])
        y_true = labels[valid].astype(int).to_numpy()
        y_score = probabilities[valid.to_numpy()]
        if len(y_true) == 0 or len(np.unique(y_true)) != 2:
            st.warning("Both failure classes (0 and 1) are required for full evaluation.")
        else:
            y_pred = (y_score >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            st.caption(
                f"Evaluation on {len(y_true):,} labelled records. The selected threshold "
                f"is {threshold:.2f}; metrics are specific to this benchmark sample."
            )
            v1, v2, v3, v4, v5 = st.columns(5)
            v1.metric("ROC-AUC", f"{roc_auc_score(y_true, y_score):.3f}")
            v2.metric("Average precision", f"{average_precision_score(y_true, y_score):.3f}")
            v3.metric("Failure precision", f"{precision_score(y_true, y_pred, zero_division=0):.1%}")
            v4.metric("Failure recall", f"{recall_score(y_true, y_pred, zero_division=0):.1%}")
            v5.metric("Failure F1", f"{f1_score(y_true, y_pred, zero_division=0):.3f}")

            cm = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=["Actual: no failure", "Actual: failure"],
                columns=["Predicted: no failure", "Predicted: failure"],
            )
            col_a, col_b = st.columns(2)
            with col_a:
                cm_fig = px.imshow(
                    cm, text_auto=True, aspect="auto", title="Confusion matrix",
                    color_continuous_scale="Greens", template=plot_template,
                )
                cm_fig.update_layout(margin=dict(l=10, r=10, t=55, b=10))
                st.plotly_chart(cm_fig, width="stretch")
            with col_b:
                fpr, tpr, _ = roc_curve(y_true, y_score)
                roc_fig = go.Figure()
                roc_fig.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode="lines", name="MLP ROC",
                    line=dict(color=theme["accent2"], width=3),
                ))
                roc_fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                    line=dict(dash="dash", color=theme["muted"]),
                ))
                roc_fig.update_layout(
                    title="ROC curve", xaxis_title="False positive rate",
                    yaxis_title="True positive rate", template=plot_template,
                    margin=dict(l=10, r=10, t=55, b=10),
                )
                st.plotly_chart(roc_fig, width="stretch")

            st.markdown("### Operational error profile")
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("True positives", f"{tp:,}")
            e2.metric("False alarms", f"{fp:,}")
            e3.metric("Missed failures", f"{fn:,}")
            e4.metric("True negatives", f"{tn:,}")
            with st.expander("Detailed classification report"):
                report = classification_report(
                    y_true, y_pred, labels=[0, 1],
                    target_names=["No failure", "Failure"],
                    output_dict=True, zero_division=0,
                )
                st.dataframe(pd.DataFrame(report).T.round(3), width="stretch")

            st.markdown("### Threshold comparison")
            threshold_rows = []
            for candidate in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
                candidate_pred = (y_score >= candidate).astype(int)
                tn_c, fp_c, fn_c, tp_c = confusion_matrix(
                    y_true, candidate_pred, labels=[0, 1]
                ).ravel()
                threshold_rows.append({
                    "Threshold": candidate,
                    "Precision": precision_score(y_true, candidate_pred, zero_division=0),
                    "Recall": recall_score(y_true, candidate_pred, zero_division=0),
                    "F1": f1_score(y_true, candidate_pred, zero_division=0),
                    "False alarms": fp_c,
                    "Missed failures": fn_c,
                })
            threshold_df = pd.DataFrame(threshold_rows)
            st.dataframe(
                threshold_df.style.format({
                    "Threshold": "{:.2f}", "Precision": "{:.1%}",
                    "Recall": "{:.1%}", "F1": "{:.3f}",
                }),
                width="stretch", hide_index=True,
            )
            st.caption(
                "Threshold comparison is exploratory. Selecting an operating threshold "
                "requires real-world cost, reliability and maintenance validation."
            )

with tab_records:
    st.markdown("### Highest predicted-risk observations")
    st.dataframe(
        out.sort_values("failure_probability", ascending=False).head(100),
        width="stretch", hide_index=True,
    )
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download prediction results (CSV)",
        data=csv_bytes,
        file_name="industrialguard_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption("The exported file includes model scores, illustrative risk bands and anomaly outputs when available.")

with tab_method:
    st.markdown("### How the system works")
    st.markdown(
        """
        1. **Input validation:** accepts raw AI4I sensor records or the model's
           preprocessed feature schema.
        2. **Failure-risk classification:** a trained Keras multilayer perceptron
           estimates a failure probability from machine type and sensor variables.
        3. **Anomaly detection:** an autoencoder reconstruction-error score highlights
           unusual sensor patterns.
        4. **Evaluation:** when ground-truth labels are present, the app calculates
           classification metrics and error counts at the selected threshold.
        """
    )
    st.markdown("### Dataset and limitations")
    st.markdown(
        """
        - **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset.
        - **Data type:** synthetic benchmark data; not a representative sample of a
          specific factory or Saudi industrial fleet.
        - **Risk bands:** Low below 30%, Medium from 30% to 70%, High above 70%;
          these are illustrative display categories, not calibrated maintenance limits.
        - **Anomaly detection:** unusual patterns do not necessarily indicate failure.
        - **Scope:** this prototype does not estimate Remaining Useful Life (RUL).
        - **Deployment status:** portfolio demonstration only; not certified or
          validated for safety-critical, production or maintenance decisions.
        """
    )
    st.markdown("### Model input features")
    st.code("\n".join(feature_columns))
    st.markdown(
        "[Dataset documentation](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) "
        " · [GitHub repository](https://github.com/mustaf2007/industrialguard-ai)"
    )

st.divider()
st.caption(
    "IndustrialGuard AI · Research and portfolio prototype · "
    "Use real operational data and domain-expert validation before any industrial deployment."
)
