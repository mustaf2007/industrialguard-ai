import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import tensorflow as tf
import joblib
from pathlib import Path

st.set_page_config(page_title="IndustrialGuard AI", page_icon="🏭", layout="wide")
st.title("🏭 IndustrialGuard AI")
st.caption("Predictive maintenance research prototype | UCI AI4I 2020 benchmark")

st.warning(
    "Research demonstration only. The AI4I dataset is synthetic and this application "
    "is not validated for real industrial assets or safety-critical decisions."
)

artifact_dir = Path("artifacts")
model_path = artifact_dir / "industrialguard_mlp.keras"
scaler_path = artifact_dir / "feature_scaler.joblib"
columns_path = artifact_dir / "feature_columns.json"

if not all(p.exists() for p in [model_path, scaler_path, columns_path]):
    st.info(
        "Train the models by running IndustrialGuard_AI.ipynb first. "
        "The notebook saves the required model, scaler and feature schema in ./artifacts/."
    )
    st.stop()

model = tf.keras.models.load_model(model_path)
scaler = joblib.load(scaler_path)
feature_columns = json.loads(columns_path.read_text())

uploaded = st.file_uploader("Upload an AI4I-format CSV (or compatible sensor data)", type=["csv"])
if uploaded is None:
    st.markdown("""
    ### Expected input
    Upload a CSV containing the sensor columns used during training:
    `Type`, `Air temperature [K]`, `Process temperature [K]`,
    `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`.
    """)
    st.stop()

df = pd.read_csv(uploaded)
st.subheader("Uploaded data")
st.dataframe(df.head(20), use_container_width=True)

drop_cols = [
    c for c in ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    if c in df.columns
]
features = df.drop(columns=drop_cols, errors="ignore").copy()
features = pd.get_dummies(
    features, columns=[c for c in ["Type"] if c in features.columns], drop_first=False
)
features = features.reindex(columns=feature_columns, fill_value=0)
features = features.apply(pd.to_numeric, errors="coerce").fillna(0)

scaled = scaler.transform(features)
probabilities = model.predict(scaled, verbose=0).ravel()

out = df.copy()
out["failure_probability"] = probabilities
out["illustrative_risk"] = pd.cut(
    probabilities,
    bins=[-0.001, 0.30, 0.70, 1.0],
    labels=["Low", "Medium", "High"]
).astype(str)

c1, c2, c3 = st.columns(3)
c1.metric("Records analysed", f"{len(out):,}")
c2.metric("High illustrative risk", f"{(out['illustrative_risk'] == 'High').sum():,}")
c3.metric("Mean predicted failure probability", f"{probabilities.mean():.1%}")

st.subheader("Failure-risk distribution")
fig = px.histogram(out, x="failure_probability", nbins=30, title="Predicted failure probabilities")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Highest predicted-risk observations")
st.dataframe(
    out.sort_values("failure_probability", ascending=False).head(25),
    use_container_width=True
)
st.download_button(
    "Download predictions CSV",
    out.to_csv(index=False).encode("utf-8"),
    file_name="industrialguard_predictions.csv",
    mime="text/csv"
)
