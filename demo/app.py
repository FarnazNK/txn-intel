"""Local interactive exploration of generated holdout predictions."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, confusion_matrix

st.set_page_config(page_title="TxnIntel Research Lab", layout="wide")
st.title("TxnIntel · Anomaly research lab")
st.caption("Synthetic temporal holdout; not a fraud prevention product.")
root = Path("reports/anomaly")
if not (root/"metrics.json").exists() or not (root/"predictions.csv").exists():
    st.info("Generate the experiment first: python -m scripts.evaluate_anomaly")
    st.stop()
report = json.loads((root/"metrics.json").read_text())
df = pd.read_csv(root/"predictions.csv")
st.dataframe(pd.DataFrame(report["models"]).T)
model = st.selectbox("Model", list(report["models"]))
threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
y, pred = df.label, df[model] >= threshold
a,b,c = st.columns(3)
a.metric("Precision", f"{precision_score(y,pred,zero_division=0):.3f}")
b.metric("Recall", f"{recall_score(y,pred,zero_division=0):.3f}")
c.metric("Flagged transactions", int(pred.sum()))
st.dataframe(pd.DataFrame(confusion_matrix(y,pred,labels=[0,1]),
    index=["Actual normal","Actual anomaly"], columns=["Predicted normal","Predicted anomaly"]))
for name in ("precision_recall","calibration"):
    st.image(str(root/(name+".png")))
st.warning("Exploratory threshold slider uses the holdout. Choose deployment thresholds on a separate validation set.")
