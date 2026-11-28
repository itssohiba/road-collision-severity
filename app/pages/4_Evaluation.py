"""Evaluation: compare the tuned models and explore the decision threshold on the 2025 test set."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from src.app_utils import load_metrics, load_predictions, models_ready, need_models_notice  # noqa: E402

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
st.title("Model evaluation")
st.info("Models were tuned with 5-fold cross-validation on 2024, compared on a 2024 validation split, and the "
        "final model was tested once on 2025.")
if not models_ready():
    need_models_notice()
    st.stop()

m = load_metrics()
names = m["names"]
final, runner = m["final_model"], m["runner_up"]

st.subheader("1. Validation comparison (2024 hold-out, each model at its G-mean-optimal threshold)")
cols = ["Threshold", "Accuracy", "TPR (recall)", "TNR (specificity)", "Precision", "F1", "F2", "G-mean",
        "ROC-AUC", "PR-AUC", "Brier"]
val = pd.DataFrame(m["validation"]).T[cols]
st.dataframe(val.style.format("{:.3f}").highlight_max(subset=["PR-AUC", "ROC-AUC", "G-mean", "F2"], color="#D5F5E3"),
             width="stretch")
st.caption("The Dummy model's accuracy shows why accuracy is misleading here: it never predicts a severe collision.")

with st.expander("Tuning summary and best hyperparameters"):
    st.dataframe(pd.DataFrame(m["cv_summary"]).T.style.format("{:.4f}"), width="stretch")
    st.json(m["best_params"])
with st.expander("Imbalance strategies (logistic regression, 5-fold CV, threshold 0.5)"):
    st.dataframe(pd.DataFrame(m["imbalance"]).T.style.format("{:.3f}"), width="stretch")

val_pred = load_predictions("val")
fig_roc, fig_pr = go.Figure(), go.Figure()
for key in [k for k in names if k != "dummy" and k in val_pred]:
    fpr, tpr, _ = roc_curve(val_pred.y_true, val_pred[key])
    prec, rec, _ = precision_recall_curve(val_pred.y_true, val_pred[key])
    fig_roc.add_scatter(x=fpr, y=tpr, name=f"{names[key]} ({roc_auc_score(val_pred.y_true, val_pred[key]):.3f})")
    fig_pr.add_scatter(x=rec, y=prec, name=f"{names[key]} ({average_precision_score(val_pred.y_true, val_pred[key]):.3f})")
fig_roc.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(dash="dash", color="black"))
fig_pr.add_hline(y=val_pred.y_true.mean(), line_dash="dash", annotation_text="baseline")
fig_roc.update_layout(title="ROC curves (validation)", xaxis_title="False positive rate", yaxis_title="True positive rate")
fig_pr.update_layout(title="Precision–recall curves (validation)", xaxis_title="Recall", yaxis_title="Precision")
c1, c2 = st.columns(2)
c1.plotly_chart(fig_roc, width="stretch")
c2.plotly_chart(fig_pr, width="stretch")

st.subheader(f"2. Final model on the 2025 test set: {names[final]}")
ci = pd.DataFrame(m["test_ci"]).T
st.dataframe(ci.style.format("{:.4f}"), width="stretch")
st.caption("95% bootstrap confidence intervals (1,000 resamples).")

test_pred = load_predictions("test")
threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(m["thresholds"][final], 2)), 0.01,
                      help="The default is the G-mean-optimal threshold chosen on the validation set.")
y, p = test_pred.y_true.to_numpy(), test_pred["final"].to_numpy()
pred = (p >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Flagged as severe", f"{pred.mean():.1%}")
k2.metric("Recall: severe caught", f"{tp / (tp + fn):.1%}")
k3.metric("Precision: flags that were severe", f"{tp / max(tp + fp, 1):.1%}")
k4.metric("Specificity", f"{tn / (tn + fp):.1%}")
left, right = st.columns(2)
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual slight", "Actual KSI"], columns=["Predicted slight", "Predicted KSI"])
left.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues", title="Confusion matrix (test 2025)"),
                  width="stretch")
grid = np.linspace(0.05, 0.95, 91)
curve = pd.DataFrame({"threshold": grid,
                      "Recall": [((p >= t) & (y == 1)).sum() / (y == 1).sum() for t in grid],
                      "Precision": [((p >= t) & (y == 1)).sum() / max((p >= t).sum(), 1) for t in grid]})
fig = px.line(curve, x="threshold", y=["Recall", "Precision"], title="Recall and precision by threshold (test 2025)")
fig.add_vline(x=threshold, line_dash="dash")
right.plotly_chart(fig, width="stretch")

st.subheader("3. What drives the prediction")
imp = pd.Series(m["permutation_importance"]).sort_values()
st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "Drop in PR-AUC when shuffled", "index": ""},
                       title=f"Permutation importance — {names[final]} (validation)"), width="stretch")
st.caption(f"Ablation: validation PR-AUC {m['ablation']['With dyn_ features']:.3f} with crash-dynamics features vs "
           f"{m['ablation']['Without dyn_ features']:.3f} without.")
