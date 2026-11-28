"""Training: choose an algorithm and its hyperparameters, train on a sample and see the scores."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src.app_utils import load_data, load_metrics  # noqa: E402
from src.config import FEATURES, RANDOM_STATE, TARGET  # noqa: E402
from src.pipeline import make_preprocess  # noqa: E402

st.set_page_config(page_title="Training", page_icon="🏋️", layout="wide")
st.title("Train a model")
st.info("Pick an algorithm and its hyperparameters. The model is trained on a stratified sample of the 2024 data "
        "(to keep the app fast), scored with 3-fold cross-validation, then checked on a held-out part of the sample.")

df = load_data()
train_2024 = df[df.collision_year == 2024]

with st.sidebar:
    st.header("Settings")
    algo = st.selectbox("Algorithm", ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"])
    n_rows = st.slider("Sample size (rows of 2024 data)", 5000, 40000, 15000, step=5000)
    balanced = st.checkbox("Class weighting (cost-sensitive)", value=True)
    params = {}
    if algo == "Logistic Regression":
        params["C"] = 10 ** st.slider("log10(C) — inverse regularisation", -3.0, 2.0, 0.0, 0.5)
    elif algo == "Decision Tree":
        params["max_depth"] = st.slider("max_depth", 2, 20, 8)
        params["min_samples_leaf"] = st.slider("min_samples_leaf", 1, 500, 100)
        params["criterion"] = st.selectbox("criterion", ["gini", "entropy"])
    elif algo == "Random Forest":
        params["n_estimators"] = st.slider("n_estimators", 50, 300, 100, step=50)
        params["max_depth"] = st.slider("max_depth (0 = unlimited)", 0, 30, 12) or None
        params["min_samples_leaf"] = st.slider("min_samples_leaf", 1, 50, 10)
        params["max_features"] = st.selectbox("max_features", ["sqrt", 0.3, 0.5])
    else:
        params["n_estimators"] = st.slider("n_estimators", 50, 600, 300, step=50)
        params["learning_rate"] = st.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2], value=0.05)
        params["max_depth"] = st.slider("max_depth", 2, 10, 5)
        params["subsample"] = st.slider("subsample", 0.5, 1.0, 0.8, 0.1)
        params["colsample_bytree"] = st.slider("colsample_bytree", 0.5, 1.0, 0.8, 0.1)
    run = st.button("Train", type="primary", width="stretch")


def build_model(algo, params, balanced, spw):
    weight = "balanced" if balanced else None
    if algo == "Logistic Regression":
        return LogisticRegression(class_weight=weight, max_iter=3000, **params)
    if algo == "Decision Tree":
        return DecisionTreeClassifier(class_weight=weight, random_state=RANDOM_STATE, **params)
    if algo == "Random Forest":
        return RandomForestClassifier(class_weight="balanced_subsample" if balanced else None, n_jobs=-1,
                                      random_state=RANDOM_STATE, **params)
    return XGBClassifier(scale_pos_weight=spw if balanced else 1.0, eval_metric="aucpr", tree_method="hist",
                         n_jobs=-1, random_state=RANDOM_STATE, **params)


@st.cache_resource(show_spinner=False, max_entries=8)
def train(algo, params_items, balanced, n_rows):
    sample = train_2024.groupby(TARGET, group_keys=False).sample(frac=n_rows / len(train_2024), random_state=RANDOM_STATE)
    X_fit, X_hold, y_fit, y_hold = train_test_split(sample[FEATURES], sample[TARGET], test_size=0.25,
                                                    stratify=sample[TARGET], random_state=RANDOM_STATE)
    spw = (y_fit == 0).sum() / (y_fit == 1).sum()
    pipe = Pipeline([("pre", make_preprocess()), ("model", build_model(algo, dict(params_items), balanced, spw))])
    start = time.time()
    cv_scores = cross_val_score(pipe, X_fit, y_fit, cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
                                scoring="average_precision")
    pipe.fit(X_fit, y_fit)
    proba = pipe.predict_proba(X_hold)[:, 1]
    return {"cv": cv_scores, "proba": proba, "y": y_hold.to_numpy(), "seconds": time.time() - start,
            "n_fit": len(y_fit)}


if not run and "last" not in st.session_state:
    st.write("Choose settings in the sidebar and press **Train**.")
    st.stop()
if run:
    with st.spinner(f"Training {algo}..."):
        st.session_state["last"] = (algo, params, train(algo, tuple(sorted(params.items())), balanced, n_rows))

algo_run, params_run, res = st.session_state["last"]
st.subheader(f"{algo_run}  ·  {', '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in params_run.items())}")
threshold = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.01)
pred = (res["proba"] >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(res["y"], pred, labels=[0, 1]).ravel()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("CV PR-AUC (3-fold)", f"{res['cv'].mean():.3f}", help=f"± {res['cv'].std():.3f}")
c2.metric("Hold-out PR-AUC", f"{average_precision_score(res['y'], res['proba']):.3f}",
          help=f"Baseline = positive rate = {res['y'].mean():.3f}")
c3.metric("Hold-out ROC-AUC", f"{roc_auc_score(res['y'], res['proba']):.3f}")
c4.metric("Recall (TPR)", f"{tp / (tp + fn):.1%}")
c5.metric("Precision", f"{tp / max(tp + fp, 1):.1%}")

left, right = st.columns(2)
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual slight", "Actual KSI"], columns=["Predicted slight", "Predicted KSI"])
left.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix (hold-out)"),
                  width="stretch")
right.plotly_chart(px.histogram(pd.DataFrame({"probability": res["proba"], "actual": np.where(res["y"] == 1, "KSI", "Slight")}),
                                x="probability", color="actual", nbins=40, barmode="overlay", opacity=0.6,
                                title="Predicted probabilities by actual class",
                                color_discrete_map={"KSI": "#C0392B", "Slight": "#7F8C8D"}),
                   width="stretch")
st.caption(f"Trained on {res['n_fit']:,} rows in {res['seconds']:.1f} s.")

metrics = load_metrics()
if metrics:
    tuned = metrics["cv_summary"].get(algo_run)
    if tuned:
        st.success(f"For comparison, the fully tuned {algo_run} in the notebook reached a 5-fold CV PR-AUC of "
                   f"{tuned['CV PR-AUC']:.3f} on the full 2024 training split.")
