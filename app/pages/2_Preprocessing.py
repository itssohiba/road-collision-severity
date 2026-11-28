"""Preprocessing: missing values, corrections, excluded columns and the effect of preprocessing choices."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402

from src.app_utils import SEVERE_COLOUR, SLIGHT_COLOUR, load_data  # noqa: E402
from src.config import CAT, EXCLUDED, FEATURES, LEAKAGE, NUM  # noqa: E402

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("Preprocessing choices")
st.info("How the raw STATS19 data was cleaned, and what the main preprocessing options do. "
        "The model itself fits all learned steps (imputation, scaling, encoding) on training data only.")

df = load_data()

st.subheader("1. Missing values")
st.markdown("STATS19 codes missing values as **-1** instead of leaving cells empty. Numeric features were set to "
            "missing and **median-imputed** (plus a missing-indicator column); for categorical codes, -1/9/99 are kept "
            "as their own **'missing/unknown' category**.")
c1, c2 = st.columns(2)
num_missing = (df[NUM].isna().mean() * 100).round(2).sort_values(ascending=False)
cat_missing = ((df[CAT] == -1).mean() * 100).round(2).sort_values(ascending=False)
c1.dataframe(num_missing[num_missing > 0].rename("% missing (numeric)"), width="stretch")
c2.dataframe(cat_missing[cat_missing > 0].rename("% coded -1 (categorical)"), width="stretch")

st.subheader("2. Corrections and recoding")
st.markdown(
    "- Driver ages under 10 for cars, buses and goods vehicles → missing (data-entry errors). Ages 13–16 are kept: "
    "unlicensed driving really happens.\n"
    "- Engine capacity above 30,000 cc → missing: only two agricultural vehicles reported 48,000 cc. An IQR rule was "
    "**not** applied blindly: it flags thousands of genuine HGV and bus engines.\n"
    "- Median imputation was checked with a masking test against mean, KNN and iterative (MICE) imputation.\n"
    "- Vehicle age above 60 years → missing; speed limit -1 → missing.\n"
    "- Junction control **-1 when not at a junction** → recoded as 'not applicable' rather than missing.\n"
    "- Dropped: all `_historic` columns (about 73% missing, pre-2024 format), `local_authority_district` "
    "(100% missing) and vehicle age (empty in the 2025 file, so it would create a train/test mismatch).")

st.subheader("3. Columns not used as features")
st.dataframe(pd.DataFrame({"reason": EXCLUDED}).rename_axis("column(s)"), width="stretch")
st.caption(f"Leakage columns (never features): {', '.join(LEAKAGE)}. Features used: {len(FEATURES)}.")

st.subheader("4. Try the preprocessing options")
sample = df[df.collision_year == 2024].sample(20000, random_state=42)
c1, c2, c3 = st.columns(3)
feature = c1.selectbox("Numeric feature", ["engine_cc_max", "drv_age_min", "drv_age_max", "speed_limit", "hour"])
impute = c2.selectbox("Imputation strategy", ["median", "mean", "most_frequent"])
scaler_name = c3.selectbox("Scaling", ["StandardScaler", "MinMaxScaler", "None"])

raw = sample[[feature]]
imputed = SimpleImputer(strategy=impute).fit_transform(raw)
scaled = {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler()}.get(scaler_name)
out = scaled.fit_transform(imputed) if scaled is not None else imputed
compare = pd.DataFrame({"Before": raw[feature].to_numpy(), "After": out.ravel()})
m1, m2, m3 = st.columns(3)
m1.metric("Missing before", f"{raw[feature].isna().mean():.1%}")
m2.metric("Mean after", f"{np.mean(out):.3f}")
m3.metric("Std after", f"{np.std(out):.3f}")
g1, g2 = st.columns(2)
g1.plotly_chart(px.histogram(compare, x="Before", nbins=50, title=f"{feature}: raw (missing excluded)"),
                width="stretch")
g2.plotly_chart(px.histogram(compare, x="After", nbins=50, title=f"{feature}: after {impute} imputation + {scaler_name}"),
                width="stretch")
st.caption("Imputing many missing values with one number creates a spike at that value — one reason a missing-"
           "indicator column is added. Scaling changes the units, not the shape of the distribution.")

st.subheader("5. Class imbalance options")
method = st.radio("Method", ["None", "Random undersampling", "Random oversampling", "Class weights"], horizontal=True)
y = sample.target_ksi
if method == "Random undersampling":
    counts = pd.Series({0: y.sum(), 1: y.sum()})
elif method == "Random oversampling":
    counts = pd.Series({0: (y == 0).sum(), 1: (y == 0).sum()})
else:
    counts = y.value_counts().sort_index()
weights = (len(y) / (2 * y.value_counts().sort_index())) if method == "Class weights" else pd.Series({0: 1.0, 1: 1.0})
bal = pd.DataFrame({"class": ["Slight (0)", "Fatal or serious (1)"], "rows": counts.values,
                    "weight per row": weights.values.round(2)})
st.plotly_chart(px.bar(bal, x="class", y="rows", text="weight per row", color="class",
                       color_discrete_sequence=[SLIGHT_COLOUR, SEVERE_COLOUR],
                       title="Training rows per class (labels show the weight each row gets)"),
                width="stretch")
st.caption("Resampling is applied inside each training fold only. In the notebook's comparison, all methods gave "
           "almost the same PR-AUC; they mainly move the decision threshold. Class weights were chosen because they "
           "neither discard nor duplicate data.")
