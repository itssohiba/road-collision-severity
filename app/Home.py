"""Home page: the problem, the data and headline figures."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.app_utils import load_data, load_metrics, models_ready  # noqa: E402

st.set_page_config(page_title="Road Collision Severity", page_icon="🚦", layout="wide")

st.title("Predicting road collision severity in Great Britain")
st.markdown(
    "Can the road, environmental and vehicle circumstances of a reported collision predict whether it is "
    "**fatal or serious** (killed or seriously injured, *KSI*) rather than **slight**? "
    "The model is intended for **triage at the time a collision is reported** — flagging the collisions most "
    "likely to be severe so that resources can be prioritised."
)

df = load_data()
y24 = df[df.collision_year == 2024]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Collisions 2024–2025", f"{len(df):,}")
c2.metric("Fatal or serious (2024)", f"{y24.target_ksi.mean():.1%}")
c3.metric("Fatal collisions (2024)", f"{(y24.collision_severity == 1).sum():,}")
metrics = load_metrics()
if models_ready():
    name = metrics["names"][metrics["final_model"]]
    c4.metric(f"Test PR-AUC 2025 ({name})", f"{metrics['test_ci']['PR-AUC']['estimate']:.3f}",
              help=f"Baseline (always predicting the positive rate): {metrics['base_rate_test']:.3f}")
else:
    c4.metric("Final model", "not trained yet")

st.subheader("Data")
st.markdown(
    "- **Source:** UK Department for Transport, *Road Safety Data* (STATS19), final validated data for 2024 and 2025 "
    "— [gov.uk](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data), "
    "Open Government Licence v3.0.\n"
    "- **Tables:** Collisions (one row per collision) joined with Vehicles (summarised per collision).\n"
    "- **Design:** train and tune on 2024, choose the decision threshold on a 2024 validation split, "
    "test once on 2025."
)

st.subheader("Pages")
st.markdown(
    "1. **Dashboard** — filter collisions and explore where, when and how severe collisions happen.\n"
    "2. **Preprocessing** — missing values, error corrections, excluded columns, and the effect of preprocessing choices.\n"
    "3. **Training** — train a model with your own hyperparameters on a sample and see its cross-validated score.\n"
    "4. **Evaluation** — compare the tuned models and explore the decision threshold on the 2025 test set.\n"
    "5. **Predict** — describe a collision and get the model's probability that it is fatal or serious."
)
st.caption("Student ID 00018555 · Machine Learning and Data Analytics coursework")
