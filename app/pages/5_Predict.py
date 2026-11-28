"""Predict: describe a collision and get the probability that it is fatal or serious."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.app_utils import load_metrics, load_model, load_predictions, models_ready, need_models_notice  # noqa: E402
from src.config import FEATURES  # noqa: E402
from src.labels import BUILT_IN  # noqa: E402

st.set_page_config(page_title="Predict", page_icon="🔮", layout="wide")
st.title("Predict collision severity")
st.info("Describe a reported collision. Fields you do not set take typical values from the 2024 training data. "
        "The final model returns the probability that the collision is fatal or serious.")
if not models_ready():
    need_models_notice()
    st.stop()

m = load_metrics()
model = load_model("final_model")
row = dict(m["feature_defaults"])


def pick(label, field, codes=None, key=None):
    options = codes or {k: v for k, v in BUILT_IN[field].items() if k != -1}
    keys = list(options)
    default = row.get(field)
    index = keys.index(default) if default in keys else 0
    return st.selectbox(label, keys, index=index, format_func=lambda c: options[c], key=key or field)


with st.form("collision"):
    st.subheader("Road and conditions")
    a, b, c = st.columns(3)
    with a:
        row["speed_limit"] = st.select_slider("Speed limit (mph)", [20, 30, 40, 50, 60, 70], value=30)
        row["urban_or_rural_area"] = pick("Area", "urban_or_rural_area", {1: "Urban", 2: "Rural"})
        row["road_type"] = pick("Road type", "road_type", {1: "Roundabout", 2: "One way street", 3: "Dual carriageway",
                                                            6: "Single carriageway", 7: "Slip road"})
    with b:
        row["light_conditions"] = pick("Light", "light_conditions")
        row["weather_conditions"] = pick("Weather", "weather_conditions")
        row["road_surface_conditions"] = pick("Road surface", "road_surface_conditions")
    with c:
        row["hour"] = st.slider("Hour of day", 0, 23, 15)
        row["day_of_week"] = pick("Day of week", "day_of_week")
        row["junction_detail"] = st.selectbox("At a junction?", [0, 13], format_func=lambda x: "No" if x == 0 else "Yes")

    st.subheader("Vehicles and drivers")
    d, e, f = st.columns(3)
    with d:
        row["number_of_vehicles"] = st.number_input("Number of vehicles", 1, 10, 2)
        involved = st.multiselect("Vehicle types involved",
                                  ["Car or taxi", "Motorcycle", "Pedal cycle", "Van", "HGV", "Bus or coach", "E-scooter"],
                                  default=["Car or taxi"])
    with e:
        row["drv_age_min"] = st.slider("Youngest driver age", 10, 95, 30)
        row["drv_age_max"] = st.slider("Oldest driver age", 10, 95, 50)
        row["engine_cc_max"] = st.number_input("Largest engine (cc)", 0, 16000, 1600, step=100)
    with f:
        st.markdown("**How it happened** (recorded at the scene)")
        row["dyn_skid_overturn"] = int(st.checkbox("A vehicle skidded or overturned"))
        row["dyn_left_carriageway"] = int(st.checkbox("A vehicle left the carriageway"))
        row["dyn_hit_object_off"] = int(st.checkbox("Hit an object off the carriageway"))
        row["dyn_hit_object_in"] = int(st.checkbox("Hit an object in the carriageway"))
        row["dyn_front_impact"] = int(st.checkbox("Front impact", value=True))
    submitted = st.form_submit_button("Predict", type="primary")

flags = {"Car or taxi": "veh_car_taxi", "Motorcycle": "veh_motorcycle", "Pedal cycle": "veh_pedal_cycle",
         "Van": "veh_van", "HGV": "veh_hgv", "Bus or coach": "veh_bus", "E-scooter": "veh_escooter"}
for name, col in flags.items():
    row[col] = int(name in involved)
row["drv_young"] = int(row["drv_age_min"] < 25)
row["drv_old"] = int(row["drv_age_max"] >= 70)
row["is_night"] = int(row["light_conditions"] in [4, 5, 6, 7])
row["is_weekend"] = int(row["day_of_week"] in [1, 7])
row["rural_high_speed"] = int(row["urban_or_rural_area"] == 2 and row["speed_limit"] >= 50)
row["junction_control"] = 0 if row["junction_detail"] == 0 else 4

if submitted:
    X = pd.DataFrame([row])[FEATURES]
    p = float(model.predict_proba(X)[:, 1][0])
    threshold = m["thresholds"][m["final_model"]]
    avg_score = float(load_predictions("test")["final"].mean())
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk score (probability of fatal or serious)", f"{p:.1%}")
    c2.metric("Relative to the average collision", f"{p / avg_score:.2f}×",
              help=f"The model's average score over all 2025 collisions is {avg_score:.1%}")
    c3.metric("Decision at the chosen threshold", "Flag as severe" if p >= threshold else "Not flagged",
              help=f"Threshold {threshold:.2f}, chosen on validation data to maximise the G-mean of recall and specificity")
    st.progress(min(p, 1.0))
    st.caption("Class weighting during training raises predicted probabilities, so treat the value as a risk score "
               "for ranking collisions rather than an exact probability.")
