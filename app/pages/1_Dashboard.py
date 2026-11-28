"""Dashboard: filter collisions and explore where, when and how severe they are."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from src.app_utils import SEVERE_COLOUR, SLIGHT_COLOUR, load_data  # noqa: E402
from src.labels import BUILT_IN  # noqa: E402

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
st.title("Collision dashboard")
st.info("Use the filters on the left. Every figure on this page updates to the filtered collisions. "
        "'Severe' means fatal or serious (KSI).")

df = load_data()
VEHICLES = {"Motorcycle": "veh_motorcycle", "Pedal cycle": "veh_pedal_cycle", "Car or taxi": "veh_car_taxi",
            "Van": "veh_van", "HGV": "veh_hgv", "Bus or coach": "veh_bus", "E-scooter": "veh_escooter"}

with st.sidebar:
    st.header("Filters")
    years = st.multiselect("Year", [2024, 2025], default=[2024, 2025])
    area = st.radio("Area", ["All", "Urban", "Rural"], horizontal=True)
    speeds = st.multiselect("Speed limit (mph)", [20, 30, 40, 50, 60, 70], default=[20, 30, 40, 50, 60, 70])
    light = st.radio("Light", ["All", "Daylight", "Dark"], horizontal=True)
    vehicle = st.selectbox("Vehicle involved", ["Any"] + list(VEHICLES))

f = df[df.collision_year.isin(years) & df.speed_limit.isin(speeds)]
if area != "All":
    f = f[f.urban_or_rural_area == (1 if area == "Urban" else 2)]
if light != "All":
    f = f[f.is_night == (1 if light == "Dark" else 0)]
if vehicle != "Any":
    f = f[f[VEHICLES[vehicle]] == 1]

if f.empty:
    st.warning("No collisions match these filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
overall = df.target_ksi.mean()
c1.metric("Collisions", f"{len(f):,}")
c2.metric("Fatal or serious", f"{f.target_ksi.mean():.1%}", delta=f"{(f.target_ksi.mean() - overall) * 100:+.1f} pts vs all",
          delta_color="inverse")
c3.metric("Fatal collisions", f"{(f.collision_severity == 1).sum():,}")
c4.metric("Motorcycle involved", f"{f.veh_motorcycle.mean():.1%}")

left, right = st.columns([1, 1])
with left:
    st.subheader("Where collisions happened")
    pts = f.dropna(subset=["latitude", "longitude"])
    pts = pts.sample(min(len(pts), 15000), random_state=42)
    pts = pts.assign(colour=pts.target_ksi.map({1: SEVERE_COLOUR, 0: SLIGHT_COLOUR}), size=pts.target_ksi * 25 + 10)
    st.map(pts.sort_values("target_ksi"), latitude="latitude", longitude="longitude", color="colour", size="size")
    st.caption(f"Random sample of {len(pts):,} collisions; red = fatal or serious, grey = slight.")
with right:
    st.subheader("When severe collisions happen")
    days = BUILT_IN["day_of_week"]
    heat = (f.pivot_table(index="day_of_week", columns="hour", values="target_ksi", aggfunc="mean") * 100)
    heat = heat.rename(index=days).reindex([days[i] for i in [2, 3, 4, 5, 6, 7, 1]])
    fig = px.imshow(heat, color_continuous_scale="Reds", aspect="auto",
                    labels=dict(x="Hour of day", y="", color="Severe %"))
    st.plotly_chart(fig, width="stretch")

col_a, col_b = st.columns(2)
with col_a:
    by_speed = f.groupby("speed_limit").agg(rate=("target_ksi", "mean"), n=("target_ksi", "size")).reset_index()
    by_speed["rate"] *= 100
    fig = px.bar(by_speed, x=by_speed.speed_limit.astype(int).astype(str), y="rate", text="n",
                 labels={"x": "Speed limit (mph)", "rate": "Fatal or serious (%)", "n": "Collisions"},
                 title="Severe rate by speed limit", color_discrete_sequence=[SEVERE_COLOUR])
    fig.update_traces(texttemplate="n=%{text:,}", textposition="outside")
    st.plotly_chart(fig, width="stretch")
with col_b:
    rows = [{"vehicle": name, "rate": f.loc[f[col] == 1, "target_ksi"].mean() * 100, "n": int((f[col] == 1).sum())}
            for name, col in VEHICLES.items() if (f[col] == 1).sum() >= 30]
    if rows:
        import pandas as pd
        veh = pd.DataFrame(rows).sort_values("rate")
        fig = px.bar(veh, x="rate", y="vehicle", orientation="h", hover_data=["n"],
                     labels={"rate": "Fatal or serious (%)", "vehicle": ""},
                     title="Severe rate when each vehicle type is involved", color_discrete_sequence=[SEVERE_COLOUR])
        fig.add_vline(x=f.target_ksi.mean() * 100, line_dash="dash", annotation_text="filtered average")
        st.plotly_chart(fig, width="stretch")

col_c, col_d = st.columns(2)
with col_c:
    light_rate = (f.groupby("light_conditions_label").target_ksi.mean() * 100).sort_values().reset_index()
    fig = px.bar(light_rate, x="target_ksi", y="light_conditions_label", orientation="h",
                 labels={"target_ksi": "Fatal or serious (%)", "light_conditions_label": ""},
                 title="Severe rate by light conditions", color_discrete_sequence=[SEVERE_COLOUR])
    st.plotly_chart(fig, width="stretch")
with col_d:
    yr = (df.groupby("collision_year")
            .agg(ksi=("target_ksi", "mean"), injury_based=("collision_injury_based", "mean")) * 100).reset_index()
    yr = yr.melt(id_vars="collision_year", var_name="measure", value_name="percent")
    yr["measure"] = yr["measure"].map({"ksi": "Fatal or serious (%)", "injury_based": "Injury-based recording (%)"})
    fig = px.bar(yr, x=yr.collision_year.astype(str), y="percent", color="measure", barmode="group",
                 labels={"x": "Year", "percent": "%", "measure": ""},
                 title="2024 vs 2025: severe rate and police recording system (all data)",
                 color_discrete_sequence=[SEVERE_COLOUR, "#2E86C1"])
    st.plotly_chart(fig, width="stretch")
st.caption("Injury-based police recording systems classify more injuries as serious; their share rose sharply "
           "in 2025, which partly explains the higher severe rate.")
