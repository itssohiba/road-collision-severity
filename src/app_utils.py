"""Cached loaders and small helpers shared by the Streamlit pages."""
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, PROCESSED_PATH, SEVERE_COLOUR, SLIGHT_COLOUR  # noqa: F401  (re-exported)


@st.cache_data(show_spinner="Loading collision data...")
def load_data() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_PATH)


@st.cache_resource(show_spinner="Loading model...")
def load_model(name: str = "final_model"):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


@st.cache_data
def load_metrics() -> dict:
    path = MODELS_DIR / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data
def load_predictions(kind: str) -> pd.DataFrame:
    return pd.read_parquet(MODELS_DIR / f"{kind}_predictions.parquet")


def models_ready() -> bool:
    return (MODELS_DIR / "metrics.json").exists() and (MODELS_DIR / "final_model.joblib").exists()


def need_models_notice():
    st.warning("Model files not found. Run the notebook (`notebooks/road_collision_severity.ipynb`) first; "
               "it writes the models and `models/metrics.json`.")
