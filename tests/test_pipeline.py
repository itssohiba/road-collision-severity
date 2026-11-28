"""Automated checks on the data pipeline and saved model. Run with: uv run pytest"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CAT, DYN, FEATURES, LEAKAGE, NUM, PROCESSED_PATH, MODELS_DIR, TARGET
from src.pipeline import make_preprocess

pytestmark = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="run the notebook first to create the processed data")


@pytest.fixture(scope="module")
def df():
    return pd.read_parquet(PROCESSED_PATH)


def test_no_leakage_columns_in_features():
    assert not set(FEATURES) & set(LEAKAGE)


def test_feature_lists_have_no_duplicates():
    assert len(FEATURES) == len(set(FEATURES))


def test_one_row_per_collision(df):
    assert df["collision_index"].is_unique
    assert len(df) == 202_452


def test_target_is_binary_and_matches_severity(df):
    assert set(df[TARGET].unique()) == {0, 1}
    assert (df[TARGET] == (df["collision_severity"] <= 2)).all()


def test_corrected_values_in_valid_range(df):
    assert df["drv_age_min"].dropna().ge(0).all()
    assert df["engine_cc_max"].dropna().between(1, 30000).all()
    assert df["speed_limit"].dropna().isin([20, 30, 40, 50, 60, 70]).all()


def test_dropped_columns_are_gone(df):
    assert not [c for c in df.columns if c.endswith("_historic")]
    assert "vehicle_age_max" not in df.columns


def test_both_years_present(df):
    assert set(df["collision_year"].unique()) == {2024, 2025}


def test_preprocessing_outputs_no_missing(df):
    sample = df.sample(2000, random_state=42)
    out = make_preprocess().fit_transform(sample[FEATURES])
    out = out.toarray() if hasattr(out, "toarray") else out
    assert not np.isnan(out).any()


@pytest.mark.skipif(not (MODELS_DIR / "final_model.joblib").exists(), reason="model not trained yet")
def test_final_model_returns_probabilities(df):
    import joblib
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    p = model.predict_proba(df[FEATURES].head(100))[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
