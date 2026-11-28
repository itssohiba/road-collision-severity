"""Preprocessing pipeline shared by the app and tests (same definition as notebook Section C4)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import BIN, CAT, DYN, NUM


def make_preprocess(num=NUM, cat=CAT, passthrough=BIN + DYN):
    """Median imputation + missing flags + scaling for numerics; one-hot for codes; 0/1 flags unchanged."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cat),
        ("bin", "passthrough", passthrough)])
