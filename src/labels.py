"""STATS19 code -> label lookup table.

The notebook joins this table onto the data (a lookup join) to label charts.
If the DfT "Road Safety Open Data Guide" Excel file is in data/raw/, its code list is used;
otherwise a built-in list taken from the STATS19 specification is used for the fields charted.
"""
from pathlib import Path

import pandas as pd

BUILT_IN = {
    "collision_severity": {1: "Fatal", 2: "Serious", 3: "Slight"},
    "light_conditions": {1: "Daylight", 4: "Darkness - lights lit", 5: "Darkness - lights unlit",
                         6: "Darkness - no lighting", 7: "Darkness - lighting unknown", -1: "Missing"},
    "weather_conditions": {1: "Fine, no high winds", 2: "Raining, no high winds", 3: "Snowing, no high winds",
                           4: "Fine + high winds", 5: "Raining + high winds", 6: "Snowing + high winds",
                           7: "Fog or mist", 8: "Other", 9: "Unknown", -1: "Missing"},
    "road_surface_conditions": {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice", 5: "Flood",
                                6: "Oil or diesel", 7: "Mud", 9: "Unknown", -1: "Missing"},
    "road_type": {1: "Roundabout", 2: "One way street", 3: "Dual carriageway", 6: "Single carriageway",
                  7: "Slip road", 9: "Unknown", 12: "One way street/Slip road", -1: "Missing"},
    "urban_or_rural_area": {1: "Urban", 2: "Rural", 3: "Unallocated", -1: "Missing"},
    "day_of_week": {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday",
                    6: "Friday", 7: "Saturday"},
}

LABEL_FIELDS = ["light_conditions", "weather_conditions", "road_surface_conditions", "road_type",
                "urban_or_rural_area", "day_of_week"]


def built_in_code_list() -> pd.DataFrame:
    rows = [(field, code, label) for field, codes in BUILT_IN.items() for code, label in codes.items()]
    return pd.DataFrame(rows, columns=["field", "code", "label"])


def _from_data_guide(path: Path) -> pd.DataFrame:
    """Find the code-list sheet in the DfT Data Guide and return field/code/label rows."""
    for sheet in pd.read_excel(path, sheet_name=None).values():
        cols = {c: str(c).strip().lower() for c in sheet.columns}
        sheet = sheet.rename(columns=cols)
        field_col = next((c for c in sheet.columns if "field" in c), None)
        code_col = next((c for c in sheet.columns if "code" in c), None)
        label_col = next((c for c in sheet.columns if "label" in c), None)
        if field_col and code_col and label_col:
            out = sheet[[field_col, code_col, label_col]].copy()
            out.columns = ["field", "code", "label"]
            out["field"] = out["field"].ffill().astype(str).str.strip()
            out["code"] = pd.to_numeric(out["code"], errors="coerce")
            out = out.dropna(subset=["code", "label"])
            out["code"] = out["code"].astype(int)
            return out.drop_duplicates(["field", "code"])
    raise ValueError("No sheet with field / code / label columns found")


def load_code_list(raw_dir: Path) -> tuple[pd.DataFrame, str]:
    """Return (code list, source description)."""
    guides = sorted(Path(raw_dir).glob("*guide*.xls*"))
    if guides:
        try:
            table = _from_data_guide(guides[0])
            if set(LABEL_FIELDS) <= set(table["field"]):
                return table, f"DfT Data Guide ({guides[0].name})"
        except Exception as err:  # fall back rather than stop the notebook
            print(f"Could not parse {guides[0].name}: {err}. Using the built-in list.")
    return built_in_code_list(), "built-in STATS19 code list (src/labels.py)"


def label(field: str, code) -> str:
    """Single-value lookup used by the app."""
    return BUILT_IN.get(field, {}).get(code, str(code))
