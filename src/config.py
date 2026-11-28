"""Shared settings: feature lists, leakage columns and paths used by the notebook, app and tests."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_PATH = ROOT / "data" / "processed" / "collisions_model.parquet"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RANDOM_STATE = 42
YEARS = [2024, 2025]

# Numeric features: imputed (median) and scaled
NUM = ["speed_limit", "number_of_vehicles", "hour", "month", "latitude", "longitude",
       "drv_age_min", "drv_age_max", "engine_cc_max"]
# Nominal STATS19 codes: one-hot encoded; -1/9/99 kept as their own "missing/unknown" category
CAT = ["road_type", "junction_detail", "junction_control", "first_road_class", "pedestrian_crossing",
       "light_conditions", "weather_conditions", "road_surface_conditions", "carriageway_hazards",
       "urban_or_rural_area", "trunk_road_flag", "day_of_week"]
# Binary flags (0/1): passed through unchanged
BIN = ["collision_injury_based", "is_weekend", "is_night", "rural_high_speed", "veh_motorcycle",
       "veh_pedal_cycle", "veh_car_taxi", "veh_van", "veh_hgv", "veh_bus", "veh_escooter",
       "drv_young", "drv_old"]
# Crash-dynamics flags recorded at the scene (valid for triage at the time of reporting)
DYN = ["dyn_skid_overturn", "dyn_left_carriageway", "dyn_hit_object_off", "dyn_hit_object_in",
       "dyn_front_impact"]
FEATURES = NUM + CAT + BIN + DYN
TARGET = "target_ksi"

# Known only once the outcome is known -> never used as features
LEAKAGE = ["collision_severity", "enhanced_severity_collision", "collision_adjusted_severity_serious",
           "collision_adjusted_severity_slight", "number_of_casualties",
           "did_police_officer_attend_scene_of_accident"]

# Columns not used as features and the reason (shown in the notebook and the app)
EXCLUDED = {
    "collision_severity": "Source of the target",
    "enhanced_severity_collision": "Leakage: maps one-to-one onto severity",
    "collision_adjusted_severity_serious": "Leakage: DfT's adjusted version of the target",
    "collision_adjusted_severity_slight": "Leakage: DfT's adjusted version of the target",
    "number_of_casualties": "Leakage: counted after the outcome",
    "did_police_officer_attend_scene_of_accident": "Leakage: police attend because a collision is serious",
    "collision_index / collision_ref_no": "Identifiers",
    "collision_year": "Used for the train/test split, not as a feature",
    "location_easting_osgr / location_northing_osgr": "Duplicate of latitude / longitude",
    "police_force, local_authority_*": "Administrative, high-cardinality; local_authority_district is 100% missing",
    "lsoa_of_accident_location": "High-cardinality small-area code; location privacy",
    "first_road_number / second_road_number": "Road identifiers, not characteristics",
    "second_road_class": "Mostly 'not applicable' (no second road)",
    "*_historic, special_conditions_at_site": "Pre-2024 format: about 73% missing",
    "date / time": "Replaced by engineered month, hour, weekend and night features",
    "sex_of_driver, driver_imd_decile": "Ethical exclusion: risk should not be scored by sex or deprivation",
    "vehicle_age_max": "58% missing; empty in the 2025 file (train/test mismatch)",
    "generic_make_model": "About 830 levels; sparse and brand-specific",
}

SEVERE_COLOUR = "#C0392B"
SLIGHT_COLOUR = "#7F8C8D"
