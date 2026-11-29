# Predicting Road Collision Severity in Great Britain

Machine-learning model that estimates whether a reported road collision in Great Britain is **fatal or serious**
(killed or seriously injured, *KSI*) rather than **slight**, from road, environmental and vehicle information.
Intended use: **triage at the time a collision is reported**.

**Live app:** https://road-collision-severit-3nfvudxrx8tn33vwzbzbzb.streamlit.app/

![Dashboard](reports/figures/b6_3_hour_day_heatmap.png)

## Dataset

| | |
|---|---|
| Source | UK Department for Transport — [Road Safety Data (STATS19)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) |
| Licence | Open Government Licence v3.0 |
| Years | 2024 (training and validation) and 2025 (test), final validated data |
| Tables | Collisions (202,452 rows) and Vehicles (367,462 rows), joined on `collision_index` |

The four CSV files are in `data/raw/`. If they are missing, download *Road Safety Data – Collisions* and
*– Vehicles* for 2024 and 2025 from the link above and save them there with their original file names.

## Project structure

```
├── data/raw/                 STATS19 CSV files (+ optional Data Guide .xlsx)
├── data/processed/           collisions_model.parquet (created by the notebook)
├── notebooks/                road_collision_severity.ipynb — the full analysis
├── src/                      config.py (features, paths), pipeline.py, labels.py, app_utils.py
├── models/                   tuned pipelines (.joblib), metrics.json, saved predictions
├── app/                      Streamlit app: Home.py + pages/
├── reports/figures/          charts saved by the notebook
├── tests/                    pytest checks on the data pipeline and model
├── pyproject.toml, uv.lock   locked environment (uv)
├── requirements.txt          pip-compatible export of the lock file
└── Dockerfile                containerised app
```

## Setup

**Option 1 — uv (exact locked versions, recommended)**

```bash
pip install uv
uv sync
```

**Option 2 — pip**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Option 3 — Docker (app only)**

```bash
docker build -t collision-app .
docker run -p 8501:8501 collision-app      # then open http://localhost:8501
```

## How to run

```bash
uv run jupyter lab notebooks/road_collision_severity.ipynb   # run all cells: creates data/processed and models/
uv run streamlit run app/Home.py                             # the app (needs the notebook to have run once)
uv run pytest                                                # automated checks
```

The notebook takes roughly 30–60 minutes on a laptop, mostly for the Random Forest and XGBoost searches.
All randomness is fixed with `RANDOM_STATE = 42`.

## Method

1. **Data load:** stack 2024 and 2025; validate keys; three joins (vehicle-level view, code-label lookup,
   collision-level modelling table).
2. **EDA:** summary statistics, missing-code audit, chi-square tests with Cramér's V, Spearman and Cramér's V
   matrices, distribution and relationship charts, and the 2024→2025 change in police recording systems.
3. **Preparation:** domain-rule error correction, vehicle features aggregated per collision, missing values
   handled three ways, leakage audit, ethical exclusions, preprocessing inside scikit-learn pipelines,
   year-based split.
4. **Modelling:** Dummy baseline, Logistic Regression, Decision Tree, Random Forest and XGBoost, tuned by randomised
   search with stratified 5-fold CV on PR-AUC; imbalance strategies compared; thresholds chosen on validation (F2).
5. **Evaluation:** threshold, ranking and probabilistic metrics; ROC, PR and calibration curves; McNemar test;
   one-time test on 2025 with bootstrap confidence intervals; odds ratios, permutation importance, subgroup
   analysis and an ablation.

## Results

Final model **XGBoost**, refitted on all of 2024 and tested once on 2025 at the threshold chosen on validation
(G-mean-optimal, 0.489). 95% bootstrap confidence intervals in brackets.

| Metric (test 2025) | Value |
|---|---|
| PR-AUC | 0.460 (0.454–0.467) — baseline 0.262 |
| ROC-AUC | 0.706 (0.702–0.709) |
| Recall (severe collisions caught) | 0.704 (0.699–0.710) |
| Precision | 0.378 (0.374–0.383) |

XGBoost had the highest validation PR-AUC (0.458 vs 0.445 for Random Forest); a McNemar test
found no significant difference in their errors at the chosen thresholds (p = 0.91), so XGBoost
was preferred for its better ranking, stability, speed and smaller size.
Scores are modest because no single feature separates severe from slight collisions (all Cramér's V < 0.10);
the model transfers across years despite the 2024→2025 shift in police recording systems.
`models/rf.joblib` is not committed; the notebook recreates it.

## Licence

Code: MIT (see `LICENSE`). Data: © Crown copyright, Open Government Licence v3.0.

Author: student 00018555 — Machine Learning and Data Analytics (6COSC017C), Westminster International University
in Tashkent.
