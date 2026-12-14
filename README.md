# 🌾 Smart Agriculture Prediction System

AI/ML system that analyses **soil properties, weather and crop information** to
1. **recommend suitable crops** (top-3 with confidence),
2. **predict yield** (t/ha, with an 80 % prediction range and total production),
3. **predict disease risk** (Low / Medium / High) from weather, with an advisory.

## Quick start
```bash
pip install -r requirements.txt
python -m src.train          # trains 3 models, writes models/ and reports/ (plots + metrics.json)
streamlit run app.py         # web app
```

## Architecture
```
Soil test (N,P,K,pH) ─┐
Live weather (Open-Meteo API, no key) ─┼─► Crop model ─► top-3 crops
Crop / season / state / area / irrigation ─┘      │
                                                  ├─► Yield model (log-target GBM) ─► t/ha + range
7-day forecast + leaf wetness ─► Disease-risk model ─► risk level + advisory
```

| Module | Algorithms compared (5-fold CV) | Metrics reported |
|---|---|---|
| Crop recommendation | Logistic Regression, Random Forest, Gradient Boosting | Accuracy, macro-F1, **top-3 accuracy**, confusion matrix |
| Yield prediction | Ridge, Random Forest, Gradient Boosting (log-yield target) | R², MAE, RMSE, MAPE, parity plot |
| Disease risk | Gradient Boosting | Accuracy, macro-F1, confusion matrix |

## Realism choices
- **Live weather** via Open-Meteo (last 90 days + 7-day forecast) instead of typed-in guesses.
- **Top-3 recommendations**, because crops with similar needs genuinely overlap (e.g. rice vs sugarcane).
- **Log-yield target**, since yields range from 0.5 t/ha (cotton) to 70 t/ha (sugarcane).
- **Prediction intervals** from held-out residuals - the app shows a range, not false precision.
- **Stratified train/test split + cross-validated model selection**, no test-set tuning.
- Disease advisory points to local KVK / agri officer rather than prescribing chemicals.

## ⚠️ Data - read this before submitting
`src/data_gen.py` auto-uses real CSVs if present, otherwise falls back to **simulated data built from
published crop requirement ranges** (FAO EcoCrop style). The simulated data lets the pipeline run offline,
but accuracy figures from it are **not real-world accuracy**. For your final report:
| File to place in `data/` | Source |
|---|---|
| `Crop_recommendation.csv` (N,P,K,temperature,humidity,ph,rainfall,label) | Kaggle - Crop Recommendation Dataset |
| `crop_yield.csv` (crop,season,state,area,rainfall,...,yield_t_ha) | Kaggle - Crop Production in India / ICRISAT / data.gov.in |
Rename columns to match the schema in `data_gen.py`, re-run `python -m src.train`, and report those metrics.
Disease-risk labels are rule-derived from epidemiological conditions; replace with field-observed outbreak
records (e.g. state agriculture department advisories) for a stronger result.

## Limitations & future work
- Yield also depends on variety, sowing date, pests and market events not modelled here.
- Add satellite NDVI (Sentinel-2) and SoilGrids soil data for location-based auto-fill.
- Link to the leaf-image CNN (plant disease detector) for confirmed diagnosis, SHAP explanations,
  Hindi/Marathi UI, and SMS alerts.
