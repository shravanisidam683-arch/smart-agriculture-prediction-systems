import pandas as pd
import streamlit as st
from pathlib import Path
from src import predict as P
from src.data_gen import CROPS, SEASONS, STATES

st.set_page_config(page_title="Smart Agriculture Prediction System", page_icon="🌾", layout="wide")
st.title("🌾 Smart Agriculture Prediction System")
st.caption("Crop recommendation · Yield prediction · Disease-risk alert — from soil, live weather and crop data")

if not (Path("models") / "crop_model.joblib").exists():
    st.error("Models not found. Run `python -m src.train` first."); st.stop()

with st.sidebar:
    st.header("1 · Field location")
    place = st.text_input("Village / city", "Pune")
    use_live = st.checkbox("Use live weather (last 90 days)", True)
    st.header("2 · Soil test report")
    N = st.slider("Nitrogen N (kg/ha)", 0, 200, 80)
    Pp = st.slider("Phosphorus P (kg/ha)", 0, 150, 45)
    K = st.slider("Potassium K (kg/ha)", 0, 200, 40)
    ph = st.slider("Soil pH", 3.5, 9.5, 6.5, 0.1)

weather = None
if use_live:
    try:
        lat, lon, name = P.geocode(place)
        weather = P.fetch_weather(lat, lon)
        st.success(f"Live weather for {name}: {weather['temperature']:.1f} °C avg, "
                   f"{weather['humidity']:.0f}% humidity, {weather['rainfall']:.0f} mm rain (last 90 days)")
    except Exception as e:
        st.warning(f"Could not fetch live weather ({e}). Enter values manually.")
c1, c2, c3 = st.columns(3)
temp = c1.number_input("Avg temperature (°C)", 0.0, 50.0, round(weather["temperature"], 1) if weather else 25.0)
hum = c2.number_input("Avg humidity (%)", 10.0, 100.0, round(weather["humidity"], 1) if weather else 65.0)
rain = c3.number_input("Rainfall over season (mm)", 0.0, 500.0, round(weather["rainfall"], 1) if weather else 100.0)

tab1, tab2, tab3 = st.tabs(["🌱 Crop recommendation", "📈 Yield prediction", "🦠 Disease risk"])

with tab1:
    recs = P.recommend_crops(N, Pp, K, temp, hum, ph, rain)
    cols = st.columns(3)
    for col, (crop, p) in zip(cols, recs):
        col.metric(crop.title(), f"{p*100:.0f}% match")
    st.bar_chart(pd.DataFrame(recs, columns=["crop", "match"]).set_index("crop"))
    best = recs[0][0]
    o = CROPS[best]
    st.info(f"**Why {best}?** Its typical optimum is ~{o[3]} °C, ~{o[4]}% humidity, pH {o[5]}, "
            f"~{o[6]} mm rain. Your inputs: {temp:.0f} °C, {hum:.0f}%, pH {ph}, {rain:.0f} mm.")
    st.caption("Top-3 suggestions are shown because neighbouring crops overlap in agro-climatic needs.")

with tab2:
    a, b, c = st.columns(3)
    crop = a.selectbox("Crop", sorted(CROPS), index=sorted(CROPS).index(recs[0][0]))
    season = b.selectbox("Season", list(SEASONS))
    state = c.selectbox("State", STATES)
    d, e, f = st.columns(3)
    area = d.number_input("Area (hectares)", 0.1, 500.0, 1.0)
    irr = e.slider("Irrigated fraction", 0.0, 1.0, 0.5)
    pest = f.slider("Pest/disease pressure (0-1)", 0.0, 1.0, 0.2)
    r = P.predict_yield(crop, season, state, N, Pp, K, temp, hum, ph, rain, area, irr, pest)
    m1, m2 = st.columns(2)
    m1.metric("Expected yield", f"{r['yield_t_ha']:.2f} t/ha", f"80% range {r['low']:.2f}–{r['high']:.2f}", delta_color="off")
    m2.metric(f"Total production ({area:g} ha)", f"{r['total_t']:.1f} t")
    st.caption("Range comes from the model's held-out error, so treat it as an estimate, not a guarantee.")

with tab3:
    crop_d = st.selectbox("Crop to monitor", sorted(CROPS), key="dcrop")
    if weather is not None:
        f7 = weather["forecast"]
        t7, h7, r7 = f7.temperature_2m_mean.mean(), f7.relative_humidity_2m_mean.mean(), f7.precipitation_sum.sum()
        st.write(f"Next-7-day outlook: {t7:.1f} °C, {h7:.0f}% humidity, {r7:.0f} mm rain")
    else:
        t7, h7, r7 = temp, hum, 30.0  # no live forecast: assume 30 mm/week
    wet = st.slider("Leaf wetness (hours/day)", 0.0, 24.0, float(min(24, 0.1 * h7 + r7 / 15)))
    level, proba, dz = P.disease_risk(crop_d, t7, h7, r7, wet)
    {"High": st.error, "Medium": st.warning, "Low": st.success}[level](f"Disease risk: **{level}**")
    st.bar_chart(pd.Series(proba, name="probability"))
    st.write(P.advisory(level, crop_d, dz))
    st.caption("For a confirmed diagnosis from a leaf photo, use the image-based plant disease detector.")
