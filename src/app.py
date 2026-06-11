import streamlit as st
import pandas as pd
import pickle

# Model ve sütunları yüklüyoruz.
with open("src/model_xgb.pkl", "rb") as file:
    model = pickle.load(file)

with open("src/columns.pkl", "rb") as file:
    columns = pickle.load(file)

# Sayfa ayarları
st.set_page_config(
    page_title="Diabetes Prediction Challenge",
    page_icon="🩺",
    layout="centered"
)

# Başlık
st.title("🩺 Diabetes Prediction Challenge")

st.write("""
Bu uygulama çeşitli sağlık göstergelerini kullanarak bireyin diyabet risk olasılığını tahmin etmektedir.
Bilgileri doldurduktan sonra **Tahmin Yap** butonuna basınız.
""")

# Kullanıcı girişleri
age = st.slider("Yaş", 18, 90, 40)

alcohol_consumption_per_week = st.number_input(
    "Haftalık Alkol Tüketimi",
    min_value=0,
    max_value=20,
    value=2
)

physical_activity_minutes_per_week = st.number_input(
    "Haftalık Fiziksel Aktivite (Dakika)",
    min_value=0,
    max_value=1000,
    value=150
)

diet_score = st.slider(
    "Beslenme Skoru",
    0.0,
    10.0,
    5.0
)

sleep_hours_per_day = st.slider(
    "Günlük Uyku Süresi",
    1.0,
    12.0,
    7.0
)

screen_time_hours_per_day = st.slider(
    "Günlük Ekran Süresi",
    1.0,
    20.0,
    6.0
)

bmi = st.slider(
    "BMI",
    10.0,
    50.0,
    25.0
)

waist_to_hip_ratio = st.slider(
    "Bel/Kalça Oranı",
    0.5,
    1.2,
    0.85
)

systolic_bp = st.slider(
    "Sistolik Tansiyon",
    80,
    200,
    120
)

diastolic_bp = st.slider(
    "Diyastolik Tansiyon",
    50,
    130,
    80
)

heart_rate = st.slider(
    "Kalp Atış Hızı",
    40,
    120,
    70
)

cholesterol_total = st.slider(
    "Toplam Kolesterol",
    100,
    350,
    180
)

hdl_cholesterol = st.slider(
    "HDL Kolesterol",
    20,
    100,
    50
)

ldl_cholesterol = st.slider(
    "LDL Kolesterol",
    30,
    250,
    100
)

triglycerides = st.slider(
    "Trigliserid",
    20,
    400,
    120
)

family_history_diabetes = st.selectbox(
    "Ailede Diyabet Geçmişi",
    [0, 1]
)

hypertension_history = st.selectbox(
    "Hipertansiyon Geçmişi",
    [0, 1]
)

cardiovascular_history = st.selectbox(
    "Kardiyovasküler Hastalık Geçmişi",
    [0, 1]
)

gender = st.selectbox(
    "Cinsiyet",
    ["Female", "Male", "Other"]
)

ethnicity = st.selectbox(
    "Etnik Köken",
    ["White", "Black", "Hispanic", "Other"]
)

education_level = st.selectbox(
    "Eğitim Seviyesi",
    ["Highschool", "No formal", "Postgraduate"]
)

income_level = st.selectbox(
    "Gelir Seviyesi",
    ["Low", "Lower-Middle", "Middle", "Upper-Middle"]
)

smoking_status = st.selectbox(
    "Sigara Kullanımı",
    ["Never", "Former", "Current"]
)

employment_status = st.selectbox(
    "Çalışma Durumu",
    ["Employed", "Student", "Retired", "Unemployed"]
)

# Feature Engineering
pulse_pressure = systolic_bp - diastolic_bp

cholesterol_ratio = ldl_cholesterol / (hdl_cholesterol + 1)

bmi_age = bmi * age

risk_score = (
    bmi +
    cholesterol_total / 50 +
    systolic_bp / 50
)

sleep_screen_ratio = (
    sleep_hours_per_day /
    (screen_time_hours_per_day + 1)
)

# Veri çerçevesi
input_data = pd.DataFrame({
    "age":[age],
    "alcohol_consumption_per_week":[alcohol_consumption_per_week],
    "physical_activity_minutes_per_week":[physical_activity_minutes_per_week],
    "diet_score":[diet_score],
    "sleep_hours_per_day":[sleep_hours_per_day],
    "screen_time_hours_per_day":[screen_time_hours_per_day],
    "bmi":[bmi],
    "waist_to_hip_ratio":[waist_to_hip_ratio],
    "systolic_bp":[systolic_bp],
    "diastolic_bp":[diastolic_bp],
    "heart_rate":[heart_rate],
    "cholesterol_total":[cholesterol_total],
    "hdl_cholesterol":[hdl_cholesterol],
    "ldl_cholesterol":[ldl_cholesterol],
    "triglycerides":[triglycerides],
    "family_history_diabetes":[family_history_diabetes],
    "hypertension_history":[hypertension_history],
    "cardiovascular_history":[cardiovascular_history],
    "pulse_pressure":[pulse_pressure],
    "cholesterol_ratio":[cholesterol_ratio],
    "bmi_age":[bmi_age],
    "risk_score":[risk_score],
    "sleep_screen_ratio":[sleep_screen_ratio],
    "gender":[gender],
    "ethnicity":[ethnicity],
    "education_level":[education_level],
    "income_level":[income_level],
    "smoking_status":[smoking_status],
    "employment_status":[employment_status]
})

# One-Hot Encoding
input_data = pd.get_dummies(input_data)

# Eğitim sütunlarıyla eşitleme
input_data = input_data.reindex(
    columns=columns,
    fill_value=0
)

# Tahmin
if st.button("Tahmin Yap"):

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Tahmin Sonucu")

    st.write(
        f"📊 Diyabet Risk Olasılığı: %{probability * 100:.2f}"
    )

    if probability >= 0.50:
        st.error("Diyabet riski yüksek görünüyor.")
    else:
        st.success("Diyabet riski düşük görünüyor.")