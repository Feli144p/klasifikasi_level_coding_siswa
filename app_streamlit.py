import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Klasifikasi Level Coding Siswa"
)

model = joblib.load("model_klasifikasi_level_coding_siswa.joblib")
st.title("Klasifikasi Level Coding Siswa")
st.markdown("Aplikasi Machine Lerning memprediksi level coding siswa")
jam_coding_harian = st.slider("Jam Coding Harian", 1.5, 5.0, 3.5)
preferred_language = st.pills("Bahasa Pemrograman Favorit", ["Python", "Java", "C++"], default="Python", key="preferred_language")
typing_speed = st.slider("Kecepatan Mengetik", 21, 65, 45)
import_usage = st.pills("Penggunaan Import", ["Yes", "No"], default="Yes", key="import_usage")
oop_usage = st.pills("Penggunaan OOP", ["Yes", "No"], default="Yes", key="oop_usage")

if st.button("Prediksi Level Coding"):
    columns = ["hours_coding_daily", "preferred_language", "typing_speed", "import_usage", "oop_usage"]
    data_baru = pd.DataFrame([[jam_coding_harian, preferred_language, typing_speed, import_usage, oop_usage]], columns=columns)


    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    
    
st.divider()
st.caption("Dibuat oleh Feli")
