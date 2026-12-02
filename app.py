"""PhishGuard AI · Demo en entorno productivo controlado (Streamlit).
Ejecutar:  streamlit run app.py
Requiere en la misma carpeta: phishguard_perfilA_lgbm.joblib, pg_pipeline.py, features.py, iana_tld_norm.json y spamhaus_tld_norm.xlsx.
"""
import time
import joblib
import pandas as pd
import streamlit as st
import pg_pipeline  # noqa: F401  (necesario para cargar el pipeline serializado)
from features import features_from_urls

st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️", layout="centered")

@st.cache_resource
def cargar():
    return joblib.load("phishguard_perfilA_lgbm.joblib")

art = cargar()
modelo, umbral = art["modelo"], art["umbral_operativo"]
NIVELES = [(0.80, "Crítico", "Bloquear y escalar al SOC", "#7B1FA2"),
           (0.50, "Alto", "Bloquear y avisar al usuario", "#C62828"),
           (0.25, "Medio", "Advertir antes de continuar", "#EF6C00"),
           (0.00, "Bajo", "Permitir", "#2E7D32")]
SECTORES = {"Salud": 6.64, "Financiero": 6.29, "Energía": 5.24, "Sector público": 3.50}   # USD M por brecha (IBM, 2026)

st.title("🛡️ PhishGuard AI")
st.caption("Estimación del riesgo de phishing de una URL **antes del clic**. Usa solo el hostname y el TLD: la página nunca se abre.")

url = st.text_input("URL a evaluar", placeholder="https://ejemplo.com/login")
sector = st.selectbox("Sector de la organización", list(SECTORES))

if st.button("Evaluar", type="primary") and url.strip():
    t0 = time.perf_counter()
    X = features_from_urls([url.strip()])
    p = float(modelo.predict_proba(X)[0, 1])
    ms = (time.perf_counter() - t0) * 1000
    nivel, accion, color = next((n, a, c) for t, n, a, c in NIVELES if p >= t)

    st.markdown(f"<h2 style='color:{color};margin-bottom:0'>{nivel}</h2>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("P(phishing)", f"{p:.1%}")
    c2.metric("Riesgo esperado", f"USD {p * SECTORES[sector]:.2f} M")
    c3.metric("Latencia", f"{ms:.0f} ms")
    st.info(f"**Acción recomendada:** {accion}.  Umbral operativo del SOC: {umbral:.2f} "
            f"({'supera el umbral' if p >= umbral else 'bajo el umbral'}).")

    with st.expander("¿En qué se basó el modelo?"):
        f = X.iloc[0]
        st.table(pd.DataFrame({
            "Señal": ["Hostname", "Longitud del host", "Niveles (puntos)", "Dígitos", "Guiones", "Entropía",
                      "Tipo de TLD (IANA)", "Antigüedad del TLD", "Reputación Spamhaus", "Es IP"],
            "Valor": [f["host"], f["host_len"], f["host_dots"], f["host_digits"], f["host_hyphens"], round(f["host_entropy"], 2),
                      f["iana_tag"], f"{f['tld_age']:.0f} años", f["spamhaus_tld_type"], "Sí" if f["IsDomainIP"] else "No"]}).astype(str))

st.divider()
st.caption("Proyecto académico SI709 · Grupo 5 · UPC. El puntaje apoya la decisión del analista; no confirma por sí solo la intención maliciosa.")
