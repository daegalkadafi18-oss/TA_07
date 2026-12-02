"""Simulator Digital Pertumbuhan Populasi Indonesia (Model Logistik) - TA-07
Daegal Fauzan Kadafi (301240005). Jalankan: streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from core import load_data, euler, rk4, analitik, metrik, kalibrasi, f_logistic

st.set_page_config(page_title="Simulator Populasi Indonesia", layout="wide")
st.title("Simulator Pertumbuhan Populasi Indonesia (Model Logistik)")
st.caption("TA-07 Pemodelan dan Simulasi | Daegal Fauzan Kadafi (301240005) | Data: World Bank WDI via FRED")

@st.cache_data
def get_data():
    return load_data("data/population_indonesia.csv")

df = get_data()
y = df["Pop_juta"].values
yrs = df["Year"].values
t0, t_end = int(yrs[0]), int(yrs[-1])
P0 = float(y[0])

@st.cache_data
def get_kalibrasi(h):
    return kalibrasi(df, h=h)

with st.sidebar:
    st.header("Pengaturan")
    metode = st.selectbox("Metode numerik", ["Euler", "RK4", "SciPy solve_ivp"])
    h = st.select_slider("Step size h (tahun)", options=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0], value=1.0)
    r_opt, K_opt = get_kalibrasi(1.0)
    st.markdown(f"Hasil kalibrasi Euler (h = 1): **r = {r_opt:.4f}**, **K = {K_opt:.1f} juta**")
    use_opt = st.checkbox("Pakai parameter hasil kalibrasi", value=True)
    r = st.slider("Laju pertumbuhan r (per tahun)", 0.005, 0.10, float(round(r_opt, 4)), 0.0005, format="%.4f", disabled=use_opt)
    K = st.slider("Kapasitas dukung K (juta jiwa)", 290.0, 600.0, float(round(K_opt, 1)), 1.0, disabled=use_opt)
    if use_opt:
        r, K = r_opt, K_opt
    T_end = st.slider("Simulasi sampai tahun", 2025, 2100, 2050)
    st.header("Skenario What-If")
    fr = st.slider("Faktor r skenario (x)", 0.25, 1.5, 0.5, 0.05)
    fk = st.slider("Faktor K skenario (x)", 0.7, 1.3, 1.0, 0.05)

def simulasi(r_, K_, t_end_):
    if metode == "Euler":
        return euler(P0, r_, K_, t0, t_end_, h)
    if metode == "RK4":
        return rk4(P0, r_, K_, t0, t_end_, h)
    n = int(round((t_end_ - t0) / h)); t = t0 + h * np.arange(n + 1)
    s = solve_ivp(lambda tt, P: f_logistic(P, r_, K_), (t0, t_end_), [P0], t_eval=t, rtol=1e-8, atol=1e-8)
    return s.t, s.y[0]

tb, Pb = simulasi(r, K, T_end)
ts, Ps = simulasi(r * fr, K * fk, T_end)

# metrik terhadap data (hanya titik tahun data)
idx = np.round((yrs - t0) / h).astype(int)
ok = idx < len(Pb)
rmse, mape, r2 = metrik(y[ok], Pb[idx[ok]])

c1, c2, c3, c4 = st.columns(4)
c1.metric("RMSE (juta jiwa)", f"{rmse:.2f}")
c2.metric("MAPE (%)", f"{mape:.2f}")
c3.metric("R²", f"{r2:.4f}")
c4.metric(f"Populasi {T_end} (baseline)", f"{Pb[-1]:.1f} juta")

tab1, tab2, tab3 = st.tabs(["Baseline vs Data", "What-If", "Pengaruh step size h"])
with tab1:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.scatter(yrs, y, s=14, color="blue", label="Data asli (World Bank)")
    ax.plot(tb, Pb, "r-", lw=2, label=f"Simulasi {metode} (h={h})")
    ax.axhline(K, color="gray", ls=":", label=f"K = {K:.0f}")
    ax.set(xlabel="Tahun", ylabel="Populasi (juta jiwa)"); ax.grid(True); ax.legend()
    st.pyplot(fig)
    st.markdown("Persamaan: dP/dt = r·P·(1 − P/K). Stock = populasi P; flow = pertumbuhan neto; umpan balik negatif lewat faktor (1 − P/K).")
with tab2:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.scatter(yrs, y, s=10, color="blue", label="Data asli")
    ax.plot(tb, Pb, "k", lw=2.2, label="Baseline")
    ax.plot(ts, Ps, "tab:red", lw=2, label=f"Skenario: r x {fr}, K x {fk}")
    ax.axvline(2025, color="gray", ls=":")
    ax.set(xlabel="Tahun", ylabel="Populasi (juta jiwa)"); ax.grid(True); ax.legend()
    st.pyplot(fig)
    sel = Ps[-1] - Pb[-1]
    st.info(f"Pada {T_end}: baseline {Pb[-1]:.1f} juta jiwa, skenario {Ps[-1]:.1f} juta jiwa (selisih {sel:+.1f} juta jiwa).")
with tab3:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for hh in (5.0, 1.0, 0.1):
        th, Ph = euler(P0, r, K, t0, T_end, hh); ax.plot(th, Ph, label=f"Euler h = {hh}")
    tt = np.linspace(t0, T_end, 400); ax.plot(tt, analitik(P0, r, K, tt, t0), "k--", lw=1, label="Solusi analitik")
    ax.set(xlabel="Tahun", ylabel="Populasi (juta jiwa)"); ax.grid(True); ax.legend()
    st.pyplot(fig)
    st.caption("Semakin kecil h, kurva Euler semakin mendekati solusi analitik (galat Euler sebanding dengan h).")

hasil = pd.DataFrame({"Tahun": tb, "Baseline (juta)": Pb})
st.download_button("Unduh hasil simulasi (CSV)", hasil.to_csv(index=False).encode(), "hasil_simulasi.csv", "text/csv")
