# TA-07 Simulasi Sistem Dinamik: Pertumbuhan Populasi Indonesia (Model Logistik)
Daegal Fauzan Kadafi (301240005) - Praktikum Pemodelan dan Simulasi

Model: `dP/dt = r P (1 - P/K)`, diselesaikan dengan metode Euler (dibandingkan RK4 dan SciPy `solve_ivp`),
dikalibrasi ke data populasi Indonesia 1960-2025 (World Bank WDI via FRED, seri POPTOTIDA647NWDB).
Hasil kalibrasi: r = 0,0392 per tahun, K = 351,6 juta jiwa, R2 = 0,9998.

## Isi
- `TA07_ModSim_301240005_DaegalFauzanKadafi.ipynb` : notebook (model, kalibrasi, baseline vs data, step size, what-if, holdout)
- `app.py` + `core.py` : aplikasi web Streamlit
- `simulasi_logistik.py` : skrip pembuat semua gambar di folder `output/`
- `data/population_indonesia.csv` : dataset (Year, Population)

## Menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```
