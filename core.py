"""Fungsi inti simulasi logistik (dipakai notebook, skrip, dan app Streamlit)."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp

def load_data(path="data/population_indonesia.csv"):
    df = pd.read_csv(path)
    df["Pop_juta"] = df["Population"] / 1e6
    return df

def f_logistic(P, r, K):
    return r * P * (1 - P / K)

def euler(P0, r, K, t0, t_end, h):
    """Metode Euler: P_{n+1} = P_n + h * f(P_n)."""
    n = int(round((t_end - t0) / h))
    t = t0 + h * np.arange(n + 1)
    P = np.zeros(n + 1); P[0] = P0
    for i in range(n):
        P[i+1] = P[i] + h * f_logistic(P[i], r, K)
    return t, P

def rk4(P0, r, K, t0, t_end, h):
    n = int(round((t_end - t0) / h))
    t = t0 + h * np.arange(n + 1)
    P = np.zeros(n + 1); P[0] = P0
    for i in range(n):
        k1 = f_logistic(P[i], r, K); k2 = f_logistic(P[i]+h*k1/2, r, K)
        k3 = f_logistic(P[i]+h*k2/2, r, K); k4 = f_logistic(P[i]+h*k3, r, K)
        P[i+1] = P[i] + h*(k1+2*k2+2*k3+k4)/6
    return t, P

def analitik(P0, r, K, t, t0):
    return K / (1 + ((K - P0) / P0) * np.exp(-r * (t - t0)))

def metrik(y, yhat):
    err = y - yhat
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / y)) * 100)
    r2 = float(1 - np.sum(err**2) / np.sum((y - y.mean())**2))
    return rmse, mape, r2

def kalibrasi(df, h=1.0, p0=(0.03, 350.0)):
    """Cari r dan K yang meminimalkan galat kuadrat simulasi Euler terhadap data (juta jiwa)."""
    t0, t_end = df["Year"].iloc[0], df["Year"].iloc[-1]
    P0 = df["Pop_juta"].iloc[0]
    idx = np.round((df["Year"].values - t0) / h).astype(int)
    def resid(p):
        _, P = euler(P0, p[0], p[1], t0, t_end, h)
        return P[idx] - df["Pop_juta"].values
    res = least_squares(resid, p0, bounds=([1e-4, df["Pop_juta"].max()*1.001], [1.0, 5000.0]))
    return res.x[0], res.x[1]
