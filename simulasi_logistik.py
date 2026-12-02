import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from scipy.integrate import solve_ivp
from core import *
plt.rcParams["axes.unicode_minus"] = False
OUT="output"; os.makedirs(OUT, exist_ok=True)
df = load_data(); yrs=df.Year.values; y=df.Pop_juta.values; P0=y[0]; t0,te=1960,2025
r,K = kalibrasi(df)
print(f"r={r:.5f} K={K:.3f}")
# 1 data
fig,ax=plt.subplots(figsize=(9,4.5)); ax.plot(yrs,y,"o-",ms=3.5,color="tab:blue")
ax.set(xlabel="Tahun",ylabel="Populasi (juta jiwa)",title="Populasi Indonesia 1960-2025 (World Bank)"); ax.grid(True)
fig.tight_layout(); fig.savefig(f"{OUT}/01_data_populasi.png",dpi=120); plt.close(fig)
print("describe:", df.Pop_juta.describe().round(3).to_dict())
gr=np.diff(y)/y[:-1]*100
print("laju tumbuh 1961 %.3f%%, 2025 %.3f%%"%(gr[0],gr[-1]))
# 2 baseline
t,P=euler(P0,r,K,t0,te,1.0); m=metrik(y,P); print("baseline metrik",m)
fig,(a1,a2)=plt.subplots(2,1,figsize=(9,6.5),sharex=True,gridspec_kw={"height_ratios":[3,1.4]})
a1.scatter(yrs,y,s=14,color="blue",label="Data asli (World Bank)"); a1.plot(t,P,"r-",lw=2,label=f"Simulasi Euler (r={r:.4f}, K={K:.1f})")
a1.axhline(K,color="gray",ls=":",label="Kapasitas K"); a1.set(ylabel="Populasi (juta jiwa)",title="Baseline: Data Asli vs Simulasi Logistik (Euler, h = 1 tahun)"); a1.grid(True); a1.legend()
a2.bar(yrs,P-y,color=np.where(P-y>=0,"tab:red","tab:blue")); a2.axhline(0,color="k",lw=.8); a2.set(xlabel="Tahun",ylabel="Galat (juta)"); a2.grid(True)
fig.tight_layout(); fig.savefig(f"{OUT}/02_baseline.png",dpi=120); plt.close(fig)
# 3 step size & metode
Pa=analitik(P0,r,K,np.arange(1960,2026),t0)
fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.5))
hs=[10,5,2,1,0.5,0.1,0.01]; errs=[]
for h in hs:
    tt,PP=euler(P0,r,K,t0,te,h); step=int(round(1/h)) if h<=1 else None
    idx=np.round((np.arange(1960,2026)-t0)/h).astype(int) if h<=1 else None
    ta=tt; Pan=analitik(P0,r,K,tt,t0); errs.append(np.max(np.abs(PP-Pan)))
    if h in (10,5,1,0.1): a1.plot(tt,PP,label=f"Euler h = {h}")
a1.plot(np.arange(1960,2026),Pa,"k--",lw=1,label="Analitik"); a1.set(xlabel="Tahun",ylabel="Populasi (juta)",title="Pengaruh step size h"); a1.grid(True); a1.legend(fontsize=8)
a2.loglog(hs,errs,"o-"); a2.set(xlabel="Step size h (tahun)",ylabel="Galat maks vs analitik (juta jiwa)",title="Galat Euler berbanding lurus dengan h"); a2.grid(True,which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/03_step_size.png",dpi=120); plt.close(fig)
for h,e in zip(hs,errs): print(f"h={h}: galat maks vs analitik = {e:.4f} juta")
# metode
tr,Pr=rk4(P0,r,K,t0,te,1.0)
sol=solve_ivp(lambda tt,P:f_logistic(P,r,K),(t0,te),[P0],t_eval=np.arange(1960,2026),rtol=1e-9,atol=1e-9)
print("RK4 vs analitik maks",np.max(np.abs(Pr-Pa)),"solve_ivp vs analitik maks",np.max(np.abs(sol.y[0]-Pa)))
print("metrik RK4",metrik(y,Pr),"solve_ivp",metrik(y,sol.y[0]),"analitik",metrik(y,Pa),"euler h=0.1",metrik(y,euler(P0,r,K,t0,te,0.1)[1][::10]))
# 4 what-if
fig,(a1,a2)=plt.subplots(1,2,figsize=(12,4.8))
T=2050
tb,Pb=euler(P0,r,K,t0,T,1.0); a1.plot(tb,Pb,"k",lw=2.2,label="Baseline"); a1.scatter(yrs,y,s=8,color="blue",label="Data asli")
res={}
for fac,c in ((0.5,"tab:red"),(0.75,"tab:orange"),(1.25,"tab:green")):
    tt,PP=euler(P0,r*fac,K,t0,T,1.0); a1.plot(tt,PP,color=c,label=f"r x {fac}"); res[("r",fac)]=(PP[2025-1960],PP[-1])
a1.axvline(2025,color="gray",ls=":"); a1.set(xlabel="Tahun",ylabel="Populasi (juta)",title="What-If 1: laju pertumbuhan r"); a1.grid(True); a1.legend()
a2.plot(tb,Pb,"k",lw=2.2,label="Baseline"); a2.scatter(yrs,y,s=8,color="blue",label="Data asli")
for fk,c in ((0.9,"tab:red"),(1.1,"tab:green")):
    tt,PP=euler(P0,r,K*fk,t0,T,1.0); a2.plot(tt,PP,color=c,label=f"K x {fk} ({K*fk:.0f} juta)"); res[("K",fk)]=(PP[2025-1960],PP[-1])
a2.axvline(2025,color="gray",ls=":"); a2.set(xlabel="Tahun",ylabel="Populasi (juta)",title="What-If 2: kapasitas dukung K"); a2.grid(True); a2.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/04_whatif.png",dpi=120); plt.close(fig)
print("baseline 2025 %.2f  2050 %.2f"%(Pb[2025-1960],Pb[-1]))
for k,v in res.items(): print(k,"2025: %.2f  2050: %.2f"%v)
# 5 holdout
cut=2000; dtr=df[df.Year<=cut]; rr,KK=kalibrasi(dtr)
tt,PP=euler(P0,rr,KK,t0,2025,1.0)
tr_m=metrik(dtr.Pop_juta.values,PP[:cut-1960+1]); te_m=metrik(y[cut-1960+1:],PP[cut-1960+1:])
print(f"holdout r={rr:.5f} K={KK:.2f} train {tr_m} test {te_m}")
fig,ax=plt.subplots(figsize=(9,4.5))
ax.scatter(yrs[yrs<=cut],y[yrs<=cut],s=14,color="blue",label=f"Data latih (1960-{cut})"); ax.scatter(yrs[yrs>cut],y[yrs>cut],s=14,color="green",label=f"Data uji ({cut+1}-2025)")
ax.plot(tt,PP,"r-",label=f"Euler dikalibrasi data latih (r={rr:.4f}, K={KK:.0f})"); ax.axvline(cut+.5,color="gray",ls=":")
ax.set(xlabel="Tahun",ylabel="Populasi (juta jiwa)",title="Validasi Holdout: kalibrasi 1960-2000, prediksi 2001-2025"); ax.grid(True); ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/05_holdout.png",dpi=120); plt.close(fig)
import diagram  # menggambar output/00_stock_flow.png
