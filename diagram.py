import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
fig, ax = plt.subplots(figsize=(9.5, 5)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
def arr(p, q, c="black", rad=0, lw=1.6, ms=16):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c))
# stock
ax.add_patch(Rectangle((5.6, 1.5), 2.6, 1.3, fc="#dbe9ff", ec="black", lw=2.5))
ax.text(6.9, 2.15, "STOCK\nPopulasi  P(t)", ha="center", va="center", fontsize=12, fontweight="bold")
# source cloud
ax.text(0.9, 2.15, "(sumber)", ha="center", va="center", fontsize=10, style="italic")
arr((1.5, 2.15), (5.6, 2.15), c="tab:green", lw=3.5, ms=24)
# valve
ax.add_patch(Polygon([[3.35, 2.45], [3.35, 1.85], [3.85, 2.15]], fc="tab:green", ec="black"))
ax.add_patch(Polygon([[4.35, 2.45], [4.35, 1.85], [3.85, 2.15]], fc="tab:green", ec="black"))
ax.text(3.6, 1.35, "FLOW: pertumbuhan neto\n$dP/dt = r\\,P\\,(1-P/K)$", ha="center", va="top", fontsize=11, color="darkgreen")
# parameters
ax.text(2.3, 4.5, "r  (laju pertumbuhan)", ha="center", fontsize=11); arr((2.7, 4.3), (3.45, 2.6), rad=-0.15)
ax.text(5.0, 4.5, "K  (kapasitas dukung)", ha="center", fontsize=11); arr((4.7, 4.3), (4.1, 2.6), rad=0.15)
# feedback P -> flow
arr((6.9, 2.8), (4.2, 2.55), c="tab:red", rad=0.5, lw=1.8)
ax.text(6.9, 4.0, "Umpan balik: P memengaruhi\nlaju pertumbuhannya sendiri", ha="center", fontsize=10, color="tab:red")
ax.text(5.9, 3.45, "+ (via r·P)  /  − (via 1−P/K)", ha="center", fontsize=9, color="tab:red")
ax.text(5.0, 0.3, "Saat P kecil: loop positif dominan (pertumbuhan eksponensial).  Saat P → K: loop negatif dominan (pertumbuhan melambat).", ha="center", fontsize=9)
fig.savefig("output/00_stock_flow.png", dpi=130, bbox_inches="tight")
