import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig07_risk_map.png"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5})
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

r = pd.read_csv(DD + "/risk_wells.csv"); r["width"] = r.risk_p95 - r.risk_p05
H = 3.4
wins = {"b": ("Gujarat", (68.4, 73.4, 20.5, 20.5 + H)), "c": ("Krishna delta", (79.5, 82.2, 14.8, 14.8 + H)), "d": ("Southern Tamil Nadu", (77.4, 80.4, 8.0, 8.0 + H))}
wr = [(x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2)) for _, (x0, x1, y0, y1) in wins.values()]
fig = plt.figure(figsize=(7.2, 7.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], width_ratios=wr, hspace=0.22, wspace=0.30)
A = fig.add_subplot(gs[0, :])
land_patch(A, (67.6, 93.6, 6.6, 24.6), fc="#F7F6F2")
cls = {"low": ("#BDBDBD", 3, "Low (below 0.10)"), "moderate": ("#F08A3E", 7, "Moderate (0.10 to 0.50)"), "high": ("#A50F2D", 14, "High (above 0.50)")}
for k, z in (("low", 3), ("moderate", 4), ("high", 5)):
    q = r[r.risk_class == k]; c, s, lab = cls[k]
    A.scatter(q.lon, q.lat, s=s, c=c, linewidths=0 if k == "low" else 0.15, edgecolors="#333333", zorder=z, rasterized=True)
hand = [Line2D([], [], ls="", marker="o", ms=np.sqrt(cls[k][1]) + 1.5, mfc=cls[k][0], mec="#333333", mew=0.3, label=f"{cls[k][2]}: {int((r.risk_class == k).sum()):,} wells") for k in ("low", "moderate", "high")]
A.legend(handles=hand, loc="upper right", title="Risk class", title_fontsize=8.5, frameon=True, facecolor="white", edgecolor="#999999", framealpha=0.95, fancybox=False, borderpad=0.5).get_frame().set_linewidth(0.4)
geo_ticks(A, [70, 75, 80, 85, 90], [10, 15, 20])
lab_pos = {"b": "right", "c": "right", "d": "right"}
for L, (name, (x0, x1, y0, y1)) in wins.items():
    A.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#222222", lw=0.8, zorder=6))
    A.text(x1 + 0.25, y1 - 0.1, f"({L})", fontsize=9, ha="left", va="top", zorder=7)
A.text(0.012, 0.03, "(a)", transform=A.transAxes, fontsize=10, ha="left", va="bottom")
norm = Normalize(0, 0.8); cmap = plt.get_cmap("YlOrRd")
def size_of(w): return 4 + 70 * np.clip(w, 0, 0.8)
for i, (L, (name, (x0, x1, y0, y1))) in enumerate(wins.items()):
    ax = fig.add_subplot(gs[1, i]); land_patch(ax, (x0, x1, y0, y1), fc="#F7F6F2")
    q = r[r.lon.between(x0, x1) & r.lat.between(y0, y1)].sort_values("risk_mean")
    ax.scatter(q.lon, q.lat, c=q.risk_mean, cmap=cmap, norm=norm, s=size_of(q.width), linewidths=0.25, edgecolors="#333333", alpha=0.95, zorder=3, rasterized=True)
    xt = np.arange(np.ceil(x0), np.floor(x1) + 0.01, 2 if x1 - x0 > 4 else 1).astype(int); yt = np.arange(np.ceil(y0), np.floor(y1) + 0.01, 1).astype(int)
    ax.set_xticks(xt); ax.set_xticklabels([f"{v}°E" for v in xt]); ax.set_yticks(yt); ax.set_yticklabels([f"{v}°N" for v in yt]); ax.tick_params(length=2.5)
    ax.set_title(f"({L}) {name}\n{len(q):,} wells: {int((q.risk_class == 'high').sum())} high, {int((q.risk_class == 'moderate').sum())} moderate", fontsize=8.5, loc="left", pad=4, linespacing=1.15)
cax = fig.add_axes([0.10, 0.045, 0.36, 0.014]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend="max", ticks=[0, 0.2, 0.4, 0.6, 0.8])
cb.set_label("Mean probability of EC above 3000 µS/cm (b to d)", fontsize=8.5); cb.ax.tick_params(labelsize=8, length=2); cb.outline.set_linewidth(0.4)
sax = fig.add_axes([0.56, 0.015, 0.40, 0.065]); sax.axis("off")
for j, wv in enumerate([0.05, 0.2, 0.4, 0.6]):
    sax.scatter([0.06 + j * 0.25], [0.66], s=size_of(wv), c="white", edgecolors="#333333", linewidths=0.6)
    sax.text(0.06 + j * 0.25 + 0.05, 0.66, f"{wv:.2f}", fontsize=8, va="center")
sax.set_xlim(0, 1); sax.set_ylim(0, 1); sax.text(0.5, 0.02, "Width of the 5th to 95th percentile range (b to d)", fontsize=8.5, ha="center", va="bottom")
fig.subplots_adjust(left=0.07, right=0.985, top=0.985, bottom=0.14)
finish(fig, "Fig7_risk_map_v4.png", 7.2)
