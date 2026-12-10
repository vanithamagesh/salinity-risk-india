import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig03_wells_map.png"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Patch

d = pd.read_csv(DATA_CSV)
box = (67.3, 98.2, 6.2, 37.3)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 4.2), gridspec_kw={"wspace": 0.05})
for ax in axs: land_patch(ax, box)
a, b = axs
ns = d[d.saline == 0]; s = d[d.saline == 1]
a.scatter(ns.lon, ns.lat, s=0.5, c="#6F8FB3", linewidths=0, alpha=0.55, zorder=3, rasterized=True)
a.scatter(s.lon, s.lat, s=1.6, c="#C8102E", linewidths=0, alpha=0.9, zorder=4, rasterized=True)
h1 = a.scatter([], [], s=12, c="#6F8FB3", linewidths=0, label="EC up to 3000 µS/cm"); h2 = a.scatter([], [], s=12, c="#C8102E", linewidths=0, label="EC above 3000 µS/cm")
a.legend(handles=[h1, h2], loc="upper right", frameon=True, facecolor="white", edgecolor="#999999", framealpha=0.95, borderpad=0.4, handletextpad=0.2, fancybox=False).get_frame().set_linewidth(0.4)
cs = 0.5; gx = np.floor(d.lon/cs)*cs; gy = np.floor(d.lat/cs)*cs
g = d.groupby([gx, gy]).saline.agg(["mean", "size"]).reset_index(); g.columns = ["x", "y", "share", "n"]; g = g[g.n >= 5]
bounds = [0, 1, 5, 10, 20, 40, 100.01]; cols = ["#FFF7C2", "#FEDD7F", "#FDAE4B", "#F9692C", "#DB1F26", "#8E0A26"]
for _, r in g.iterrows():
    k = int(np.searchsorted(bounds, r.share*100, side="right") - 1); k = min(k, 5)
    b.add_patch(Rectangle((r.x, r.y), cs, cs, fc=cols[k], ec="none", zorder=3))
labs = ["below 1", "1 to 5", "5 to 10", "10 to 20", "20 to 40", "above 40"]
lg = b.legend(handles=[Patch(fc=c, ec="#666666", lw=0.3, label=l) for c, l in zip(cols, labs)], title="Saline records (%)", loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#999999", framealpha=0.95, fancybox=False, borderpad=0.4, columnspacing=0.8, handlelength=1.1, handletextpad=0.4, title_fontsize=8.5)
lg.get_frame().set_linewidth(0.4)
geo_ticks(a, [70, 80, 90], [10, 20, 30]); geo_ticks(b, [70, 80, 90], [10, 20, 30], labely=False)
for ax, L in zip(axs, "ab"): ax.text(0.03, 0.035, f"({L})", transform=ax.transAxes, fontsize=10, ha="left", va="bottom")
finish(fig, "Fig3_wells_map_v3.png", 6.5)
