import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig01_literature_datasets.png"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})

rows = [("National and\nglobal maps", "#2F6DB5", [("Fluoride, global", 400000, "> 400,000 measurements"), ("Arsenic, India", 145000, "> 145,000 measurements"), ("Arsenic, global (random forest)", 50000, "> 50,000 data points"), ("Arsenic, global (logistic)", 20000, "~ 20,000 data points"), ("Fluoride, India", 12600, "12,600 measurements"), ("Nitrate, United States", 12082, "12,082 wells"), ("Arsenic, Southeast Asia", 1756, "1,756 data points"), ("Arsenic, Uttar Pradesh", 1473, "1,473 data points")]),
        ("Large-area\nsalinity", "#2E8B57", [("Salinity, parts of India", 20994, "20,994 observations"), ("Salinity, Horn of Africa", 8646, "8,646 boreholes and wells")]),
        ("Aquifer-scale\nsalinity", "#8A6FB0", [("Water quality index, Rajasthan", 772, "772 samples"), ("Salinity, coastal Bangladesh", 539, "539 samples"), ("Salinity, Mekong Delta", 216, "216 samples"), ("Salinity susceptibility, one aquifer", 83, "83 wells")]),
        ("Present\nstudy", "#B5121B", [("Salinity, India", 71555, "71,555 records")])]
fig, ax = plt.subplots(figsize=(6.6, 4.6)); y = 0; yt, yl = [], []
for gname, col, items in rows:
    y0 = y
    for name, v, lab in items:
        ax.plot([30, v], [y, y], color=col, lw=1.2, zorder=2)
        ax.scatter([v], [y], s=40, fc=(col if gname.startswith("Present") else "white"), ec=col, lw=1.4, zorder=3)
        ax.text(v*1.35, y, lab, fontsize=8.5, ha="left", va="center")
        yt.append(y); yl.append(name); y += 1
    ax.text(1.02, (y0 + y - 1)/2, gname, transform=ax.get_yaxis_transform(), fontsize=8.5, ha="left", va="center", linespacing=1.05)
    ax.plot([1.005, 1.005], [y0-0.3, y-0.7], transform=ax.get_yaxis_transform(), color=col, lw=2.0, clip_on=False, solid_capstyle="butt")
    y += 0.6
ax.set_xscale("log"); ax.set_xlim(30, 3e7); ax.set_ylim(y-0.9, -0.7)
ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6]); ax.set_xticklabels(["100", "1,000", "10,000", "100,000", "1,000,000"]); ax.minorticks_off()
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#DDDDDD", lw=0.4, zorder=0)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_xlabel("Size of the dataset (logarithmic scale)")
finish(fig, "Fig1_literature_datasets_v4.png", 6.5)
