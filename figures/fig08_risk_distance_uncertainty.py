import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig08_risk_distance_uncertainty.png"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})

r = pd.read_csv(DD + "/risk_wells.csv"); r["width"] = r.risk_p95 - r.risk_p05
bins = [0, 10, 25, 50, 100.01]; r["band"] = pd.cut(r.coast_km, bins, right=False, labels=["0–10", "10–25", "25–50", "50–100"])
g = r.groupby("band", observed=True).agg(risk=("risk_mean", "mean"), obs=("observed_saline_share", "mean"), n=("risk_mean", "size"))
bb = np.arange(0, 0.85, 0.05); r["rb"] = pd.cut(r.risk_mean, bb); med = r.groupby("rb", observed=True).agg(c=("risk_mean", "median"), w=("width", "median"), n=("width", "size")); med = med[med.n >= 15]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1.15]})
x = np.arange(len(g))
a.bar(x, g.risk, width=0.55, color="#E3874F", ec="#333333", lw=0.5, zorder=3, label="Mean simulated risk")
a.plot(x, g.obs, "o", ms=6, mfc="white", mec="#1F5FA8", mew=1.3, zorder=4, label="Observed saline share")
a.set_xticks(x); a.set_xticklabels([f"{i}\n({n:,})" for i, n in zip(g.index, g.n)], linespacing=1.1); a.set_xlabel("Distance to the sea (km) and number of wells")
a.set_ylabel("Mean value per well"); a.set_ylim(0, 0.13); a.set_xlim(-0.6, len(g)-0.4); a.grid(axis="y", color="#DDDDDD", lw=0.4, zorder=0)
a.legend(loc="upper right", frameon=False, handlelength=1.2)
for sp in ("top", "right"): a.spines[sp].set_visible(False)
cl = {"low": "#C9C9C9", "moderate": "#E3874F", "high": "#A50F2D"}
for k, lab in (("low", "Low"), ("moderate", "Moderate"), ("high", "High")):
    q = r[r.risk_class == k]; b.scatter(q.risk_mean, q.width, s=3, c=cl[k], alpha=0.55, linewidths=0, zorder=2, rasterized=True, label=lab)
b.plot(med.c, med.w, color="black", lw=1.2, zorder=4, label="Median width")
b.axvline(0.10, color="#555555", lw=0.6, ls=":", zorder=1); b.axvline(0.50, color="#555555", lw=0.6, ls=":", zorder=1)
b.set_xlim(0, 0.85); b.set_ylim(0, 0.9); b.set_xlabel("Mean simulated risk"); b.set_ylabel("Width of 5th–95th percentile range")
b.grid(True, color="#E5E5E5", lw=0.4, zorder=0)
for sp in ("top", "right"): b.spines[sp].set_visible(False)
b.legend(loc="upper left", frameon=False, markerscale=3, handlelength=1.2, title="Risk class", title_fontsize=8.5)
for ax, L in zip((a, b), "ab"): ax.text(-0.17 if L == "a" else -0.15, 1.03, f"({L})", transform=ax.transAxes, fontsize=10, ha="left", va="bottom")
finish(fig, "Fig6_risk_distance_uncertainty_v3.png", 6.5)
