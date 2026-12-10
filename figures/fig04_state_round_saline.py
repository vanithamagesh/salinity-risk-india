import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig04_state_round_saline.png"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})
from matplotlib.colors import BoundaryNorm, ListedColormap

d = pd.read_csv(DATA_CSV)
d["round"] = d.year.astype(str) + np.where(d.season == "post-monsoon", " post", "")
rounds = ["2019", "2020", "2021", "2022", "2023", "2024", "2024 post"]
tot = d.groupby("state").saline.agg(["mean", "size"]); tot = tot[tot["size"] >= 500].sort_values("mean", ascending=False)
g = d[d.state.isin(tot.index)].groupby(["state", "round"]).saline.agg(["mean", "size"]).reset_index()
share = g.pivot(index="state", columns="round", values="mean").reindex(index=tot.index, columns=rounds) * 100
cnt = g.pivot(index="state", columns="round", values="size").reindex(index=tot.index, columns=rounds)
share = share.where(cnt >= 20)
share["All rounds"] = tot["mean"] * 100
print(share.round(1).to_string()); print("states:", len(share))
bounds = [0, 1, 5, 10, 20, 40, 100.01]; cols = ["#FFF7C2", "#FEDD7F", "#FDAE4B", "#F9692C", "#DB1F26", "#8E0A26"]
cmap = ListedColormap(cols); norm = BoundaryNorm(bounds, cmap.N)
fig, ax = plt.subplots(figsize=(6.4, 0.27 * len(share) + 1.3))
M = share.values
ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v >= 20 else "black")
        else:
            ax.text(j, i, "–", ha="center", va="center", fontsize=7.5, color="#888888")
ax.axvline(len(rounds) - 0.5, color="black", lw=0.8)
ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(["2019", "2020", "2021", "2022", "2023", "2024", "2024\npost", "All\nrounds"], linespacing=1.0)
ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(share.index)
ax.tick_params(length=0); ax.xaxis.tick_top()
for sp in ax.spines.values(): sp.set_linewidth(0.6)
ax.set_xticks(np.arange(-0.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-0.5, M.shape[0]), minor=True)
ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)
ax.set_xlabel("Sampling round (pre-monsoon unless marked post-monsoon); cells show saline records (%)", labelpad=6)
finish(fig, "Fig4_state_round_saline_v1.png", 6.5)
