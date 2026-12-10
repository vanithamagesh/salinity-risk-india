import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig05_classifier_partitions.png"
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5})

cm = pd.read_csv(DD + "/cv_metrics.csv")
cm["model"] = cm.model.replace({"XGBoost": "Extreme gradient boosting"})
order = cm[cm.subset == "All India"].groupby("model").auc.mean().sort_values(ascending=False).index.tolist()
colors = {"Gradient boosting": "#1F5FA8", "Neural network": "#6A51A3", "Random forest": "#2E8B57", "Logistic regression": "#8C8C8C", "Extreme gradient boosting": "#D1782A"}
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8), gridspec_kw={"hspace": 0.18, "wspace": 0.10}, sharey="row")
rng = np.random.default_rng(1)
for col, (sub, title) in enumerate([("All India", "All wells"), ("Coastal belt (within 100 km)", "Coastal belt")]):
    for row, met in enumerate(["auc", "brier"]):
        ax = axs[row, col]
        for i, m in enumerate(order):
            v = cm[(cm.subset == sub) & (cm.model == m)][met].values
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=colors[m], alpha=0.75, linewidths=0, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="black", lw=1.4, zorder=4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([m.replace("Extreme gradient boosting", "Extreme\ngradient\nboosting").replace("Logistic regression", "Logistic\nregression").replace("Gradient boosting", "Gradient\nboosting").replace("Neural network", "Neural\nnetwork").replace("Random forest", "Random\nforest") for m in order] if row == 1 else [], fontsize=8, linespacing=1.0)
        ax.grid(axis="y", color="#E3E3E3", lw=0.4, zorder=0); ax.set_xlim(-0.6, len(order) - 0.4)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if col == 0: ax.set_ylabel("AUC (higher is better)" if met == "auc" else "Brier score (lower is better)")
        if row == 0: ax.set_title(title, fontsize=9, loc="left")
        ax.text(-0.06 if col == 0 else -0.02, 1.02, "(" + "abcd"[row * 2 + col] + ")", transform=ax.transAxes, fontsize=10, ha="right", va="bottom")
finish(fig, "Fig5_classifier_partitions_v1.png", 7.0)
