import os, json, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

QUICK_TEST = False
N_SPLITS = 30
SEED = 2026
COAST_BELT_KM = 100
EAST_STATES = ["Tamil Nadu", "Puducherry", "Andhra Pradesh", "Odisha", "West Bengal"]
NB_FEATS = ["nb_log_ec", "nb_log_ec_idw", "nb_log_ec_max", "nb_saline_share", "nb_dist_km", "nb_dist5_km"]
FRACTIONS = np.round(np.arange(0, 1.0001, 0.01), 2)
if QUICK_TEST:
    N_SPLITS = 2

def get_out_dir():
    try:
        from google.colab import drive
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        out = "/content/drive/MyDrive/salinity_risk_v2"
    except Exception:
        out = "salinity_risk_v2_out"
    if QUICK_TEST:
        out += "_quicktest"
    if not os.path.exists(os.path.join(out, "model_table.csv")):
        raise SystemExit(f"model_table.csv not found in {out}. Run salinity_risk_mc_v2 first.")
    return out


def neighbour_features(df, ref_rows, q_lat, q_lon, q_keys):

    from scipy.spatial import cKDTree
    ref = df.iloc[ref_rows]
    agg = ref.groupby("well_key").agg(lat=("lat", "first"), lon=("lon", "first"),
                                      log_ec=("log_ec", "mean"), sal=("saline", "mean"))

    def xyz(la, lo):
        la, lo = np.radians(np.asarray(la, float)), np.radians(np.asarray(lo, float))
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6371.0

    k = min(11, len(agg))
    dist, idx = cKDTree(xyz(agg["lat"], agg["lon"])).query(xyz(q_lat, q_lon), k=k)
    own = agg.index.to_numpy(dtype=object)[idx] == np.asarray(q_keys, dtype=object)[:, None]
    order = np.argsort(own, axis=1, kind="stable")
    dist = np.take_along_axis(dist, order, 1)[:, :k - 1]
    idx = np.take_along_axis(idx, order, 1)[:, :k - 1]
    log_ec = agg["log_ec"].values[idx]; sal = agg["sal"].values[idx]
    w = 1.0 / (dist + 1.0)
    return np.c_[log_ec[:, :5].mean(1), (log_ec * w).sum(1) / w.sum(1), log_ec[:, :5].max(1),
                 sal.mean(1), dist[:, 0], dist[:, min(4, dist.shape[1] - 1)]]

def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[np.argmax(f1[:-1])]) if len(th) else 0.5

def prf(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)

def capture_curve(y, p):

    order = np.argsort(-p, kind="stable"); cum = np.cumsum(y[order]) / max(y.sum(), 1)
    k = np.clip(np.round(FRACTIONS * len(y)).astype(int), 0, len(y))
    return np.where(k > 0, cum[np.clip(k - 1, 0, len(y) - 1)], 0.0)


def run(out_dir):
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    df = pd.read_csv(os.path.join(out_dir, "model_table.csv"))
    feats = [f for f in json.load(open(os.path.join(out_dir, "run_info.json")))["inputs"] if f not in NB_FEATS]
    print(len(df), "records | inputs:", feats, "+ neighbour inputs")

    t = df["year"] + 0.5 * df["post_monsoon"]
    o = df.assign(t=t).sort_values(["well_key", "t"])
    prev = o.groupby("well_key")["saline"].shift(1); prev_t = o.groupby("well_key")["t"].shift(1)
    prev[~(o["t"] > prev_t)] = np.nan
    df["prev_saline"] = prev.reindex(df.index)

    Xb = df[feats].values.astype(float); y = df["saline"].values; groups = df["well_key"].to_numpy(dtype=object)
    subsets = {"All India": np.ones(len(df), bool),
               f"Coastal belt (within {COAST_BELT_KM} km)": (df["coast_km"] <= COAST_BELT_KM).values,
               "East coast states": df["state"].isin(EAST_STATES).values}
    has_prev = df["prev_saline"].notna().values; prev_v = df["prev_saline"].fillna(0).values.astype(int)
    rows, curves, calib = [], {s: [] for s in subsets}, []
    for s in range(N_SPLITS):
        t0 = time.time()
        trva, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED + s).split(Xb, y, groups))
        tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=SEED + 500 + s).split(Xb[trva], y[trva], groups[trva]))
        tr, va = trva[tr], trva[va]
        X = np.c_[Xb, neighbour_features(df, tr, df["lat"].values, df["lon"].values, groups)]
        model = HistGradientBoostingClassifier(max_iter=80 if QUICK_TEST else 400, learning_rate=0.06,
                                               class_weight="balanced", random_state=SEED + s).fit(X[tr], y[tr])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(model.predict_proba(X[va])[:, 1], y[va])
        thr = best_threshold(y[va], iso.predict(model.predict_proba(X[va])[:, 1]))
        p = iso.predict(model.predict_proba(X[te])[:, 1])
        for name, mask in subsets.items():
            m = mask[te]; yt, pt = y[te][m], p[m]
            cc = capture_curve(yt, pt); curves[name].append(cc)
            r = {"split": s, "subset": name, "n": int(m.sum()), "n_saline": int(yt.sum()),
                 "capture_top5": cc[5], "capture_top10": cc[10], "capture_top20": cc[20],
                 "lift_top10": cc[10] / 0.10}

            h = m & has_prev[te]
            if h.sum() and y[te][h].sum():
                r["n_with_previous_test"] = int(h.sum())
                r["rule_precision"], r["rule_sensitivity"], r["rule_f1"] = prf(y[te][h], prev_v[te][h])
                r["model_precision"], r["model_sensitivity"], r["model_f1"] = prf(y[te][h], (p[h] >= thr).astype(int))
            rows.append(r)

        q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        calib.append(pd.DataFrame({"split": s, "group": q, "p": p, "y": y[te]}).groupby(["split", "group"], as_index=False).agg(predicted=("p", "mean"), observed=("y", "mean")))
        print(f"  split {s + 1} of {N_SPLITS} done in {time.time() - t0:.0f} s", flush=True)
    per_split = pd.DataFrame(rows); per_split.to_csv(os.path.join(out_dir, "extras_per_split.csv"), index=False)
    out = []
    for name, g in per_split.groupby("subset"):
        r = {"subset": name}
        for c in [c for c in per_split.columns if c not in ("split", "subset")]:
            v = g[c].dropna().values
            if len(v):
                r[c] = v.mean(); r[c + "_lo"] = np.percentile(v, 2.5); r[c + "_hi"] = np.percentile(v, 97.5)
        out.append(r)
    summ = pd.DataFrame(out); summ.to_csv(os.path.join(out_dir, "extras_summary.csv"), index=False)
    cur = pd.DataFrame({"share_checked": FRACTIONS})
    for name in subsets:
        a = np.array(curves[name]); cur[name] = a.mean(0); cur[name + "_lo"] = np.percentile(a, 2.5, 0); cur[name + "_hi"] = np.percentile(a, 97.5, 0)
    cur.to_csv(os.path.join(out_dir, "capture_curve.csv"), index=False)
    cal = pd.concat(calib).groupby("group", as_index=False).agg(predicted=("predicted", "mean"), observed=("observed", "mean"))
    cal.to_csv(os.path.join(out_dir, "calibration_groups.csv"), index=False)
    return summ, cur, cal


def figures(cur, cal, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
                         "ytick.color": "black", "axes.edgecolor": "black", "savefig.dpi": 600, "savefig.bbox": "tight"})
    x = cur["share_checked"] * 100; a = "All India"
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.fill_between(x, cur[a + "_lo"] * 100, cur[a + "_hi"] * 100, color="#aec7e8", alpha=0.7)
    ax.plot(x, cur[a] * 100, color="#1f77b4")
    ax.plot([0, 100], [0, 100], color="grey", ls="--")
    ax.text(50, 86, "Model ranking", ha="left", va="top")
    ax.text(70, 64, "Random order", ha="left", va="top")
    v = float(cur.loc[cur["share_checked"] == 0.10, a].iloc[0]) * 100
    ax.plot([10, 10], [0, v], color="#d62728", lw=0.8); ax.plot([0, 10], [v, v], color="#d62728", lw=0.8); ax.plot(10, v, "o", color="#d62728", ms=3)
    ax.text(97, 5, f"Checking the top 10 % of wells\nfinds {v:.0f} % of the saline wells", ha="right", va="bottom")
    ax.set_xlabel("Wells checked, highest risk first (%)"); ax.set_ylabel("Saline wells found (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    fig.savefig(os.path.join(out_dir, "fig_capture_curve_v1.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.0, 2.8)); m = max(cal["predicted"].max(), cal["observed"].max()) * 1.08
    ax.plot([0, m], [0, m], color="grey", ls="--", label="Perfect agreement")
    ax.plot(cal["predicted"], cal["observed"], "o-", color="#2ca02c", ms=3, label="Model")
    ax.set_xlabel("Predicted probability of salinity"); ax.set_ylabel("Observed share of saline records"); ax.legend(frameon=False)
    fig.savefig(os.path.join(out_dir, "fig_calibration_v1.png")); plt.close(fig)

def main():
    out_dir = get_out_dir(); print("Folder:", out_dir)
    summ, cur, cal = run(out_dir)
    figures(cur, cal, out_dir)
    show = [c for c in ["subset", "capture_top5", "capture_top10", "capture_top20", "lift_top10", "n_with_previous_test",
                        "rule_f1", "model_f1", "rule_precision", "model_precision", "rule_sensitivity", "model_sensitivity"] if c in summ.columns]
    print(summ[show].round(3).to_string(index=False))
    print("Finished. New files: extras_summary.csv, extras_per_split.csv, capture_curve.csv, calibration_groups.csv, two figures")

if __name__ == "__main__":
    main()
