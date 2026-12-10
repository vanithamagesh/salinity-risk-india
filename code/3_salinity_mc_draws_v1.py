import os, json, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

QUICK_TEST = False
SEED = 2026
N_BOOT = 20
DRAWS_PER_MODEL = 100
RAIN_NOISE = 0.10
COAST_BELT_KM = 100
NB_FEATS = ["nb_log_ec", "nb_log_ec_idw", "nb_log_ec_max", "nb_saline_share", "nb_dist_km", "nb_dist5_km"]
if QUICK_TEST:
    N_BOOT, DRAWS_PER_MODEL = 2, 10

def get_dirs():
    try:
        from google.colab import drive
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        src = "/content/drive/MyDrive/salinity_risk_v2"
    except Exception:
        src = "salinity_risk_v2_out"
    for f in ["model_table.csv", "rain_annual.csv", "run_info.json"]:
        if not os.path.exists(os.path.join(src, f)):
            raise SystemExit(f"{f} not found in {src}. Run salinity_risk_mc_v2 first.")
    out = os.path.join(src, "mc_draws_v1_quicktest" if QUICK_TEST else "mc_draws_v1")
    os.makedirs(out, exist_ok=True)
    return src, out


def unique_wells(df):
    return df.groupby("well_key", as_index=False).agg(lat=("lat", "first"), lon=("lon", "first"))

def fill_from_nearest(wells, values):
    from scipy.spatial import cKDTree
    values = np.asarray(values, dtype=float).copy()
    ok = np.isfinite(values)
    if ok.all() or not ok.any():
        return values
    pts = np.c_[wells["lat"].values, wells["lon"].values]
    _, idx = cKDTree(pts[ok]).query(pts[~ok])
    values[~ok] = values[ok][idx]
    return values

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

def fit_calibrated(Xtr, ytr, Xva, yva, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    model = HistGradientBoostingClassifier(max_iter=80 if QUICK_TEST else 400, learning_rate=0.06,
                                           class_weight="balanced", random_state=seed).fit(Xtr, ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(model.predict_proba(Xva)[:, 1], yva)
    return model, iso

def predict_cal(model, iso, X):
    return iso.predict(model.predict_proba(X)[:, 1])


def load_inputs(src):
    df = pd.read_csv(os.path.join(src, "model_table.csv"))
    feats = [f for f in json.load(open(os.path.join(src, "run_info.json")))["inputs"] if f not in NB_FEATS]
    wells = unique_wells(df)
    rain = pd.read_csv(os.path.join(src, "rain_annual.csv"))
    ycols = [c for c in rain.columns if c != "well_key"]
    rain = wells.merge(rain, on="well_key", how="left")
    for c in ycols:
        rain[c] = fill_from_nearest(rain, rain[c])
    rain_tab = rain.set_index("well_key")[ycols]
    return df, feats, rain_tab

def run_draws(df, feats, rain_tab, out):

    rng = np.random.default_rng(SEED)
    Xb = df[feats].values.astype(float); y = df["saline"].values
    wells_all = df["well_key"].drop_duplicates().to_numpy(dtype=object)
    rows_by_well = df.groupby("well_key").indices

    tgt = (df[df["coast_km"] <= COAST_BELT_KM].sort_values("year")
           .groupby("well_key", as_index=False)
           .agg(lat=("lat", "first"), lon=("lon", "first"), state=("state", "last"), coast_km=("coast_km", "first"),
                n_records=("saline", "size"), observed_saline_share=("saline", "mean"),
                **({"elev_m": ("elev_m", "first")} if "elev_m" in feats else {})))
    tgt["year"] = df["year"].max(); tgt["post_monsoon"] = 0
    ycols = list(rain_tab.columns)
    R = rain_tab.loc[tgt["well_key"]].values
    rain_mean = rain_tab[[c for c in ycols if int(c) <= 2023]].mean(axis=1).loc[tgt["well_key"]].values
    tgt["rain_mean"] = rain_mean
    fi = {f: i for i, f in enumerate(feats)}
    base = np.zeros((len(tgt), len(feats) + len(NB_FEATS)))
    for f in feats:
        if f not in ("rain_last", "rain_ratio"):
            base[:, fi[f]] = tgt[f].values
    tgt.drop(columns=["year", "post_monsoon"]).to_csv(os.path.join(out, "coastal_wells_v1.csv"), index=False)
    n_t = len(tgt)

    state_path = os.path.join(out, "rng_state.json")
    for b in range(N_BOOT):
        f_b = os.path.join(out, f"draws_model_{b + 1:02d}.npy")
        f_s = os.path.join(out, f"rng_state_after_{b + 1:02d}.json")
        if os.path.exists(f_b) and os.path.exists(f_s):
            rng.bit_generator.state = json.load(open(f_s))
            continue
        t0 = time.time()
        pick = rng.choice(wells_all, len(wells_all), replace=True)
        in_bag = np.concatenate([rows_by_well[w] for w in pick])
        oob = np.setdiff1d(np.arange(len(df)), in_bag)
        ref = np.unique(in_bag)
        X = np.c_[Xb, neighbour_features(df, ref, df["lat"].values, df["lon"].values, df["well_key"].to_numpy(dtype=object))]
        base[:, len(feats):] = neighbour_features(df, ref, tgt["lat"].values, tgt["lon"].values, tgt["well_key"].to_numpy(dtype=object))
        model, iso = fit_calibrated(X[in_bag], y[in_bag], X[oob], y[oob], SEED + 7000 + b)
        probs = np.zeros((DRAWS_PER_MODEL, n_t), dtype=np.float32)
        years_used = []
        for d in range(DRAWS_PER_MODEL):
            h = rng.integers(len(ycols))
            rain = R[:, h] * np.exp(rng.normal(0, RAIN_NOISE, n_t))
            Xd = base.copy()
            Xd[:, fi["rain_last"]] = rain
            Xd[:, fi["rain_ratio"]] = rain / np.clip(rain_mean, 1, None)
            probs[d] = predict_cal(model, iso, Xd)
            years_used.append(int(ycols[h]))
        if b == 0:
            from sklearn.inspection import permutation_importance
            from sklearn.metrics import roc_auc_score
            sub = oob if len(oob) <= 30000 else np.random.default_rng(SEED + 1).choice(oob, 30000, replace=False)
            pi = permutation_importance(model, X[sub], y[sub], scoring="roc_auc", n_repeats=10,
                                        random_state=SEED, n_jobs=-1)
            pd.DataFrame({"input": feats + NB_FEATS, "auc_drop_mean": pi.importances_mean,
                          "auc_drop_sd": pi.importances_std,
                          "auc_full": roc_auc_score(y[sub], model.predict_proba(X[sub])[:, 1])}).sort_values(
                "auc_drop_mean", ascending=False).to_csv(os.path.join(out, "mc_importance_v1.csv"), index=False)
            print("  predictor importance saved", flush=True)
        np.save(f_b, probs)
        pd.DataFrame({"draw": np.arange(1, DRAWS_PER_MODEL + 1), "rain_year": years_used}).to_csv(
            os.path.join(out, f"years_model_{b + 1:02d}.csv"), index=False)
        json.dump(rng.bit_generator.state, open(f_s, "w"))
        print(f"  bootstrap model {b + 1} of {N_BOOT} done in {time.time() - t0:.0f} s", flush=True)
    P = np.stack([np.load(os.path.join(out, f"draws_model_{b + 1:02d}.npy")) for b in range(N_BOOT)])
    return tgt, P


def classes(r):
    return np.where(r < 0.10, 0, np.where(r <= 0.50, 1, 2))

def analyse(tgt, P, src, out):
    M, D, n = P.shape
    flat = P.reshape(M * D, n)
    R_full = flat.mean(0)
    q05_full, q95_full = np.percentile(flat, 5, axis=0), np.percentile(flat, 95, axis=0)
    cls_full = classes(R_full)

    chk = {}
    rw = os.path.join(src, "risk_wells.csv")
    if os.path.exists(rw) and not QUICK_TEST:
        old = pd.read_csv(rw).set_index("well_key").loc[tgt["well_key"]]
        chk = {"max_abs_diff_risk_mean": float(np.max(np.abs(old["risk_mean"].values - R_full))),
               "max_abs_diff_p05": float(np.max(np.abs(old["risk_p05"].values - q05_full))),
               "max_abs_diff_p95": float(np.max(np.abs(old["risk_p95"].values - q95_full))),
               "wells_with_same_class": float(np.mean(old["risk_class"].map({"low": 0, "moderate": 1, "high": 2}).values == cls_full))}
        print("Reproduction check against risk_wells.csv:", {k: round(v, 6) for k, v in chk.items()}, flush=True)

    rng = np.random.default_rng(SEED + 99)
    Ks = [k for k in [10, 20, 50, 100, 200, 300, 500, 750, 1000, 1500, M * D] if k <= M * D]
    conv = []
    for K in Ks:
        for rep in range(1 if K == M * D else 20):
            sel = rng.choice(M * D, K, replace=False)
            sub = flat[sel]
            r = sub.mean(0); q05, q95 = np.percentile(sub, 5, axis=0), np.percentile(sub, 95, axis=0)
            c = classes(r)
            conv.append({"draws": K, "repeat": rep,
                         "mean_abs_change_risk": float(np.mean(np.abs(r - R_full))),
                         "p99_abs_change_risk": float(np.percentile(np.abs(r - R_full), 99)),
                         "mean_abs_change_width": float(np.mean(np.abs((q95 - q05) - (q95_full - q05_full)))),
                         "share_same_class": float(np.mean(c == cls_full)),
                         "n_high": int((c == 2).sum()), "n_moderate": int((c == 1).sum()),
                         "mean_risk_all_wells": float(r.mean())})
    conv = pd.DataFrame(conv)
    conv.to_csv(os.path.join(out, "mc_convergence_v1.csv"), index=False)
    print(conv.groupby("draws")[["mean_abs_change_risk", "share_same_class", "n_high", "n_moderate"]].mean().round(4).to_string(), flush=True)

    conv_m = []
    for m in range(1, M + 1):
        r = P[:m].reshape(m * D, n).mean(0); c = classes(r)
        conv_m.append({"models": m, "mean_abs_change_risk": float(np.mean(np.abs(r - R_full))),
                       "share_same_class": float(np.mean(c == cls_full)), "n_high": int((c == 2).sum()), "n_moderate": int((c == 1).sum())})
    pd.DataFrame(conv_m).to_csv(os.path.join(out, "mc_convergence_models_v1.csv"), index=False)

    mu_m = P.mean(1)
    within = P.var(1, ddof=1).mean(0)
    between = np.clip(mu_m.var(0, ddof=1) - within / D, 0, None)
    total = flat.var(0, ddof=1)
    se = np.sqrt(between / M + within / (M * D))
    share_model = np.where(between + within > 0, between / np.maximum(between + within, 1e-12), np.nan)
    p_high = (flat > 0.50).mean(0)
    per_well = tgt[["well_key", "lat", "lon", "state", "coast_km"]].copy()
    per_well["risk_mean"] = R_full; per_well["risk_p05"] = q05_full; per_well["risk_p95"] = q95_full
    per_well["risk_class"] = pd.Series(cls_full).map({0: "low", 1: "moderate", 2: "high"}).values
    per_well["var_total"] = total; per_well["var_between_models"] = between; per_well["var_within_rainfall"] = within
    per_well["share_from_models"] = share_model; per_well["mc_standard_error"] = se; per_well["share_draws_above_050"] = p_high
    per_well.to_csv(os.path.join(out, "mc_variance_per_well_v1.csv"), index=False)

    rows = []
    for name, g in [("all", per_well)] + list(per_well.groupby("risk_class")):
        rows.append({"group": name, "wells": len(g),
                     "median_share_from_models": g["share_from_models"].median(),
                     "mean_share_from_models": g["share_from_models"].mean(),
                     "median_sd_total": np.sqrt(g["var_total"]).median(),
                     "median_mc_standard_error": g["mc_standard_error"].median(),
                     "p95_mc_standard_error": g["mc_standard_error"].quantile(0.95),
                     "max_mc_standard_error": g["mc_standard_error"].max()})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out, "mc_variance_summary_v1.csv"), index=False)
    print(summ.round(4).to_string(index=False), flush=True)

    yrs = pd.concat([pd.read_csv(os.path.join(out, f"years_model_{b + 1:02d}.csv")).assign(model=b + 1) for b in range(M)], ignore_index=True)
    yrs["coastal_mean_risk"] = P.reshape(M * D, n).mean(1)
    yrs["n_wells_above_050"] = (P.reshape(M * D, n) > 0.50).sum(1)
    yrs.to_csv(os.path.join(out, "mc_draws_by_year_v1.csv"), index=False)
    json.dump({"models": M, "draws_per_model": D, "wells": int(n), "reproduction_check": chk},
              open(os.path.join(out, "mc_run_info_v1.json"), "w"), indent=2)


def main():
    src, out = get_dirs()
    print("Reading from:", src, "| writing to:", out, flush=True)
    df, feats, rain_tab = load_inputs(src)
    print(len(df), "records | inputs:", feats, "+ neighbour inputs", flush=True)
    tgt, P = run_draws(df, feats, rain_tab, out)
    analyse(tgt, P, src, out)
    print("Finished. New files are in", out)
    print("Small result files: mc_convergence_v1.csv, mc_convergence_models_v1.csv, mc_variance_summary_v1.csv,")
    print("mc_variance_per_well_v1.csv, mc_draws_by_year_v1.csv, mc_importance_v1.csv, mc_run_info_v1.json")

if __name__ == "__main__":
    main()
