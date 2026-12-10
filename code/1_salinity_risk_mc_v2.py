import os, sys, json, time, warnings, subprocess
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

QUICK_TEST = False
DATA_CSV = "CGWB_wells_India_2019_2024_v1.csv"
EC_LIMIT = 3000
N_SPLITS = 30
N_BOOT = 20
DRAWS_PER_MODEL = 100
RAIN_NOISE = 0.10
RAIN_FIRST_YEAR = 1995
STOP_IF_INPUT_MISSING = True
COAST_BELT_KM = 100
EAST_STATES = ["Tamil Nadu", "Puducherry", "Andhra Pradesh", "Odisha", "West Bengal"]
SEED = 2026

if QUICK_TEST:
    N_SPLITS, N_BOOT, DRAWS_PER_MODEL = 2, 2, 10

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
    os.makedirs(out, exist_ok=True)
    return out

def find_csv(out_dir):
    for p in [DATA_CSV, os.path.join(out_dir, DATA_CSV), os.path.join("/content", DATA_CSV)]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"{DATA_CSV} not found. Upload it to the Colab session or put it in {out_dir}.")


def load_wells(out_dir):
    df = pd.read_csv(find_csv(out_dir))
    df["saline"] = (df["EC_uS_cm"] > EC_LIMIT).astype(int)
    df["post_monsoon"] = (df["season"] == "post-monsoon").astype(int)
    df["log_ec"] = np.log10(df["EC_uS_cm"])
    if QUICK_TEST:
        rng = np.random.default_rng(SEED)
        keep = rng.choice(df["well_key"].unique(), 5000, replace=False)
        df = df[df["well_key"].isin(keep)].reset_index(drop=True)
    return df

def unique_wells(df):
    return df.groupby("well_key", as_index=False).agg(lat=("lat", "first"), lon=("lon", "first"))

def fetch_elevation(wells, out_dir):

    import requests, gzip
    from concurrent.futures import ThreadPoolExecutor
    path = os.path.join(out_dir, "elevation.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["well_key", "elev_m"])
    todo = wells[~wells["well_key"].isin(done["well_key"])].copy()
    if not len(todo):
        return done
    la0 = np.floor(todo["lat"]).astype(int); lo0 = np.floor(todo["lon"]).astype(int)
    todo["tile"] = ["N%02dE%03d" % (a, b) for a, b in zip(la0, lo0)]
    todo["la0"] = la0.values; todo["lo0"] = lo0.values

    def one(item):
        name, g = item
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/skadi/{name[:3]}/{name}.hgt.gz"
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=90)
                if r.status_code in (403, 404):
                    return pd.DataFrame({"well_key": g["well_key"].values, "elev_m": np.nan}), "missing"
                if r.status_code == 200:
                    try:
                        raw = gzip.decompress(r.content)
                    except Exception:
                        raw = r.content
                    arr = np.frombuffer(raw, dtype=">i2"); n = int(round(np.sqrt(arr.size)))
                    arr = arr.reshape(n, n)
                    row = np.clip(np.round((g["la0"].values + 1 - g["lat"].values) * (n - 1)).astype(int), 0, n - 1)
                    col = np.clip(np.round((g["lon"].values - g["lo0"].values) * (n - 1)).astype(int), 0, n - 1)
                    v = arr[row, col].astype(float); v[v < -1000] = np.nan
                    return pd.DataFrame({"well_key": g["well_key"].values, "elev_m": v}), "ok"
            except Exception:
                pass
            time.sleep(3 * (attempt + 1))
        return None, "failed"

    groups = list(todo.groupby("tile")); rows = []; n_ok = n_fail = 0
    if one(groups[0])[1] == "failed":
        print("  elevation: the tile server could not be reached")
        return done[done["elev_m"].notna()]
    with ThreadPoolExecutor(8) as ex:
        for i, (res, status) in enumerate(ex.map(one, groups), 1):
            if res is None:
                n_fail += 1
            else:
                rows.append(res); n_ok += status == "ok"
            if i % 25 == 0 or i == len(groups):
                if rows:
                    done = pd.concat([done] + rows, ignore_index=True); rows = []
                    done.to_csv(path, index=False)
                print(f"  elevation: {i} of {len(groups)} tiles ({n_fail} failed)", flush=True)
    if n_ok == 0:
        print("  elevation: no tile could be downloaded")
        done = done[done["elev_m"].notna()]
    return done

def fetch_rain(wells, out_dir):

    import requests
    import xarray as xr
    path = os.path.join(out_dir, "rain_annual.csv")
    if os.path.exists(path):
        rain = pd.read_csv(path)
        if set(rain["well_key"]) == set(wells["well_key"]) and rain.shape[1] > 15:
            return rain
    base = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/chirps20GlobalAnnualP05"
    nc = os.path.join(out_dir, "chirps_annual_india.nc")

    def looks_ok():
        try:
            with xr.open_dataset(nc) as ds:
                return ds.sizes.get("time", 0) > 15
        except Exception:
            return False

    if not looks_ok():
        var = "precip"
        try:
            info = pd.read_csv(base.replace("/griddap/", "/info/") + "/index.csv")
            v = info[(info["Row Type"] == "variable") & ~info["Variable Name"].isin(["time", "latitude", "longitude"])]
            if len(v):
                var = str(v["Variable Name"].iloc[0])
        except Exception as e:
            print("  rainfall: variable list not read, using 'precip'", type(e).__name__)
        t_q = f"[({RAIN_FIRST_YEAR}-01-01T00:00:00Z):1:(last)]"
        for lat_q in ("[(6):1:(38)]", "[(38):1:(6)]"):
            url = f"{base}.nc?{var}{t_q}{lat_q}[(68):1:(98)]"
            try:
                with requests.get(url, stream=True, timeout=600) as r:
                    if r.status_code != 200:
                        print(f"  rainfall: server answered {r.status_code} for latitude order {lat_q}: {r.text[:200]!r}")
                        continue
                    with open(nc + ".part", "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                os.replace(nc + ".part", nc)
                if looks_ok():
                    break
            except Exception as e:
                print(f"  rainfall: download failed ({type(e).__name__}: {e})")
        if not looks_ok():
            try:
                ds = xr.open_dataset(base)
                da = ds[[v for v in ds.data_vars][0]].sel(time=slice(f"{RAIN_FIRST_YEAR}-01-01", None), longitude=slice(68, 98))
                lat = ds["latitude"].values
                da = da.sel(latitude=slice(6, 38) if lat[0] < lat[-1] else slice(38, 6))
                da.load().to_netcdf(nc)
            except Exception as e:
                print(f"  rainfall: OPeNDAP route failed ({type(e).__name__}: {e})")
    if not looks_ok():
        return wells[["well_key"]].copy()
    with xr.open_dataset(nc) as ds:
        da = ds[[v for v in ds.data_vars][0]]
        pts = da.sel(latitude=xr.DataArray(wells["lat"].values, dims="p"),
                     longitude=xr.DataArray(wells["lon"].values, dims="p"), method="nearest")
        vals = np.asarray(pts.transpose("time", "p").values, dtype=float)
        years = pd.to_datetime(da["time"].values).year
    vals[~np.isfinite(vals) | (vals < 0)] = np.nan
    rain = wells[["well_key"]].copy()
    for i, y in enumerate(years):
        rain[str(int(y))] = vals[i]
    rain.to_csv(path, index=False)
    print(f"  rainfall: {len(years)} years ({int(years.min())} to {int(years.max())}) read for {len(wells)} wells", flush=True)
    return rain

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

def build_features(df, out_dir):
    wells = unique_wells(df)
    feats = ["lat", "lon", "coast_km", "year", "post_monsoon"]
    rain_tab = None

    print("Stage 1a: elevation", flush=True)
    try:
        elev = fetch_elevation(wells, out_dir)
    except Exception as e:
        print("  elevation service failed:", e); elev = pd.DataFrame(columns=["well_key", "elev_m"])
    w = wells.merge(elev, on="well_key", how="left")
    if w["elev_m"].notna().mean() > 0.9:
        w["elev_m"] = fill_from_nearest(w, w["elev_m"])
        df = df.merge(w[["well_key", "elev_m"]], on="well_key", how="left")
        feats.append("elev_m")
    else:
        print("  elevation covers under 90 % of wells")
        if STOP_IF_INPUT_MISSING:
            raise SystemExit("STOPPED after Stage 1: elevation could not be fetched. Nothing long has run. "
                             "Please send this printed log.")

    print("Stage 1b: rainfall", flush=True)
    try:
        rain = fetch_rain(wells, out_dir)
    except Exception as e:
        print("  rainfall download failed:", e); rain = wells[["well_key"]].copy()
    ycols = [c for c in rain.columns if c != "well_key"]
    needed = {str(y) for y in sorted(set(df["year"] - 1 + df["post_monsoon"]))}
    if len(ycols) >= 15 and needed.issubset(ycols):
        rain = wells.merge(rain, on="well_key", how="left")
        for c in ycols:
            rain[c] = fill_from_nearest(rain, rain[c])
        rain_tab = rain.set_index("well_key")[ycols]
        base = [c for c in ycols if int(c) <= 2023]
        rain_mean = rain_tab[base].mean(axis=1)

        yr_used = (df["year"] - 1 + df["post_monsoon"]).astype(str).values
        col_pos = {c: i for i, c in enumerate(ycols)}
        arr = rain_tab.loc[df["well_key"]].values
        df["rain_last"] = arr[np.arange(len(df)), [col_pos[y] for y in yr_used]]
        df["rain_mean"] = rain_mean.loc[df["well_key"]].values
        df["rain_ratio"] = df["rain_last"] / df["rain_mean"].clip(lower=1)
        feats += ["rain_last", "rain_mean", "rain_ratio"]
    else:
        print("  rainfall is incomplete; years found:", ycols[:3], "...", ycols[-3:], "| years needed:", sorted(needed))
        if STOP_IF_INPUT_MISSING:
            raise SystemExit("STOPPED after Stage 1: rainfall could not be fetched. Nothing long has run. "
                             "Please send this printed log.")
    df.to_csv(os.path.join(out_dir, "model_table.csv"), index=False)
    return df, feats, rain_tab


NB_FEATS = ["nb_log_ec", "nb_log_ec_idw", "nb_log_ec_max", "nb_saline_share", "nb_dist_km", "nb_dist5_km"]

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

def make_model(name, pos_weight, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fast = QUICK_TEST
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=60 if fast else 300, min_samples_leaf=2,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "Gradient boosting":
        return HistGradientBoostingClassifier(max_iter=80 if fast else 400, learning_rate=0.06,
                                              class_weight="balanced", random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=80 if fast else 500, learning_rate=0.05, max_depth=7,
                             subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight,
                             tree_method="hist", n_jobs=-1, random_state=seed, eval_metric="logloss")
    if name == "Neural network":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                             max_iter=60 if fast else 200, random_state=seed))
    raise ValueError(name)

def model_names():
    names = ["Logistic regression", "Random forest", "Gradient boosting", "Neural network"]
    try:
        import xgboost
        names.insert(3, "XGBoost")
    except ImportError:
        print("  xgboost not installed; it is left out")
    return names

def best_threshold(y, p):

    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[np.argmax(f1[:-1])]) if len(th) else 0.5

def ece_score(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def all_metrics(y, p, thr):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    y = np.asarray(y); pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    two = len(np.unique(y)) == 2
    return {"n": len(y), "n_saline": int(y.sum()),
            "accuracy": (tp + tn) / max(len(y), 1), "balanced_accuracy": (sens + spec) / 2,
            "precision": prec, "sensitivity": sens, "specificity": spec,
            "f1": 2 * prec * sens / max(prec + sens, 1e-12),
            "auc": roc_auc_score(y, p) if two else np.nan,
            "pr_auc": average_precision_score(y, p) if two else np.nan,
            "brier": brier_score_loss(y, p), "ece": ece_score(y, p)}

def fit_calibrated(name, Xtr, ytr, Xva, yva, seed):

    from sklearn.isotonic import IsotonicRegression
    pos_weight = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    model = make_model(name, pos_weight, seed).fit(Xtr, ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(model.predict_proba(Xva)[:, 1], yva)
    return model, iso

def predict_cal(model, iso, X):
    return iso.predict(model.predict_proba(X)[:, 1])

def run_cv(df, feats, out_dir):
    from sklearn.model_selection import GroupShuffleSplit
    path = os.path.join(out_dir, "cv_metrics.csv")
    names = model_names()
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    Xb = df[feats].values.astype(float); y = df["saline"].values; groups = df["well_key"].to_numpy(dtype=object)
    X = Xb
    subsets = {"All India": np.ones(len(df), bool),
               f"Coastal belt (within {COAST_BELT_KM} km)": (df["coast_km"] <= COAST_BELT_KM).values,
               "East coast states": df["state"].isin(EAST_STATES).values}
    for s in range(N_SPLITS):
        if len(done) and (done["split"] == s).sum() >= len(names) * len(subsets):
            continue
        t0 = time.time()

        trva, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED + s).split(X, y, groups))
        tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=SEED + 500 + s).split(X[trva], y[trva], groups[trva]))
        tr, va = trva[tr], trva[va]
        X = np.c_[Xb, neighbour_features(df, tr, df["lat"].values, df["lon"].values, groups)]
        rows = []
        for name in names:
            model, iso = fit_calibrated(name, X[tr], y[tr], X[va], y[va], SEED + s)
            thr = best_threshold(y[va], predict_cal(model, iso, X[va]))
            p = predict_cal(model, iso, X[te])
            for sub, mask in subsets.items():
                m = mask[te]
                rows.append({"split": s, "model": name, "subset": sub, "threshold": thr, **all_metrics(y[te][m], p[m], thr)})
        done = pd.concat([done[done["split"] != s] if len(done) else done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(path, index=False)
        print(f"  split {s + 1} of {N_SPLITS} done in {time.time() - t0:.0f} s", flush=True)
    return summarise_cv(done, out_dir)

def summarise_cv(cv, out_dir):
    mets = ["accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1", "auc", "pr_auc", "brier", "ece"]
    rows = []
    for (sub, name), g in cv.groupby(["subset", "model"]):
        r = {"subset": sub, "model": name, "splits": len(g)}
        for m in mets:
            v = g[m].dropna().values
            r[m] = v.mean(); r[m + "_lo"] = np.percentile(v, 2.5); r[m + "_hi"] = np.percentile(v, 97.5)
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "cv_summary.csv"), index=False)
    show = summ[summ["subset"] == "All India"].sort_values("pr_auc", ascending=False)
    print(show[["model", "accuracy", "balanced_accuracy", "precision", "sensitivity", "f1", "auc", "pr_auc", "ece"]].round(3).to_string(index=False))
    return summ


def run_risk(df, feats, rain_tab, best_name, out_dir):

    path = os.path.join(out_dir, "risk_wells.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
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

    n_t = len(tgt); total = N_BOOT * DRAWS_PER_MODEL
    probs = np.zeros((total, n_t), dtype=np.float32); k = 0
    for b in range(N_BOOT):
        t0 = time.time()
        pick = rng.choice(wells_all, len(wells_all), replace=True)
        in_bag = np.concatenate([rows_by_well[w] for w in pick])
        oob = np.setdiff1d(np.arange(len(df)), in_bag)
        ref = np.unique(in_bag)
        X = np.c_[Xb, neighbour_features(df, ref, df["lat"].values, df["lon"].values, df["well_key"].to_numpy(dtype=object))]
        base[:, len(feats):] = neighbour_features(df, ref, tgt["lat"].values, tgt["lon"].values, tgt["well_key"].to_numpy(dtype=object))
        model, iso = fit_calibrated(best_name, X[in_bag], y[in_bag], X[oob], y[oob], SEED + 7000 + b)
        for d in range(DRAWS_PER_MODEL):
            h = rng.integers(len(ycols))
            rain = R[:, h] * np.exp(rng.normal(0, RAIN_NOISE, n_t))
            Xd = base.copy()
            Xd[:, fi["rain_last"]] = rain
            Xd[:, fi["rain_ratio"]] = rain / np.clip(rain_mean, 1, None)
            probs[k] = predict_cal(model, iso, Xd); k += 1
        print(f"  bootstrap model {b + 1} of {N_BOOT} done in {time.time() - t0:.0f} s", flush=True)
    tgt["risk_mean"] = probs.mean(axis=0)
    tgt["risk_p05"] = np.percentile(probs, 5, axis=0)
    tgt["risk_p95"] = np.percentile(probs, 95, axis=0)
    tgt["risk_class"] = pd.cut(tgt["risk_mean"], [-0.01, 0.10, 0.50, 1.01], labels=["low", "moderate", "high"]).astype(str)
    tgt["draws"] = total
    tgt.drop(columns=["year", "post_monsoon"]).to_csv(path, index=False)
    return tgt


def set_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "font.weight": "normal", "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
                         "savefig.dpi": 600, "savefig.bbox": "tight"})
    return plt

def make_figures(summ, risk, out_dir):
    plt = set_style()

    s = summ[summ["subset"] == "All India"].sort_values("pr_auc")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, (m, lab, col) in zip(axes, [("f1", "F1 score", "#1f77b4"), ("auc", "AUC", "#2ca02c"), ("pr_auc", "PR-AUC", "#d62728")]):
        ax.barh(s["model"], s[m], xerr=[s[m] - s[m + "_lo"], s[m + "_hi"] - s[m]], color=col, ecolor="black", capsize=2)
        ax.set_xlabel(lab); ax.set_xlim(0, 1)
    fig.savefig(os.path.join(out_dir, "fig_model_comparison_v2.png")); plt.close(fig)
    if risk is None:
        return

    e = risk[risk["state"].isin(EAST_STATES)].sort_values("risk_mean")
    fig, ax = plt.subplots(figsize=(3.4, 4.6))
    sc = ax.scatter(e["lon"], e["lat"], c=e["risk_mean"], s=4, cmap="YlOrRd", vmin=0, vmax=1, edgecolors="grey", linewidths=0.1)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="Probability of EC above 3000 µS/cm")
    fig.savefig(os.path.join(out_dir, "fig_risk_map_east_coast_v2.png")); plt.close(fig)

    bins = np.arange(0, COAST_BELT_KM + 10, 10)
    g = risk.groupby(pd.cut(risk["coast_km"], bins, include_lowest=True), observed=True)
    mid = bins[:-1] + 5
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.fill_between(mid[:len(g)], g["risk_p05"].mean(), g["risk_p95"].mean(), color="#ffbb78", alpha=0.6, label="5th to 95th percentile")
    ax.plot(mid[:len(g)], g["risk_mean"].mean(), color="#d62728", marker="o", ms=3, label="Mean risk")
    ax.plot(mid[:len(g)], g["observed_saline_share"].mean(), color="#1f77b4", marker="s", ms=3, ls="--", label="Observed share of saline records")
    ax.set_xlabel("Distance to the sea (km)"); ax.set_ylabel("Probability"); ax.legend(frameon=False)
    fig.savefig(os.path.join(out_dir, "fig_risk_vs_distance_v2.png")); plt.close(fig)


def main():
    out_dir = get_out_dir()
    print("Output folder:", out_dir)
    df = load_wells(out_dir)
    print(f"{len(df)} records, {df['well_key'].nunique()} wells, {df['saline'].sum()} saline ({100 * df['saline'].mean():.1f} %)")
    df, feats, rain_tab = build_features(df, out_dir)
    print("Inputs used:", feats + NB_FEATS)

    print("Stage 2: Monte Carlo cross-validation", flush=True)
    summ = run_cv(df, feats, out_dir)
    best = summ[summ["subset"] == "All India"].sort_values("pr_auc", ascending=False)["model"].iloc[0]
    print("Best model by PR-AUC:", best)

    risk = None
    if rain_tab is not None:
        print("Stage 3: Monte Carlo risk", flush=True)
        risk = run_risk(df, feats, rain_tab, best, out_dir)
        print(risk["risk_class"].value_counts().to_string())

    print("Stage 4: figures", flush=True)
    make_figures(summ, risk, out_dir)
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump({"records": int(len(df)), "wells": int(df["well_key"].nunique()), "inputs": feats + NB_FEATS, "best_model": best,
                   "splits": N_SPLITS, "draws": N_BOOT * DRAWS_PER_MODEL, "quick_test": QUICK_TEST}, f, indent=2)
    print("Finished. All files are in", out_dir)

if __name__ == "__main__":
    main()
