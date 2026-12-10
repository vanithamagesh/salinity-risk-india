import os, json, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

QUICK_TEST = False
SEED = 2026
EC_LIMIT = 3000
COAST_BELT_KM = 100
EAST_STATES = ["Tamil Nadu", "Puducherry", "Andhra Pradesh", "Odisha", "West Bengal"]
NB_FEATS = ["nb_log_ec", "nb_log_ec_idw", "nb_log_ec_max", "nb_saline_share", "nb_dist_km", "nb_dist5_km"]
N_REPEATS_A = 10
N_REPEATS_B = 5
BUFFERS_KM = [0, 10, 25]
BLOCK_DEG = 0.5
FRACTIONS = np.round(np.arange(0, 1.0001, 0.01), 2)
if QUICK_TEST:
    N_REPEATS_A, N_REPEATS_B = 2, 1

def get_dirs():
    try:
        from google.colab import drive
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        src = "/content/drive/MyDrive/salinity_risk_v2"
    except Exception:
        src = "salinity_risk_v2_out"
    for f in ["model_table.csv", "run_info.json", "risk_wells.csv"]:
        if not os.path.exists(os.path.join(src, f)):
            raise SystemExit(f"{f} not found in {src}. Run salinity_risk_mc_v2 first.")
    out = os.path.join(src, "validation_v1_quicktest" if QUICK_TEST else "validation_v1")
    os.makedirs(out, exist_ok=True)
    return src, out


def xyz(la, lo):
    la, lo = np.radians(np.asarray(la, float)), np.radians(np.asarray(lo, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6371.0

def neighbour_features(df, ref_rows, q_lat, q_lon, q_keys):

    from scipy.spatial import cKDTree
    ref = df.iloc[ref_rows]
    agg = ref.groupby("well_key").agg(lat=("lat", "first"), lon=("lon", "first"),
                                      log_ec=("log_ec", "mean"), sal=("saline", "mean"))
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

def rank_order(primary, secondary=None):

    primary = np.asarray(primary, float)
    secondary = np.zeros_like(primary) if secondary is None else np.asarray(secondary, float)
    return np.lexsort((-secondary, -primary))

def capture_curve(y, order):

    y = np.asarray(y)[order]; cum = np.cumsum(y) / max(y.sum(), 1)
    k = np.clip(np.round(FRACTIONS * len(y)).astype(int), 0, len(y))
    return np.where(k > 0, cum[np.clip(k - 1, 0, len(y) - 1)], 0.0)

def scores(y, p, order):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    y = np.asarray(y); two = len(np.unique(y)) == 2
    cc = capture_curve(y, order)

    rank_score = np.empty(len(y)); rank_score[order] = np.arange(len(y), 0, -1)
    r = {"wells": len(y), "saline_wells": int(y.sum()),
         "auc": roc_auc_score(y, rank_score) if two else np.nan,
         "pr_auc": average_precision_score(y, rank_score) if two else np.nan,
         "capture_top5": cc[5], "capture_top10": cc[10], "capture_top20": cc[20]}
    r["brier"] = brier_score_loss(y, np.clip(p, 0, 1)) if p is not None else np.nan
    return r, cc

def load_table(src):
    df = pd.read_csv(os.path.join(src, "model_table.csv"))
    if "saline" not in df:
        df["saline"] = (df["EC_uS_cm"] > EC_LIMIT).astype(int)
    if "log_ec" not in df:
        df["log_ec"] = np.log10(df["EC_uS_cm"])
    feats = [f for f in json.load(open(os.path.join(src, "run_info.json")))["inputs"] if f not in NB_FEATS]
    df["t"] = df["year"] + 0.5 * df["post_monsoon"]
    return df, feats


def stage_a(df, feats, out):
    from sklearn.model_selection import GroupShuffleSplit
    rounds = df.groupby(["year", "post_monsoon"]).agg(records=("saline", "size"), wells=("well_key", "nunique"),
                                                      saline=("saline", "mean")).reset_index()
    print(rounds.to_string(index=False))
    pre = rounds[rounds["post_monsoon"] == 0]
    target_year = 2024 if (pre["year"] == 2024).any() else int(pre["year"].max())
    t_target = float(target_year)
    print(f"Target round: {target_year} pre-monsoon")
    past = df[df["t"] < t_target].reset_index(drop=True)
    tgt = df[(df["year"] == target_year) & (df["post_monsoon"] == 0)]

    first = {c: "first" for c in feats if c not in ("year", "post_monsoon")}
    w = tgt.groupby("well_key", as_index=False).agg(state=("state", "first"), saline=("saline", "max"), **{c: (c, "first") for c in first})
    w["year"] = target_year; w["post_monsoon"] = 0
    hist = past.groupby("well_key").agg(n_before=("saline", "size"), sal_before=("saline", "mean"),
                                        max_logec_before=("log_ec", "max"))
    w = w.merge(hist, left_on="well_key", right_index=True, how="left")
    w["revisited"] = w["n_before"].notna()
    w["first_exceedance"] = w["revisited"] & (w["sal_before"] == 0) & (w["saline"] == 1)
    print(f"{len(w)} wells in the round, {int(w['saline'].sum())} saline; "
          f"{int((~w['revisited']).sum())} new wells, {int(w['revisited'].sum())} revisited, "
          f"{int(w['first_exceedance'].sum())} first recorded exceedances")

    Xp = past[feats].values.astype(float); yp = past["saline"].values; gp = past["well_key"].to_numpy(dtype=object)

    nb_t = neighbour_features(past, np.arange(len(past)), w["lat"].values, w["lon"].values, w["well_key"].to_numpy(dtype=object))
    Xt_env = w[feats].values.astype(float)
    Xt_full = np.c_[Xt_env, nb_t]
    y = w["saline"].values
    subsets = {"All India": np.ones(len(w), bool),
               "Coastal belt": (w["coast_km"] <= COAST_BELT_KM).values,
               "East coast states": w["state"].isin(EAST_STATES).values}
    groups = {"All wells": np.ones(len(w), bool), "New wells": ~w["revisited"].values, "Revisited wells": w["revisited"].values}

    path = os.path.join(out, "forward_scores_v1.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    curves_path = os.path.join(out, "forward_curves_v1.csv")
    curves = pd.read_csv(curves_path) if os.path.exists(curves_path) else pd.DataFrame()
    preds = []
    rng = np.random.default_rng(SEED)
    for r in range(N_REPEATS_A):
        if len(done) and (done["repeat"] == r).any():
            continue
        t0 = time.time()
        tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=SEED + 900 + r).split(Xp, yp, gp))
        nb_p = neighbour_features(past, tr, past["lat"].values, past["lon"].values, gp)

        m_f, iso_f = fit_calibrated(np.c_[Xp, nb_p][tr], yp[tr], np.c_[Xp, nb_p][va], yp[va], SEED + r)
        raw_f = m_f.predict_proba(Xt_full)[:, 1]; p_f = iso_f.predict(raw_f)

        m_e, iso_e = fit_calibrated(Xp[tr], yp[tr], Xp[va], yp[va], SEED + r)
        raw_e = m_e.predict_proba(Xt_env)[:, 1]; p_e = iso_e.predict(raw_e)
        rand = rng.random(len(w))
        rankings = {
            "Full model": (p_f, raw_f, p_f),
            "Environment and location only": (p_e, raw_e, p_e),
            "Neighbour saline share": (nb_t[:, 3], nb_t[:, 1], None),
            "Neighbour EC (weighted)": (nb_t[:, 1], nb_t[:, 3], None),
            "Archive history of the well": (w["sal_before"].fillna(-1).values, w["max_logec_before"].fillna(-1).values, None),
            "Random order": (rand, None, None)}
        rows, crows = [], []
        for rk, (pri, sec, prob) in rankings.items():
            for sname, smask in subsets.items():
                for gname, gmask in groups.items():
                    m = smask & gmask
                    if rk == "Archive history of the well" and gname != "Revisited wells":
                        continue
                    if m.sum() < 20 or y[m].sum() == 0:
                        continue
                    order = rank_order(pri[m], None if sec is None else sec[m])
                    sc, cc = scores(y[m], None if prob is None else prob[m], order)

                    if gname == "Revisited wells":
                        fe = w["first_exceedance"].values[m][order]
                        k10, k20 = int(round(0.10 * m.sum())), int(round(0.20 * m.sum()))
                        sc["first_exceedances"] = int(fe.sum())
                        sc["first_exc_in_top10"] = int(fe[:k10].sum()); sc["first_exc_in_top20"] = int(fe[:k20].sum())
                    rows.append({"repeat": r, "ranking": rk, "subset": sname, "group": gname, **sc})
                    crows.append(pd.DataFrame({"repeat": r, "ranking": rk, "subset": sname, "group": gname,
                                               "share_visited": FRACTIONS, "share_found": cc}))
        preds.append(pd.DataFrame({"repeat": r, "well_key": w["well_key"], "p_full": p_f, "raw_full": raw_f, "p_env": p_e}))
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(path, index=False)
        curves = pd.concat([curves] + crows, ignore_index=True); curves.to_csv(curves_path, index=False)
        pd.concat(preds).to_csv(os.path.join(out, f"forward_predictions_r{r:02d}_v1.csv"), index=False)
        preds = []
        print(f"  forward test repeat {r + 1} of {N_REPEATS_A} done in {time.time() - t0:.0f} s", flush=True)

    keys = ["ranking", "subset", "group"]
    num = [c for c in done.columns if c not in keys + ["repeat"]]
    summ = done.groupby(keys)[num].agg(["mean", lambda v: np.percentile(v, 2.5), lambda v: np.percentile(v, 97.5)])
    summ.columns = [f"{a}{'' if b == 'mean' else ('_lo' if b == '<lambda_0>' else '_hi')}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(out, "forward_summary_v1.csv"), index=False)
    cs = curves.groupby(keys + ["share_visited"])["share_found"].agg(["mean", "min", "max"]).reset_index()
    cs.to_csv(os.path.join(out, "forward_curves_summary_v1.csv"), index=False)
    show = summ.reset_index()
    show = show[(show["group"] == "All wells")][["ranking", "subset", "wells", "saline_wells", "auc", "pr_auc", "capture_top10", "capture_top20", "brier"]]
    print(show.round(3).to_string(index=False))

    pr = pd.concat([pd.read_csv(os.path.join(out, f"forward_predictions_r{r:02d}_v1.csv")) for r in range(N_REPEATS_A)])
    pm = pr.groupby("well_key")["p_full"].mean()
    cw = w.set_index("well_key").loc[pm.index]
    cb = cw["coast_km"] <= COAST_BELT_KM
    bins = [0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0001]
    g = pd.cut(pm[cb], bins, right=False)
    cal = pd.DataFrame({"p": pm[cb].values, "y": cw.loc[cb, "saline"].values, "group": g.astype(str).values})
    cal = cal.groupby("group", sort=False).agg(wells=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index().sort_values("predicted")
    cal.to_csv(os.path.join(out, "forward_calibration_coastal_v1.csv"), index=False)
    print(cal.round(3).to_string(index=False))

    cwb = cw[cb].copy(); cwb["p"] = pm[cb]
    cwb["block"] = (np.floor(cwb["lat"]).astype(int)).astype(str) + "_" + (np.floor(cwb["lon"]).astype(int)).astype(str)
    blk = cwb.groupby("block").agg(wells=("p", "size"), observed=("saline", "sum"), expected=("p", "sum"),
                                   var=("p", lambda v: (v * (1 - v)).sum()))
    blk = blk[blk["wells"] >= 10]
    disp = float(((blk["observed"] - blk["expected"]) ** 2 / blk["var"].clip(lower=1e-6)).sum() / max(len(blk) - 1, 1))
    blk.to_csv(os.path.join(out, "forward_block_counts_v1.csv"))
    print(f"Dispersion of block counts against independent wells: {disp:.2f} over {len(blk)} blocks "
          "(about 1 means the independence range is adequate; above 1 means wider ranges are needed)")
    return {"target_year": target_year, "wells_in_round": int(len(w)), "saline_in_round": int(w["saline"].sum()),
            "new_wells": int((~w["revisited"]).sum()), "revisited_wells": int(w["revisited"].sum()),
            "first_exceedances": int(w["first_exceedance"].sum()), "block_dispersion": disp, "blocks": int(len(blk))}


def stage_b(df, feats, out):
    from scipy.spatial import cKDTree
    from sklearn.model_selection import GroupShuffleSplit
    wells = df.groupby("well_key", as_index=False).agg(lat=("lat", "first"), lon=("lon", "first"))
    wells["block"] = (np.floor(wells["lat"] / BLOCK_DEG)).astype(int).astype(str) + "_" + (np.floor(wells["lon"] / BLOCK_DEG)).astype(int).astype(str)
    W = xyz(wells["lat"], wells["lon"]); wtree = cKDTree(W)
    nn, _ = wtree.query(W, k=2)
    print(f"Median distance between a well and its nearest neighbour: {np.median(nn[:, 1]):.1f} km")
    key_to_i = dict(zip(wells["well_key"], range(len(wells))))
    wi = df["well_key"].map(key_to_i).values
    Xb = df[feats].values.astype(float); y = df["saline"].values; g = df["well_key"].to_numpy(dtype=object)
    path = os.path.join(out, "spatial_scores_v1.csv"); bpath = os.path.join(out, "spatial_by_distance_rows_v1.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    blocks = wells["block"].unique()
    for r in range(N_REPEATS_B):
        rng = np.random.default_rng(SEED + 300 + r)
        test_blocks = set(rng.choice(blocks, int(round(0.2 * len(blocks))), replace=False))
        test_w = wells["block"].isin(test_blocks).values
        for buf in BUFFERS_KM:
            if len(done) and ((done["repeat"] == r) & (done["buffer_km"] == buf)).any():
                continue
            t0 = time.time()
            train_w = ~test_w
            if buf > 0:
                d, _ = cKDTree(W[test_w]).query(W[train_w])
                idx = np.where(train_w)[0]; train_w[idx[d <= buf]] = False
            tr_rows = np.where(train_w[wi])[0]; te_rows = np.where(test_w[wi])[0]
            a, b = next(GroupShuffleSplit(1, test_size=0.125, random_state=SEED + 600 + r).split(tr_rows, y[tr_rows], g[tr_rows]))
            fit_rows, cal_rows = tr_rows[a], tr_rows[b]
            nb = neighbour_features(df, fit_rows, df["lat"].values, df["lon"].values, g)
            X = np.c_[Xb, nb]
            model, iso = fit_calibrated(X[fit_rows], y[fit_rows], X[cal_rows], y[cal_rows], SEED + r)
            raw = model.predict_proba(X[te_rows])[:, 1]; p = iso.predict(raw)

            fit_w = np.unique(wi[fit_rows]); dist, _ = cKDTree(W[fit_w]).query(W[wi[te_rows]])
            te = pd.DataFrame({"repeat": r, "buffer_km": buf, "well_key": g[te_rows], "saline": y[te_rows], "p": p, "raw": raw, "dist_km": dist,
                               "coast_km": df["coast_km"].values[te_rows]})
            tw = te.groupby("well_key").agg(saline=("saline", "max"), p=("p", "mean"), raw=("raw", "mean"), dist_km=("dist_km", "first"), coast_km=("coast_km", "first"))
            rows = []
            for sname, m in {"All India": np.ones(len(tw), bool), "Coastal belt": (tw["coast_km"] <= COAST_BELT_KM).values}.items():
                if m.sum() < 20 or tw["saline"].values[m].sum() == 0:
                    continue
                order = rank_order(tw["p"].values[m], tw["raw"].values[m])
                sc, _ = scores(tw["saline"].values[m], tw["p"].values[m], order)
                rows.append({"repeat": r, "buffer_km": buf, "subset": sname, "training_wells": int(train_w.sum()),
                             "median_dist_km": float(tw["dist_km"].median()), **sc})
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(path, index=False)
            tw.reset_index().assign(repeat=r, buffer_km=buf).to_csv(bpath, mode="a", header=not os.path.exists(bpath), index=False)
            print(f"  spatial repeat {r + 1} of {N_REPEATS_B}, buffer {buf} km done in {time.time() - t0:.0f} s", flush=True)
    summ = done.groupby(["buffer_km", "subset"]).agg(["mean", "min", "max"]).drop(columns="repeat", level=0)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(out, "spatial_summary_v1.csv"), index=False)
    print(summ[[c for c in summ.columns if c.startswith(("auc_mean", "pr_auc_mean", "capture_top10_mean", "brier_mean", "median_dist"))]].round(3).to_string())

    rows = pd.read_csv(bpath).drop_duplicates(["repeat", "buffer_km", "well_key"])
    bands = [0, 5, 10, 25, 50, 1e9]; labels = ["0-5", "5-10", "10-25", "25-50", "over 50"]
    rows["band"] = pd.cut(rows["dist_km"], bands, labels=labels, right=False)
    out_rows = []
    for band, gb in rows.groupby("band"):
        for (r, buf), gg in gb.groupby(["repeat", "buffer_km"]):
            if len(gg) < 20 or gg["saline"].sum() == 0:
                continue
            order = rank_order(gg["p"].values, gg["raw"].values)
            sc, _ = scores(gg["saline"].values, gg["p"].values, order)
            out_rows.append({"band_km": band, "repeat": r, "buffer_km": buf, **sc})
    bd = pd.DataFrame(out_rows)
    bsum = bd.groupby("band_km").agg(runs=("repeat", "size"), wells=("wells", "sum"), saline_wells=("saline_wells", "sum"),
                                     auc=("auc", "mean"), capture_top10=("capture_top10", "mean"), brier=("brier", "mean")).reset_index()
    bsum.to_csv(os.path.join(out, "spatial_by_distance_v1.csv"), index=False)
    print(bsum.round(3).to_string(index=False))
    return {"median_nn_km": float(np.median(nn[:, 1]))}


def stage_c(src, out):
    mc = os.path.join(src, "mc_draws_v1")
    if not os.path.exists(os.path.join(mc, "draws_model_20.npy")) or not os.path.exists(os.path.join(src, "rain_annual.csv")):
        print("  mc_draws_v1 or rain_annual.csv missing; Stage C skipped"); return {}
    risk = pd.read_csv(os.path.join(src, "risk_wells.csv"))
    rain = pd.read_csv(os.path.join(src, "rain_annual.csv")).set_index("well_key")
    rain = rain.reindex(risk["well_key"])
    rain = rain.apply(lambda c: c.fillna(c.median()))
    P = np.concatenate([np.load(os.path.join(mc, f"draws_model_{b:02d}.npy")) for b in range(1, 21)])
    yrs = pd.concat([pd.read_csv(os.path.join(mc, f"years_model_{b:02d}.csv")) for b in range(1, 21)], ignore_index=True)
    ycol = [c for c in yrs.columns if "year" in c.lower()][0]
    years = yrs[ycol].astype(int).astype(str).values
    R = rain[years].values.T
    anom = R / np.clip(rain.mean(axis=1).values, 1, None)

    M = 20; D = P.shape[0] // M; corr = np.zeros((M, P.shape[1]))
    for m in range(M):
        a = anom[m * D:(m + 1) * D]; p = P[m * D:(m + 1) * D].astype(float)
        a = a - a.mean(0); p = p - p.mean(0)
        corr[m] = (a * p).sum(0) / np.sqrt((a ** 2).sum(0) * (p ** 2).sum(0) + 1e-12)
    risk["rain_risk_corr"] = np.nanmean(corr, 0)

    lo = anom <= np.percentile(anom, 20, axis=0); hi = anom >= np.percentile(anom, 80, axis=0)
    risk["risk_dry"] = (P * lo).sum(0) / np.clip(lo.sum(0), 1, None)
    risk["risk_wet"] = (P * hi).sum(0) / np.clip(hi.sum(0), 1, None)
    risk[["well_key", "risk_class", "risk_mean", "rain_risk_corr", "risk_dry", "risk_wet"]].to_csv(os.path.join(out, "rain_direction_wells_v1.csv"), index=False)
    s = risk.groupby("risk_class").agg(wells=("risk_mean", "size"), median_corr=("rain_risk_corr", "median"),
                                       share_higher_when_dry=("rain_risk_corr", lambda c: float((c < 0).mean())),
                                       mean_risk_dry=("risk_dry", "mean"), mean_risk_wet=("risk_wet", "mean")).reset_index()
    s.to_csv(os.path.join(out, "rain_direction_summary_v1.csv"), index=False)
    print(s.round(3).to_string(index=False))
    return {}


def stage_d(src, df, out):
    rows = []
    base = df.groupby("well_key").size()
    for dec in (2, 3, 4):
        k = df["lat"].round(dec).astype(str) + "_" + df["lon"].round(dec).astype(str)
        rows.append({"rule": f"coordinates rounded to {dec} decimals", "wells": int(k.nunique())})
    idcols = [c for c in df.columns if any(s in c.lower() for s in ("station", "well_id", "wellid", "site_id", "siteid", "well_no", "wellno"))]
    for c in idcols:
        pairs = df[["well_key", c]].dropna().drop_duplicates()
        rows.append({"rule": f"identifier column {c}", "wells": int(pairs[c].nunique()),
                     "keys_with_several_ids": int((pairs.groupby("well_key")[c].nunique() > 1).sum()),
                     "ids_with_several_keys": int((pairs.groupby(c)["well_key"].nunique() > 1).sum())})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(out, "well_identity_v1.csv"), index=False)
    print(d.to_string(index=False)); print("  identifier columns found:", idcols if idcols else "none")
    return {}


def main():
    src, out = get_dirs()
    print("Reading from", src, "| writing to", out)
    df, feats = load_table(src)
    print(len(df), "records |", df["well_key"].nunique(), "wells | inputs:", feats, "+ neighbour inputs", flush=True)
    info = {}
    print("Stage A: forward test", flush=True); info.update(stage_a(df, feats, out))
    print("Stage B: spatial blocks with buffers", flush=True); info.update(stage_b(df, feats, out))
    print("Stage C: rainfall direction", flush=True); info.update(stage_c(src, out))
    print("Stage D: well identity", flush=True); info.update(stage_d(src, df, out))
    with open(os.path.join(out, "validation_run_info_v1.json"), "w") as f:
        json.dump({**info, "repeats_forward": N_REPEATS_A, "repeats_spatial": N_REPEATS_B, "buffers_km": BUFFERS_KM,
                   "block_deg": BLOCK_DEG, "quick_test": QUICK_TEST}, f, indent=2)
    print("Finished. All files are in", out)

if __name__ == "__main__":
    main()
