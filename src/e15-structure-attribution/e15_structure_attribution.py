#!/usr/bin/env python3

from __future__ import annotations
import argparse, glob, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

COUNTRIES = ["FRA", "DEU", "BEL"]
ISO2 = {"BEL":"BE","CHE":"CH","DEU":"DE","ESP":"ES","ITA":"IT","AUT":"AT","CZE":"CZ",
        "DNK":"DK","NLD":"NL","POL":"PL","SWE":"SE","NOR":"NO","FRA":"FR"}
NEIGH = {"FRA":["BEL","CHE","DEU","ESP","ITA"],
         "DEU":["AUT","BEL","CHE","CZE","DNK","FRA","NLD","POL","SWE","NOR"],
         "BEL":["FRA","NLD","DEU"]}
ALPHA = {"msgnet": {"FRA":0.45,"DEU":0.45,"BEL":0.55},
         "timexer": {"FRA":1.0,"DEU":0.45,"BEL":0.1}}
LAGS = [1,2,3,7,14,28]
WEEKLY_SCALE = {"FRA":4.0911,"DEU":60.4219,"BEL":23.7459}  # 2024 D-7 naive MAE (paper nMAE)

def circ(n, draws=2000, block=14, seed=20261105):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n/block))
    st = rng.integers(0, n, size=(draws, nb))
    return ((st[:,:,None]+np.arange(block)[None,None,:])%n).reshape(draws,-1)[:,:n]

def ridge_fit(X, y, lam=1.0):
    X1 = np.column_stack([np.ones(len(X)), X])
    return np.linalg.solve(X1.T@X1 + lam*np.eye(X1.shape[1]), X1.T@y)

def ridge_pred(beta, X):
    return np.column_stack([np.ones(len(X)), X]) @ beta

def build_indicators(root):
    prep = root/"实验交接_20261120/研究实施/创新实验工程/data_readiness/20261109/prepared_v1"
    in24 = root/"final_2024_inputs"
    f1 = pd.read_csv(prep/"daily_incoming_flow_utc_mwh.csv", parse_dates=["date"])
    f2 = pd.read_csv(in24/"daily_incoming_flow_utc_mwh_2024.csv", parse_dates=["date"])
    flows = pd.concat([f1, f2], ignore_index=True)
    flows.columns = [c.lstrip("\ufeff") for c in flows.columns]
    l1 = pd.read_csv(prep/"daily_local_inputs.csv", parse_dates=["date"])
    l2 = pd.read_csv(in24/"daily_local_inputs_2024.csv", parse_dates=["date"])
    l2.columns = [c.lstrip("\ufeff") for c in l2.columns]
    loads = pd.concat([l1[["country","date","load_mwh"]], l2[["country","date","load_mwh"]]], ignore_index=True)
    econ = pd.read_csv(root/"实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    ci = econ.pivot(index="date", columns="ISO", values="Value")
    flows = flows.set_index("date")
    out = {}
    for c in COUNTRIES:
        days = pd.date_range("2019-01-01","2024-12-31",freq="D")
        ld = loads[loads.country==c].set_index("date").load_mwh.reindex(days)
        y = ci[c].reindex(days)
        x1 = pd.Series(0.0, index=days); x2 = pd.Series(0.0, index=days)
        for n in NEIGH[c]:
            col = ISO2[n]+"_"+ISO2[c]
            f = flows[col].reindex(days) if col in flows.columns else pd.Series(np.nan, index=days)
            x1 = x1 + f.fillna(0)
            x2 = x2 + f.fillna(0)*(ci[n].reindex(days).fillna(y) - y)
        x1 = x1/ld; x2 = x2/ld
        # X3: residual of X2 on local CI lags
        feat = pd.DataFrame({f"lag{k}": y.shift(k) for k in LAGS})
        valid = feat.notna().all(axis=1) & x2.notna()
        x3 = pd.Series(np.nan, index=days)
        for fit_end, apply_years in [("2021-12-31",[2022]),("2022-12-31",[2023,2024])]:
            tr = valid & (days<=fit_end)
            beta = ridge_fit(feat[tr].to_numpy(float), x2[tr].to_numpy(float))
            ap = valid & days.year.isin(apply_years)
            x3[ap] = x2[ap] - ridge_pred(beta, feat[ap].to_numpy(float))
        out[c] = pd.DataFrame({"x1":x1,"x2":x2,"x3":x3,"load":ld,"ci":y})
    return out

def outcome_panels(root):
    
    econ = pd.read_csv(root/"实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    lab = econ[econ.ISO.isin(COUNTRIES)][["ISO","date","Value"]].rename(columns={"ISO":"country","date":"target_date","Value":"y"})
    panels = {}
    # --- 2024 MSGNet (E2a) ---
    pred = pd.read_csv(root/"next_experiments/e2a/inputs/predictions_per_seed_frozen.csv", parse_dates=["target_date"])
    l2s = []
    for c in COUNTRIES:
        for s in [11,22,33]:
            f = pd.read_csv(root/f"next_experiments/e2a/inputs/final/msgnet__{c}__L2__s{s}/predictions.csv", parse_dates=["target_date"])
            f["country"]=c; f["seed"]=s; l2s.append(f[["country","target_date","seed","y_pred"]])
    d = pred.merge(pd.concat(l2s), on=["country","target_date","seed"]).merge(lab, on=["country","target_date"])
    d["a"]=d.country.map(ALPHA["msgnet"]); d["RLL"]=d.pred_L+d.a*(d.y_pred-d.pred_L)
    d["cross"]=(d.pred_R-d.y).abs()-(d.RLL-d.y).abs()
    panels[("msgnet",2024)] = d.groupby(["country","target_date"]).cross.mean().unstack(0)
    # --- 2024 TimeXer (E1) ---
    with tarfile.open(root/"next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz") as a:
        fr = pd.concat([pd.read_csv(io.BytesIO(a.extractfile(f"tasks/external__timexer__{c}__natural/method_predictions/natural.csv").read()), parse_dates=["target_date"]) for c in COUNTRIES])
    fr = fr[["country","seed","target_date","pred__local_alpha0","pred__fixed_R_02"]].rename(columns={"pred__local_alpha0":"L","pred__fixed_R_02":"R"})
    ps = [pd.read_csv(f, parse_dates=["target_date"]) for f in sorted(glob.glob(str(root/"next_experiments/e1/inputs/l2_timexer_final/*/predictions_2024.csv")))]
    d = fr.merge(pd.concat(ps)[["country","seed","target_date","y_pred"]].rename(columns={"y_pred":"L2"}), on=["country","seed","target_date"]).merge(lab, on=["country","target_date"])
    d["a"]=d.country.map(ALPHA["timexer"]); d["RLL"]=d.L+d.a*(d.L2-d.L)
    d["cross"]=(d.R-d.y).abs()-(d.RLL-d.y).abs()
    panels[("timexer",2024)] = d.groupby(["country","target_date"]).cross.mean().unstack(0)
    # --- 2022/2023 both backbones (E4 dev replay) ---
    for backbone in ["msgnet","timexer"]:
        for phase, year in [("validation",2022),("development",2023)]:
            frozen = pd.read_csv(root/f"cdr_fusion/replay_v1_all_units/data/dev/{backbone}__natural__{phase}.csv", parse_dates=["target_date"])
            frozen = frozen[frozen.scenario=="natural"][["country","seed","target_date","y_true","y_pred_local","y_pred_cross"]]
            l2dir = "e4/inputs/l2_msgnet" if backbone=="msgnet" else "e1/inputs/l2_timexer"
            pieces = [pd.read_csv(f, parse_dates=["target_date"]) for f in sorted(glob.glob(str(root/f"next_experiments/{l2dir}/l2_*"/"predictions.csv")))]
            l2 = pd.concat([x[x.split==phase] for x in pieces])[["country","seed","target_date","y_pred"]].rename(columns={"y_pred":"L2"})
            m = frozen.merge(l2, on=["country","seed","target_date"])
            m["a"]=m.country.map(ALPHA[backbone])
            m["R"]=m.y_pred_local+m.a*(m.y_pred_cross-m.y_pred_local); m["RLL"]=m.y_pred_local+m.a*(m.L2-m.y_pred_local)
            m["cross"]=(m.R-m.y_true).abs()-(m.RLL-m.y_true).abs()
            panels[(backbone,year)] = m.groupby(["country","target_date"]).cross.mean().unstack(0)
    return panels

def cell_assign(ind, year):
    
    cells = {}
    thr = {}
    for c in COUNTRIES:
        d23 = ind[c][ind[c].index.year==2023]
        t1 = d23.x1.quantile([1/3,2/3]).to_numpy(); t3 = d23.x3.quantile([1/3,2/3]).to_numpy()
        thr[c] = {"x1":t1.tolist(),"x3":t3.tolist()}
        d = ind[c][ind[c].index.year==year]
        hi1 = d.x1>t1[1]; hi3 = d.x3>t3[1]; lo3 = d.x3<t3[0]; lo1 = d.x1<t1[0]
        cells[c] = pd.DataFrame({"hi1":hi1,"hi3":hi3,"lo3":lo3,"lo1":lo1}, index=d.index)
    return cells, thr

def cell_stats(cross, cells, year):
    
    rows = {}
    for c in COUNTRIES:
        d = cross[c][cross[c].index.year==year]
        ce = cells[c]
        common = d.index.intersection(ce.index)
        d = d.loc[common]; ce = ce.loc[common]
        rows[c] = {
            "hi1_hi3": float(d[ce.hi1 & ce.hi3].mean()) if (ce.hi1&ce.hi3).any() else np.nan,
            "hi1_lo3": float(d[ce.hi1 & ce.lo3].mean()) if (ce.hi1&ce.lo3).any() else np.nan,
            "hi1": float(d[ce.hi1].mean()) if ce.hi1.any() else np.nan,
            "lo1": float(d[ce.lo1].mean()) if ce.lo1.any() else np.nan,
            "all": float(d.mean()),
            "n_hi1_hi3": int((ce.hi1&ce.hi3).sum()), "n_hi1_lo3": int((ce.hi1&ce.lo3).sum()),
        }
    eq = {k: float(np.nanmean([rows[c][k] for c in COUNTRIES])) for k in ["hi1_hi3","hi1_lo3","hi1","lo1","all"]}
    return rows, eq

def boot_contrast(cross, cells, year, cond_fn, draws=2000):
    
    series = {}
    for c in COUNTRIES:
        d = cross[c][cross[c].index.year==year]
        ce = cells[c].loc[d.index]
        a, b = cond_fn(ce)
        series[c] = pd.DataFrame({"a": d.where(a), "b": d.where(b)})
    # unpaired set-mean difference per country, then equal-weight
    diffs = {c: float(series[c].a.mean() - series[c].b.mean()) for c in COUNTRIES}
    obs = float(np.nanmean(list(diffs.values())))
    n = len(series[COUNTRIES[0]])
    idx = circ(n, draws=draws)
    boots = []
    for c in COUNTRIES:
        a = series[c].a.to_numpy(); b = series[c].b.to_numpy()
        boots.append(np.nanmean(a[idx], axis=1) - np.nanmean(b[idx], axis=1))
    boot = np.nanmean(np.vstack(boots), axis=0)
    lo, hi = np.quantile(boot, [.025,.975])
    return {"diff": obs, "lo": float(lo), "hi": float(hi), "by_country": diffs}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root; out = args.output; out.mkdir(parents=True, exist_ok=True)
    ind = build_indicators(root)
    # PREREG: freeze grid on 2023 before touching 2024 outcomes
    cells23, thr = cell_assign(ind, 2023)
    prereg = {
        "frozen_on": "2023", "indicators": {
            "X1": "sum_e flow_{e->j,s} / load_{j,s}, s = target day D-2",
            "X2": "sum_e flow_{e->j,s} * (CI_e,s - CI_j,s) / load_{j,s}",
            "X3": "X2 - ridge(X2 ~ local CI lags 1/2/3/7/14/28); fit 2019-2021 for 2022 days, fit 2019-2022 for 2023-2024 days"},
        "terciles_2023_per_country": thr,
        "primary_contrast": "2024: mean cross | X1 high & X3 high  -  mean cross | X1 high & X3 low; cross = |R_cross-y|-|R_LL-y|; per-country then equal-weight; 14-day circular block bootstrap 2000; hypothesis: diff < 0",
        "secondary": ["X1 high vs low (main exposure effect)", "3x3 grid cell means", "leave-one-country-out", "2022/2023 with frozen thresholds"]}
    (out/"prereg_e15.json").write_text(json.dumps(prereg, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("prereg frozen. thresholds:", json.dumps(thr, indent=1))
    # outcomes
    panels = outcome_panels(root)
    results = {}
    for (bb, year), cross in panels.items():
        cells, _ = cell_assign(ind, year)
        rows, eq = cell_stats(cross, cells, year)
        prim = boot_contrast(cross, cells, year, lambda ce: (ce.hi1 & ce.hi3, ce.hi1 & ce.lo3))
        expo = boot_contrast(cross, cells, year, lambda ce: (ce.hi1, ce.lo1))
        # normalized outcome: divide each country's cross by its weekly-naive scale (paper nMAE logic)
        crossn = cross.copy()
        for c in COUNTRIES:
            crossn[c] = cross[c] / WEEKLY_SCALE[c]
        primn = boot_contrast(crossn, cells, year, lambda ce: (ce.hi1 & ce.hi3, ce.hi1 & ce.lo3))
        exon = boot_contrast(crossn, cells, year, lambda ce: (ce.hi1, ce.lo1))
        results[f"{bb}_{year}"] = {"cells": rows, "equal": eq,
            "primary_hi3_vs_lo3_within_hi1": prim, "exposure_hi_vs_lo": expo,
            "primary_normalized": primn, "exposure_normalized": exon}
        print(f"\n== {bb} {year} ==")
        print("equal cell means:", {k: round(v,4) for k,v in eq.items()})
        print("primary (hi3-lo3 | hi1):", round(prim["diff"],4), [round(prim["lo"],4), round(prim["hi"],4)], {c: round(v,4) for c,v in prim["by_country"].items()})
        print("primary NORMALIZED:", round(primn["diff"],4), [round(primn["lo"],4), round(primn["hi"],4)], {c: round(v,4) for c,v in primn["by_country"].items()})
        print("exposure (hi1-lo1):", round(expo["diff"],4), [round(expo["lo"],4), round(expo["hi"],4)])
    (out/"e15_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=float)+"\n", encoding="utf-8")
    # flat CSV
    flat = []
    for key, r in results.items():
        bb, yr = key.rsplit("_",1)
        for name, v in [("primary_hi3_vs_lo3_within_hi1", r["primary_hi3_vs_lo3_within_hi1"]), ("exposure_hi_vs_lo", r["exposure_hi_vs_lo"]), ("primary_normalized", r["primary_normalized"]), ("exposure_normalized", r["exposure_normalized"])]:
            flat.append({"backbone":bb,"year":yr,"contrast":name,"diff":v["diff"],"lo":v["lo"],"hi":v["hi"], **{f"diff_{c}": v["by_country"][c] for c in COUNTRIES}})
    pd.DataFrame(flat).to_csv(out/"e15_contrasts.csv", index=False)
    print("\nsaved", out)

if __name__ == "__main__":
    main()
