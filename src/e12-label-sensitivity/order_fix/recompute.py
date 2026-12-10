#!/usr/bin/env python3

from __future__ import annotations
import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

C = ["FRA", "DEU", "BEL"]
ALPHA_TX = {"FRA": 1.0, "DEU": 0.45, "BEL": 0.1}
ALPHA_MSG = {"FRA": 0.45, "DEU": 0.45, "BEL": 0.55}
EF = {"B01": 230, "B02": 1100, "B03": 700, "B04": 370, "B05": 950, "B06": 750,
      "B07": 1000, "B08": 1000, "B09": 0, "B10": 0, "B11": 0, "B12": 0,
      "B13": 0, "B14": 0, "B15": 0, "B16": 0, "B17": 500, "B18": 0, "B19": 0, "B20": 500}
NEIGH = {"FRA": ["BEL", "CHE", "DEU", "ESP", "ITA"],
         "DEU": ["AUT", "BEL", "CHE", "CZE", "DNK", "FRA", "NLD", "POL", "SWE", "NOR"],
         "BEL": ["FRA", "NLD", "DEU"]}
ISO2 = {"AUT": "AT", "BEL": "BE", "CHE": "CH", "CZE": "CZ", "DEU": "DE", "DNK": "DK",
        "ESP": "ES", "FRA": "FR", "ITA": "IT", "NLD": "NL", "NOR": "NO", "POL": "PL",
        "SWE": "SE"}


def proxies(root):
    econ = pd.read_csv(root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    ci = econ.pivot(index="date", columns="ISO", values="Value")
    local = pd.read_csv(root / "final_2024_inputs/daily_local_inputs_2024.csv", parse_dates=["date"])
    local.columns = [c.lstrip("\ufeff") for c in local.columns]
    flows = pd.read_csv(root / "final_2024_inputs/daily_incoming_flow_utc_mwh_2024.csv", parse_dates=["date"])
    flows.columns = [c.lstrip("\ufeff") for c in flows.columns]
    flows = flows.set_index("date")
    prod, cons = {}, {}
    for c in C:
        d = local[local.country == c].set_index("date")
        emis = sum(d[f"gen_{k}_mwh"].fillna(0) * ef for k, ef in EF.items())
        prod[c] = (emis / d.load_mwh).rename(c)
    for c in C:
        d = local[local.country == c].set_index("date")
        assert d.index.is_unique and len(d)==366 and (d.load_mwh>0).all()
        emis = prod[c] * d.load_mwh
        imp = 0.0
        for n in NEIGH[c]:
            edge = ISO2[n] + "_" + ISO2[c]
            if edge in flows.columns and n in prod:
                imp = imp + flows[edge].reindex(d.index).fillna(0) * prod[n].reindex(d.index).fillna(0)
        exp = 0.0
        for n in NEIGH[c]:
            edge = ISO2[c] + "_" + ISO2[n]
            if edge in flows.columns:
                exp = exp + flows[edge].reindex(d.index).fillna(0) * prod[c].reindex(d.index).fillna(0)
        cons[c] = ((emis + imp - exp) / d.load_mwh).rename(c)
    return pd.concat(prod.values(), axis=1), pd.concat(cons.values(), axis=1), ci


def msgnet_panels(root, ymap):
    pred = pd.read_csv(root / "next_experiments/runs/e1_strong_baselines_20261125_v2/predictions_e1_2024.csv", parse_dates=["target_date"])
    l2 = []
    for c in C:
        for s in [11, 22, 33]:
            f = pd.read_csv(root / f"next_experiments/e2a/inputs/final/msgnet__{c}__L2__s{s}/predictions.csv", parse_dates=["target_date"])
            f["country"] = c; f["seed"] = s; l2.append(f[["country", "target_date", "seed", "y_pred"]])
    l2 = pd.concat(l2)
    d = pred.merge(l2, on=["country", "target_date", "seed"])
    d = d.merge(ymap, on=["country", "target_date"])
    d["RLL"] = d.pred_L + d.country.map(ALPHA_MSG) * (d.y_pred - d.pred_L)
    panels = {}
    for k, col in [("L", "pred_L"), ("C", "pred_C"), ("R", "pred_R"), ("R_LL", "RLL")]:
        e = (d[col] - d.y).abs()
        piv = e.groupby([d.target_date, d.country]).mean().unstack()
        piv = piv.reindex(index=pd.date_range("2024-01-01", "2024-12-31"), columns=C)
        panels[k] = piv.to_numpy()
    return panels


def timexer_panels(root, ymap):
    with tarfile.open(root / "next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz") as a:
        fr = pd.concat([pd.read_csv(io.BytesIO(a.extractfile(f"tasks/external__timexer__{c}__natural/method_predictions/natural.csv").read()), parse_dates=["target_date"]) for c in C])
    fr = fr[["country", "seed", "target_date", "pred__local_alpha0", "pred__direct_C", "pred__fixed_R_02"]].rename(columns={"pred__local_alpha0": "L", "pred__direct_C": "C", "pred__fixed_R_02": "R"})
    ps = [pd.read_csv(f, parse_dates=["target_date"]) for f in sorted((root / "next_experiments/e1/inputs/l2_timexer_final").glob("*/predictions_2024.csv"))]
    l2 = pd.concat(ps)[["country", "seed", "target_date", "y_pred"]].rename(columns={"y_pred": "L2"})
    d = fr.merge(l2, on=["country", "seed", "target_date"]).merge(ymap, on=["country", "target_date"])
    d["RLL"] = d.L + d.country.map(ALPHA_TX) * (d.L2 - d.L)
    panels = {}
    for k, col in [("L", "L"), ("C", "C"), ("R", "R"), ("R_LL", "RLL")]:
        e = (d[col] - d.y).abs()
        piv = e.groupby([d.target_date, d.country]).mean().unstack()
        piv = piv.reindex(index=pd.date_range("2024-01-01", "2024-12-31"), columns=C)
        panels[k] = piv.to_numpy()
    return panels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prod, cons, ci = proxies(args.root)
    rows = []
    for c in C:
        off = ci[c].reindex(prod.index)
        rows.append({"country": c, "corr_prod": float(off.corr(prod[c])), "corr_cons": float(off.corr(cons[c])),
                     "mae_prod": float(np.abs(off - prod[c]).mean()), "mae_cons": float(np.abs(off - cons[c]).mean()),
                     "mean_official": float(off.mean()), "mean_prod": float(prod[c].mean()), "mean_cons": float(cons[c].mean())})
    pd.DataFrame(rows).to_csv(args.output / "proxy_correlation.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    labels = {"official": None, "prod_proxy": prod, "cons_proxy": cons}
    econ = pd.read_csv(args.root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    res = []
    detail = []
    for name, proxy in labels.items():
        if proxy is None:
            y = econ[econ.ISO.isin(C)][["ISO", "date", "Value"]].rename(columns={"ISO": "country", "date": "target_date", "Value": "y"})
        else:
            y = proxy.stack().rename("y").reset_index()
            y.columns = ["target_date", "country", "y"]
            y = y[["country", "target_date", "y"]].dropna()
        for backbone, fn, alpha in [("msgnet", msgnet_panels, None), ("timexer", timexer_panels, None)]:
            p = fn(args.root, y)
            assert all(v.shape == (366, 3) and np.isfinite(v).all() for v in p.values())
            for j,c in enumerate(C):
                detail.append(dict(label=name,backbone=backbone,country=c, R_minus_L=(p["R"]-p["L"])[:,j].mean(), cross=(p["R"]-p["R_LL"])[:,j].mean()))
            res.append({"label": name, "backbone": backbone,
                        "L_mae": float(p["L"].mean()), "R_mae": float(p["R"].mean()), "LL_mae": float(p["R_LL"].mean()),
                        "R_minus_L": float((p["R"] - p["L"]).mean()),
                        "cross": float((p["R"] - p["R_LL"]).mean()),
                        "local": float((p["R_LL"] - p["L"]).mean())})
    pd.DataFrame(detail).to_csv(args.output / "by_country.csv",index=False)
    out = pd.DataFrame(res)
    out.to_csv(args.output / "label_sensitivity.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
