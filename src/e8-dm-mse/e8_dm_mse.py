#!/usr/bin/env python3

from __future__ import annotations
import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

C = ["FRA", "DEU", "BEL"]
ALPHA_TX = {"FRA": 1.0, "DEU": 0.45, "BEL": 0.1}
ALPHA_MSG = {"FRA": 0.45, "DEU": 0.45, "BEL": 0.55}


def nw_var(x, lag=14):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    gamma0 = np.dot(x, x) / n
    s = gamma0
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        gk = np.dot(x[k:], x[:-k]) / n
        s += 2 * w * gk
    return max(s, 1e-12)


def dm(ea, eb, loss="mse", lag=14):
    if loss == "mse":
        la, lb = (ea ** 2).mean(axis=1), (eb ** 2).mean(axis=1)
    else:
        la, lb = np.abs(ea).mean(axis=1), np.abs(eb).mean(axis=1)
    d = la - lb
    n = len(d)
    stat = d.mean() / np.sqrt(nw_var(d, lag) / n)
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))
    return float(d.mean()), float(stat), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    args.output.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    # MSGNet main
    e = pd.read_csv(root / "next_experiments/runs/e1_strong_baselines_20261125_v2/errors_seed_averaged_e1.csv", parse_dates=["target_date"])
    panels = {}
    for m in ["L", "C", "R", "latest", "weekly", "equal"]:
        p = e[e.method == m].pivot(index="target_date", columns="country", values="abs_error").reindex(index=dates, columns=C)
        panels[("msgnet", m)] = p.to_numpy(float)
    # E2a reconstruction
    pred = pd.read_csv(root / "next_experiments/e2a/inputs/predictions_per_seed_frozen.csv", parse_dates=["target_date"])
    l2 = []
    for c in C:
        for s in [11, 22, 33]:
            f = pd.read_csv(root / f"next_experiments/e2a/inputs/final/msgnet__{c}__L2__s{s}/predictions.csv", parse_dates=["target_date"])
            f["country"] = c; f["seed"] = s; l2.append(f[["country", "target_date", "seed", "y_pred"]])
    l2 = pd.concat(l2)
    econ = pd.read_csv(root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    lab = econ[econ.ISO.isin(C)][["ISO", "date", "Value"]].rename(columns={"ISO": "country", "date": "target_date", "Value": "y"})
    d = pred.merge(l2, on=["country", "target_date", "seed"]).merge(lab, on=["country", "target_date"])
    d["RLL"] = d.pred_L + d.country.map(ALPHA_MSG) * (d.y_pred - d.pred_L)
    for k, col in [("R_cross", "pred_R"), ("R_LL", "RLL"), ("L2", "y_pred")]:
        d["ae_" + k] = (d[col] - d.y).abs()
    g = d.groupby(["country", "target_date"])[["ae_R_cross", "ae_R_LL", "ae_L2"]].mean().reset_index()
    for k in ["R_cross", "R_LL", "L2"]:
        panels[("msgnet", k)] = g.pivot(index="target_date", columns="country", values="ae_" + k).reindex(index=dates, columns=C).to_numpy(float)
    # TimeXer 2024
    with tarfile.open(root / "next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz") as a:
        fr = pd.concat([pd.read_csv(io.BytesIO(a.extractfile(f"tasks/external__timexer__{c}__natural/method_predictions/natural.csv").read()), parse_dates=["target_date"]) for c in C])
    tx = fr[["country", "seed", "target_date", "pred__local_alpha0", "pred__direct_C", "pred__fixed_R_02"]].rename(columns={"pred__local_alpha0": "L", "pred__direct_C": "C", "pred__fixed_R_02": "R"})
    ps = [pd.read_csv(f, parse_dates=["target_date"]) for f in sorted((root / "next_experiments/e1/inputs/l2_timexer_final").glob("*/predictions_2024.csv"))]
    l2tx = pd.concat(ps)[["country", "seed", "target_date", "y_pred"]].rename(columns={"y_pred": "L2"})
    m = tx.merge(l2tx, on=["country", "seed", "target_date"]).merge(lab, on=["country", "target_date"])
    m["RLL"] = m.L + m.country.map(ALPHA_TX) * (m.L2 - m.L)
    for k, col in [("L", "L"), ("C", "C"), ("R", "R"), ("R_LL", "RLL")]:
        m["ae_" + k] = (m[col] - m.y).abs()
    gt = m.groupby(["country", "target_date"])[["ae_L", "ae_C", "ae_R", "ae_R_LL"]].mean().reset_index()
    for k in ["L", "C", "R", "R_LL"]:
        panels[("timexer", k)] = gt.pivot(index="target_date", columns="country", values="ae_" + k).reindex(index=dates, columns=C).to_numpy(float)
    rows = []
    for backbone, a, b in [("msgnet", "R", "L"), ("msgnet", "R_cross", "R_LL"), ("msgnet", "R_LL", "L"),
                           ("msgnet", "R_cross", "L"), ("timexer", "R", "L"), ("timexer", "R", "R_LL"),
                           ("timexer", "R_LL", "L")]:
        A = panels[(backbone, a)]; B = panels[(backbone, b)]
        row = {"backbone": backbone, "candidate": a, "reference": b}
        for loss in ["mae", "mse"]:
            dmv, stat, p = dm(A, B, loss)
            row[loss + "_diff"] = dmv
            row[loss + "_dm"] = stat
            row[loss + "_p"] = p
        row["mae_a"] = float(np.abs(A).mean()); row["mae_b"] = float(np.abs(B).mean())
        row["mse_a"] = float((A ** 2).mean()); row["mse_b"] = float((B ** 2).mean())
        row["mse_ratio"] = row["mse_a"] / row["mse_b"]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "dm_mse.csv", index=False)
    print(frame.round(4).to_string(index=False))
    print("\nEqual-country MSE ratios:")
    print(frame[["backbone", "candidate", "reference", "mse_ratio"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
