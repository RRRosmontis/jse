#!/usr/bin/env python3

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

COUNTRIES = ["FRA", "DEU", "BEL"]


def features(z):
    x = z["x_raw"]
    n, d, f = x.shape
    return np.concatenate([x.reshape(n, d * f),
                           z["available_mask"].reshape(n, d * f),
                           z["target_calendar"]], axis=1)


def fit_predict(X, y, lag2, fit, val, dev):
    model = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=31,
                              min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                              reg_lambda=1.0, random_state=11, n_jobs=2, verbosity=-1)
    model.fit(X[fit], y[fit], eval_set=[(X[val], y[val])], eval_metric="l1",
              callbacks=[lgb.early_stopping(150, verbose=False)])
    return model.predict(X[dev]), model.best_iteration_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    econ = pd.read_csv(args.root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    rows = []
    for country in COUNTRIES:
        z = np.load(args.windows / "arrays" / f"{country}_C.npz", allow_pickle=False)
        dates = pd.to_datetime(z["target_dates"])
        y = z["y_raw"]
        series = econ[econ.ISO == country].set_index("date").Value.sort_index()
        lag2 = series.shift(2).reindex(dates).to_numpy(float)
        train = z["split"] == "train"
        fit = train & (dates <= "2022-12-31")
        val = train & (dates >= "2023-01-01")
        dev = z["split"] == "development"
        X = features(z)
        y_dev = series.reindex(dates[dev]).to_numpy(float)
        level_pred, level_iter = fit_predict(X, y, lag2, fit, val, dev)
        delta_pred, delta_iter = fit_predict(X, y - lag2, lag2, fit, val, dev)
        delta_pred = delta_pred + lag2[dev]
        latest = series.shift(2).reindex(dates[dev]).to_numpy(float)
        rows.append({"country": country,
                     "level_mae": float(np.abs(level_pred - y_dev).mean()),
                     "delta_mae": float(np.abs(delta_pred - y_dev).mean()),
                     "latest_mae": float(np.abs(y_dev - latest).mean()),
                     "weekly_mae": float(np.abs(y_dev - series.shift(7).reindex(dates[dev]).to_numpy(float)).mean()),
                     "level_iter": level_iter, "delta_iter": delta_iter,
                     "n_fit": int(fit.sum()), "n_features": int(X.shape[1])})
        print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "lightgbm_2024_rebuilt.csv", index=False)
    print(frame.to_string(index=False))
    print("equal", frame[["level_mae", "delta_mae", "latest_mae", "weekly_mae"]].mean().round(4).to_dict())


if __name__ == "__main__":
    main()
