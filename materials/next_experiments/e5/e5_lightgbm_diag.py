#!/usr/bin/env python3

from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

COUNTRIES = ["FRA", "DEU", "BEL"]


def features(batch):
    x = batch["x_raw"]
    n, d, f = x.shape
    return np.concatenate([x.reshape(n, d * f),
                           batch["available_mask"].reshape(n, d * f),
                           batch["target_calendar"]], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    code = root / "实验交接_20261120/研究实施/rq1_deep_models"
    sys.path.insert(0, str(code))
    from load_windows import load_windows
    args.output.mkdir(parents=True, exist_ok=True)
    econ = pd.read_csv(root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    rows = []
    for country in COUNTRIES:
        tr = load_windows(country, "C", "train", folder=code / "data/windows_28d_v1")
        va = load_windows(country, "C", "validation", folder=code / "data/windows_28d_v1")
        de = load_windows(country, "C", "development", folder=code / "data/windows_28d_v1")
        Xtr, ytr = features(tr), tr["y_raw"]
        Xva, yva = features(va), va["y_raw"]
        Xde, yde = features(de), de["y_raw"]
        model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31,
                                  min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                                  reg_lambda=1.0, random_state=11, n_jobs=2, verbosity=-1)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l1",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        pred = model.predict(Xde)
        mae = float(np.abs(pred - yde).mean())
        series = econ[econ.ISO == country].set_index("date").Value.sort_index()
        dates = pd.to_datetime(de["target_dates"])
        latest = series.shift(2).reindex(dates).to_numpy()
        weekly = series.shift(7).reindex(dates).to_numpy()
        latest_mae = float(np.abs(yde - latest).mean())
        weekly_mae = float(np.abs(yde - weekly).mean())
        rows.append({"country": country, "lightgbm_mae": mae, "latest_mae": latest_mae,
                     "weekly_mae": weekly_mae, "best_iteration": model.best_iteration_,
                     "n_train": len(ytr), "n_features": Xtr.shape[1],
                     "ratio_to_latest": mae / latest_mae})
        print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "lightgbm_2023_diag.csv", index=False)
    equal = frame[["lightgbm_mae", "latest_mae", "weekly_mae"]].mean().to_dict()
    equal["ratio_to_latest"] = equal["lightgbm_mae"] / equal["latest_mae"]
    (args.output / "equal_country.csv").write_text(
        "\n".join(f"{k},{v}" for k, v in equal.items()) + "\n", encoding="utf-8")
    print(frame.to_string(index=False))
    print(equal)


if __name__ == "__main__":
    main()
