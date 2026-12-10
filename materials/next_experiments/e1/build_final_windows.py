#!/usr/bin/env python3

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/mnt/A/documents/edu/papers/9_系统工程学报/materials")
PREP = ROOT / "实验交接_20261120/研究实施/创新实验工程/data_readiness/20261109/prepared_v1"
IN24 = ROOT / "final_2024_inputs"
V1 = ROOT / "实验交接_20261120/研究实施/rq1_deep_models/data/windows_28d_v1"
OUT = Path("/root/work/build/windows_final")
COUNTRIES = ["FRA", "DEU", "BEL"]
NEIGH = {"FRA": ["BEL", "CHE", "DEU", "ESP", "ITA"],
         "DEU": ["AUT", "BEL", "CHE", "CZE", "DNK", "FRA", "NLD", "POL", "SWE", "NOR"],
         "BEL": ["FRA", "NLD", "DEU"]}
ISO2 = {"AUT": "AT", "BEL": "BE", "CHE": "CH", "CZE": "CZ", "DEU": "DE", "DNK": "DK",
        "ESP": "ES", "FRA": "FR", "ITA": "IT", "NLD": "NL", "NOR": "NO", "POL": "PL",
        "SWE": "SE"}
CAL = ["dow_sin", "dow_cos", "month_sin", "month_cos", "annual_sin", "annual_cos"]


def cal(dates):
    d = pd.DatetimeIndex(dates)
    year_days = np.where(d.is_leap_year, 366., 365.)
    a = [2 * np.pi * d.dayofweek.to_numpy() / 7, 2 * np.pi * (d.month.to_numpy() - 1) / 12,
         2 * np.pi * (d.dayofyear.to_numpy() - 1) / year_days]
    return np.column_stack([f(x) for x in a for f in (np.sin, np.cos)]).astype("float32")


def load_daily():
    a = pd.read_csv(PREP / "daily_local_inputs.csv", parse_dates=["date"])
    b = pd.read_csv(IN24 / "daily_local_inputs_2024.csv", parse_dates=["date"])
    b.columns = [c.lstrip("\ufeff") for c in b.columns]
    cols = [c for c in a.columns if c in b.columns]
    local = pd.concat([a[cols], b[cols]], ignore_index=True)
    f1 = pd.read_csv(PREP / "daily_incoming_flow_utc_mwh.csv", parse_dates=["date"])
    f2 = pd.read_csv(IN24 / "daily_incoming_flow_utc_mwh_2024.csv", parse_dates=["date"])
    f2.columns = [c.lstrip("\ufeff") for c in f2.columns]
    flows = pd.concat([f1, f2], ignore_index=True)
    h1 = pd.read_csv(PREP / "daily_incoming_flow_complete_hours.csv", parse_dates=["date"])
    h2 = pd.read_csv(IN24 / "daily_incoming_flow_complete_hours_2024.csv", parse_dates=["date"])
    h2.columns = [c.lstrip("\ufeff") for c in h2.columns]
    fh = pd.concat([h1, h2], ignore_index=True)
    hours = {}
    for c in COUNTRIES:
        x = pd.read_csv(PREP / f"{c}_daily_complete_hours.csv", parse_dates=["date"])
        y = pd.read_csv(IN24 / f"{c}_daily_complete_hours_2024.csv", parse_dates=["date"])
        y.columns = [z.lstrip("\ufeff") for z in y.columns]
        hours[c] = pd.concat([x, y], ignore_index=True)
    econ = pd.read_csv(ROOT / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    return local, flows, fh, hours, econ


def main():
    local, flows, fh, hours, econ = load_daily()
    days = pd.date_range("2019-01-01", "2024-12-31", freq="D")
    targets_train = pd.date_range("2019-02-01", "2023-12-30", freq="D")
    targets_dev = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    targets = targets_train.append(targets_dev)
    split = np.array(["train"] * len(targets_train) + ["development"] * len(targets_dev))
    cutoff = targets - pd.Timedelta(days=2)
    hist = cutoff.to_numpy(dtype="datetime64[D]")[:, None] - np.arange(27, -1, -1).astype("timedelta64[D]")
    off = days.get_indexer(hist.reshape(-1)).reshape(len(targets), 28)
    assert (off >= 0).all()
    fit_pos = np.unique(off[split == "train"])
    fit_days = days[fit_pos]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "arrays").mkdir(exist_ok=True)
    (OUT / "preprocessing").mkdir(exist_ok=True)
    for c in COUNTRIES:
        v1 = json.loads((V1 / "preprocessing" / f"{c}.json").read_text(encoding="utf-8"))
        names = v1["feature_names"]
        daily = local[local.country == c].set_index("date").reindex(days)
        hours_c = hours[c].set_index("date").reindex(days)
        flow = flows.set_index("date").reindex(days)
        ci = econ.pivot(index="date", columns="ISO", values="Value")
        flags = econ.pivot(index="date", columns="ISO", values="FLAG")
        frame = pd.DataFrame(index=days)
        frame["load_mwh"] = daily.load_mwh
        for n in names:
            if n.startswith("gen_"):
                frame[n] = daily[n]
            elif n.startswith("neighbor_ci_"):
                frame[n] = ci[n.replace("neighbor_ci_", "")]
            elif n.startswith("flow_"):
                parts = n.replace("flow_", "").replace("_mwh", "").split("_to_")
                src, dst = parts
                edge = ISO2[src] + "_" + ISO2[dst]
                frame[n] = flow[edge] if edge in flow.columns else np.nan
            elif n == "local_ci":
                frame[n] = ci[c]
            elif n == "load_mwh":
                pass
            else:
                raise ValueError(n)
        # availability
        avail = pd.DataFrame(index=days)
        for n in names:
            if n == "load_mwh":
                avail[n] = hours_c.load.eq(24)
            elif n.startswith("gen_"):
                psr = n.replace("gen_", "").replace("_mwh", "")
                avail[n] = hours_c[psr].eq(24)
            elif n.startswith("neighbor_ci_"):
                avail[n] = frame[n].notna()
            elif n.startswith("flow_"):
                parts = n.replace("flow_", "").replace("_mwh", "").split("_to_")
                edge = ISO2[parts[0]] + "_" + ISO2[parts[1]]
                avail[n] = fh.set_index("date")[edge].reindex(days).eq(24) if edge in fh.columns else False
            elif n == "local_ci":
                avail[n] = frame[n].notna()
        train_src = frame.iloc[fit_pos]
        median = train_src.median().to_numpy("float64")
        mean = train_src.mean().to_numpy("float64")
        std = train_src.std(ddof=0).to_numpy("float64")
        scale = np.where(std <= 1e-12, 1.0, std)
        raw = frame.to_numpy("float64")[off]
        av = avail.to_numpy(bool)[off]
        scaled = ((np.where(av, raw, median) - mean) / scale).astype("float32")
        y = ci[c].reindex(targets).to_numpy("float64").copy()
        y[split == "development"] = np.nan
        y_mean = float(np.nanmean(y[split == "train"]))
        y_std = float(np.nanstd(y[split == "train"]))
        y_scaled = ((y - y_mean) / y_std).astype("float32")
        hcal = cal(hist.reshape(-1)).reshape(len(targets), 28, 6)
        tcal = cal(targets)
        target_is_N = flags[c].reindex(targets).eq("N").to_numpy()
        all_N = flags[COUNTRIES].eq("N").all(axis=1).reindex(targets).to_numpy()
        np.savez_compressed(
            OUT / "arrays" / f"{c}_C.npz", split=split,
            target_is_N=target_is_N, all_three_targets_N=all_N,
            sample_id=np.array([f"{c}_{d:%Y%m%d}" for d in targets]),
            history_dates=hist, target_dates=targets.to_numpy("datetime64[D]"),
            cutoff_dates=cutoff.to_numpy("datetime64[D]"),
            issue_time_utc=np.array([str((d - pd.Timedelta(days=1)).tz_localize("UTC") + pd.Timedelta(hours=18)) for d in targets]),
            x_raw=raw, x_scaled=scaled, available_mask=av, historical_calendar=hcal,
            target_calendar=tcal, y_raw=y, y_scaled=y_scaled,
            feature_names=np.array(names), calendar_names=np.array(CAL))
        pre = dict(country=c, feature_names=names, median=median.tolist(), mean=mean.tolist(),
                   population_std=std.tolist(), scale=scale.tolist(),
                   constant_training_feature=(std <= 1e-12).tolist(),
                   fit_source_dates=[str(x.date()) for x in fit_days],
                   fit_source_day_count=len(fit_days), target_mean=y_mean, target_scale=y_std,
                   target_fit_count=int((split == "train").sum()), rule=v1["rule"])
        (OUT / "preprocessing" / f"{c}.json").write_text(json.dumps(pre, ensure_ascii=False), encoding="utf-8")
        print(c, raw.shape, "fit", len(fit_days), "local_ci", mean[-1], scale[-1], "target", y_mean, y_std, flush=True)
    cfg = {"history_days": 28, "cutoff_days_before_target": 2, "source_day_start": "2019-01-01",
           "source_day_end": "2024-12-31", "splits": {"train": ["2019-02-01", "2023-12-30"],
           "development": ["2024-01-01", "2024-12-31"]}}
    (OUT / "config_snapshot.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
