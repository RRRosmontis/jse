#!/usr/bin/env python3

from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd

COUNTRIES = ["FRA", "DEU", "BEL"]
ALPHA = {"msgnet": {"FRA": 0.45, "DEU": 0.45, "BEL": 0.55},
         "timexer": {"FRA": 1.0, "DEU": 0.45, "BEL": 0.1}}
PHASES = {"validation": 2022, "development": 2023}


def circ(n, draws=2000, block=14, seed=20261105):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, -1)[:, :n]


def phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    args.output.mkdir(parents=True, exist_ok=True)
    l2_dirs = {"msgnet": root / "next_experiments/e4/inputs/l2_msgnet",
               "timexer": root / "next_experiments/e1/inputs/l2_timexer"}
    rows = []
    for backbone in ["msgnet", "timexer"]:
        for phase, year in PHASES.items():
            frozen = pd.read_csv(root / f"cdr_fusion/replay_v1_all_units/data/dev/{backbone}__natural__{phase}.csv",
                                 parse_dates=["target_date"])
            frozen = frozen[frozen.scenario == "natural"][
                ["country", "seed", "target_date", "y_true", "y_pred_local", "y_pred_cross"]]
            pieces = [pd.read_csv(f, parse_dates=["target_date"])
                      for f in sorted(glob.glob(str(l2_dirs[backbone] / "l2_*" / "predictions.csv")))]
            l2 = pd.concat([d[d.split == phase] for d in pieces])[
                ["country", "seed", "target_date", "y_pred"]].rename(columns={"y_pred": "L2"})
            m = frozen.merge(l2, on=["country", "seed", "target_date"], validate="one_to_one")
            m["alpha"] = m.country.map(ALPHA[backbone])
            m["R"] = m.y_pred_local + m.alpha * (m.y_pred_cross - m.y_pred_local)
            m["LL"] = m.y_pred_local + m.alpha * (m.L2 - m.y_pred_local)
            for key, col in [("L", "y_pred_local"), ("C", "y_pred_cross"), ("R", "R"), ("LL", "LL")]:
                m["e" + key] = (m[col] - m.y_true).abs()
            g = m.groupby(["country", "target_date"])[["eL", "eC", "eR", "eLL"]].mean().reset_index()
            dates = pd.date_range(g.target_date.min(), g.target_date.max(), freq="D")
            panels = {k: g.pivot(index="target_date", columns="country", values="e" + k)
                          .reindex(index=dates, columns=COUNTRIES).to_numpy() for k in ["L", "C", "R", "LL"]}
            idx = circ(len(dates))
            row = {"backbone": backbone, "year": year, "n_days": len(dates)}
            for k in ["L", "C", "R", "LL"]:
                row[k + "_mae"] = float(panels[k].mean())
            for name, a, b in [("R_L", "R", "L"), ("cross", "R", "LL"), ("local", "LL", "L")]:
                diff = panels[a] - panels[b]
                boot = diff[idx].mean(axis=1)
                row[name] = float(diff.mean())
                row[name + "_lo"] = float(np.quantile(boot.mean(axis=1), .025))
                row[name + "_hi"] = float(np.quantile(boot.mean(axis=1), .975))
            for i, c in enumerate(COUNTRIES):
                diff = panels["R"][:, i] - panels["LL"][:, i]
                boot = diff[idx].mean(axis=1)
                row["cross_" + c] = float(diff.mean())
                row["cross_" + c + "_lo"] = float(np.quantile(boot, .025))
                row["cross_" + c + "_hi"] = float(np.quantile(boot, .975))
            diff = panels["R"] - panels["LL"]
            obs = float(diff.mean())
            se = float(diff[idx].mean(axis=1).std(ddof=1))
            row["tost_0p5"] = float(max(1 - phi((obs + 0.5) / se), phi((obs - 0.5) / se)))
            row["tost_0p25"] = float(max(1 - phi((obs + 0.25) / se), phi((obs - 0.25) / se)))
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "rolling_attribution.csv", index=False)
    summary = {"rows": len(frame), "backbones": ["msgnet", "timexer"], "years": [2022, 2023],
               "evidence": "fixed-generation rolling evaluation; not per-year retraining",
               "boot": {"block_days": 14, "draws": 2000, "seed": 20261105}}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(frame[["backbone", "year", "R_L", "cross", "local", "cross_FRA", "cross_DEU", "cross_BEL"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
