#!/usr/bin/env python3

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

COUNTRIES = {"NLD": ["BEL", "DEU"], "ESP": ["FRA", "PRT"], "POL": ["DEU", "CZE", "SVK", "LTU"]}
LAGS = [1, 2, 3, 7, 14, 28]
ALPHA_GRID = [i / 20 for i in range(21)]


def lag_frame(series, cols, lags):
    return np.column_stack([series[c].shift(l).to_numpy() for c in cols for l in lags])


def circ(n, draws=2000, block=14, seed=20261105):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    st = rng.integers(0, n, size=(draws, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(draws, -1)[:, :n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    econ = pd.read_csv(args.root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    ci = econ.pivot(index="date", columns="ISO", values="Value").sort_index()
    rows = []
    for country, neighbors in COUNTRIES.items():
        data = ci[[country] + neighbors].dropna()
        y = data[country]
        dates = data.index
        tr = (dates >= "2019-01-01") & (dates <= "2023-12-31")
        va = (dates >= "2022-01-01") & (dates <= "2022-12-31")
        te = (dates >= "2024-01-01") & (dates <= "2024-12-31")
        Xl = lag_frame(data, [country], LAGS)
        Xc = lag_frame(data, [country] + neighbors, LAGS)
        extra_lags = list(range(29, 29 + 6 * len(neighbors)))
        Xl2 = lag_frame(data, [country], LAGS + extra_lags)
        def fit_predict(X):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            Z = (X - mu) / sd
            A = np.column_stack([np.ones(len(Z)), Z])
            lam = 1.0
            b = np.linalg.solve(A[tr].T @ A[tr] + lam * np.eye(A.shape[1]), A[tr].T @ y.to_numpy()[tr])
            return A @ b
        pl, pc, pl2 = fit_predict(Xl), fit_predict(Xc), fit_predict(Xl2)
        def alpha(pred_a, pred_b):
            best, a = np.inf, 0.0
            for x in ALPHA_GRID:
                p = pred_a[va] + x * (pred_b[va] - pred_a[va])
                m = np.abs(p - y.to_numpy()[va]).mean()
                if m < best:
                    best, a = m, x
            return a
        a_c, a_ll = alpha(pl, pc), alpha(pl, pl2)
        r_cross = pl + a_c * (pc - pl)
        r_ll = pl + a_ll * (pl2 - pl)
        def mae(p): return float(np.abs(p[te] - y.to_numpy()[te]).mean())
        d = np.abs(r_cross[te] - y.to_numpy()[te]) - np.abs(r_ll[te] - y.to_numpy()[te])
        idx = circ(len(d)); boot = d[idx].mean(1)
        rows.append({"country": country, "neighbors": ",".join(neighbors),
                     "alpha_cross": a_c, "alpha_LL": a_ll,
                     "mae_L": mae(pl), "mae_C": mae(pc), "mae_L2": mae(pl2),
                     "mae_Rcross": mae(r_cross), "mae_RLL": mae(r_ll),
                     "cross_specific": float(d.mean()),
                     "cross_lo": float(np.quantile(boot, .025)),
                     "cross_hi": float(np.quantile(boot, .975)),
                     "Rcross_minus_L": float((np.abs(r_cross[te] - y.to_numpy()[te]) - np.abs(pl[te] - y.to_numpy()[te])).mean())})
        print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "external_arx.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps({"countries": list(COUNTRIES), "lags": LAGS,
        "note": "label-level ARX; L2 uses extra own-country lags to match cross feature count; no load/gen/flows"},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
