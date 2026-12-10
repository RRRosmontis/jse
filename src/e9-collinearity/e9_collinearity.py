#!/usr/bin/env python3

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

C = ["FRA", "DEU", "BEL"]
NEIGH = {"FRA": ["BEL", "CHE", "DEU", "ESP", "ITA"],
         "DEU": ["AUT", "BEL", "CHE", "CZE", "DNK", "FRA", "NLD", "POL", "SWE", "NOR"],
         "BEL": ["FRA", "NLD", "DEU"]}
ISO2 = {"AUT": "AT", "BEL": "BE", "CHE": "CH", "CZE": "CZ", "DEU": "DE", "DNK": "DK",
        "ESP": "ES", "FRA": "FR", "ITA": "IT", "NLD": "NL", "NOR": "NO", "POL": "PL",
        "SWE": "SE"}


def vif_block(X):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    out = []
    for j in range(X.shape[1]):
        y = X[:, j]
        Z = np.delete(X, j, axis=1) if X.shape[1] > 1 else np.ones((len(y), 1))
        Z = np.column_stack([np.ones(len(y)), Z])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        r2 = 1 - resid.var() / y.var() if y.var() > 0 else 0.0
        out.append(float(1 / max(1 - r2, 1e-9)))
    return out


def real_stats(root):
    econ = pd.read_csv(root / "实验交接_20261120/核查资料/econ.csv")
    econ["date"] = pd.to_datetime(econ.Timestamp, format="%Y/%m/%d")
    ci = econ.pivot(index="date", columns="ISO", values="Value")
    local = pd.read_csv(root / "final_2024_inputs/daily_local_inputs_2024.csv", parse_dates=["date"])
    local.columns = [c.lstrip("\ufeff") for c in local.columns]
    flows = pd.read_csv(root / "final_2024_inputs/daily_incoming_flow_utc_mwh_2024.csv", parse_dates=["date"])
    flows.columns = [c.lstrip("\ufeff") for c in flows.columns]
    flows = flows.set_index("date")
    rows = []
    for c in C:
        daily = local[local.country == c].set_index("date")
        y = ci[c].reindex(daily.index)
        neigh = pd.DataFrame({f"ci_{n}": ci[n].reindex(daily.index) for n in NEIGH[c]})
        flow = pd.DataFrame({f"flow_{n}": flows[ISO2[n] + "_" + ISO2[c]].reindex(daily.index) for n in NEIGH[c] if ISO2[n] + "_" + ISO2[c] in flows.columns})
        X = pd.concat([y, neigh, flow], axis=1).dropna()
        corr = X.corr().loc["Value" if "Value" in X.columns else c]
        # local_ci column name is the ISO name c
        corr = X.corr()[c].drop(c)
        rows.append({"country": c, "n_days": len(X),
                     "local_mean": float(X[c].mean()),
                     "max_abs_corr": float(corr.abs().max()),
                     "mean_abs_corr": float(corr.abs().mean()),
                     "max_abs_corr_feature": str(corr.abs().idxmax()),
                     "max_abs_corr_value": float(corr.loc[corr.abs().idxmax()]),
                     "neighbor_ci_vif_max": float(max(vif_block(neigh.dropna().to_numpy()))),
                     "all_input_condition_number": float(np.linalg.cond(X.to_numpy(float)))})
    return pd.DataFrame(rows)


def simulation(draws=2000):
    rng = np.random.default_rng(20261129)
    T, L = 3000, 10
    rows = []
    for scenario in ["redundant", "informative"]:
        for n in [100, 200, 1000]:
            z = rng.normal(size=T)
            eps = rng.normal(scale=0.5, size=T)
            y = np.zeros(T)
            for t in range(2, T):
                if scenario == "informative":
                    y[t] = 0.7 * y[t - 1] + 0.5 * z[t - 2] + eps[t]
                else:
                    y[t] = 0.7 * y[t - 1] + eps[t]
            x = z if scenario == "informative" else y  # redundant: exact function of local history
            idx = np.arange(L, T)
            Y = np.column_stack([y[idx - k] for k in range(1, L + 1)])
            X = np.column_stack([x[idx - k] for k in range(1, L + 1)])
            yt = y[idx]
            def ridge(A, b):
                A1 = np.column_stack([np.ones(len(A)), A])
                return np.linalg.solve(A1[:n].T @ A1[:n] + 1.0 * np.eye(A1.shape[1]), A1[:n].T @ b[:n])
            def mae(A):
                b = ridge(A, yt)
                return float(np.abs(np.column_stack([np.ones(len(A)), A])[n:] @ b - yt[n:]).mean())
            mae_l = mae(Y)
            mae_c = mae(np.column_stack([Y, X]))
            mae_p = mae(np.column_stack([Y, X[rng.permutation(len(X))]]))
            rows.append({"scenario": scenario, "n_train": n, "mae_local": mae_l,
                         "mae_cross": mae_c, "mae_permuted": mae_p,
                         "gain_cross": mae_l - mae_c, "perm_damage": mae_p - mae_c})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stats = real_stats(args.root)
    sim = simulation()
    stats.to_csv(args.output / "collinearity_2024.csv", index=False)
    sim.to_csv(args.output / "synthetic_permutation.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(
        {"real": stats.to_dict(orient="records"), "simulation_rows": len(sim)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(stats.round(3).to_string(index=False))
    print(sim.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
