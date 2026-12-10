#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog

COUNTRIES = ["FRA", "DEU", "BEL"]
SEEDS = [11, 22, 33]
METHODS = ["L", "C", "R", "latest", "weekly", "equal", "stack"]
FAMILY = [("R", "latest"), ("R", "weekly"), ("R", "equal")]
STACK_ROLE = "secondary descriptive comparator; not in the Holm family"
STACK_BOX = 1e6
TRAIN_SCALE_START = pd.Timestamp("2019-02-01")
TRAIN_SCALE_END = pd.Timestamp("2023-12-30")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def verify_hash(path: Path, expected: str, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{label}: {path}")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA256 mismatch: expected {expected}, got {actual}")
    return {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def load_labels(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    econ = pd.read_csv(path)
    required = {"ISO", "Timestamp", "Value", "FLAG"}
    if not required.issubset(econ.columns):
        raise ValueError(f"label columns missing: {required - set(econ.columns)}")
    econ["target_date"] = pd.to_datetime(econ["Timestamp"], format="%Y/%m/%d", errors="raise")
    labels = econ[econ["ISO"].isin(COUNTRIES)].copy()
    labels = labels.rename(columns={"ISO": "country", "Value": "y"})
    labels = labels[["country", "target_date", "y", "FLAG"]]
    if labels.duplicated(["country", "target_date"]).any():
        raise ValueError("duplicate country/date labels")
    labels["y"] = pd.to_numeric(labels["y"], errors="raise")
    scale = labels[(labels.target_date >= TRAIN_SCALE_START) &
                   (labels.target_date <= TRAIN_SCALE_END)].copy()
    return labels, scale


def check_prediction_frame(pred: pd.DataFrame) -> None:
    expected = {"country", "target_date", "seed", "pred_C", "pred_L", "alpha", "pred_R"}
    if set(pred.columns) != expected:
        raise ValueError(f"unexpected prediction columns: {set(pred.columns)}")
    pred["target_date"] = pd.to_datetime(pred["target_date"], errors="raise")
    if len(pred) != 3294:
        raise ValueError(f"expected 3294 predictions, got {len(pred)}")
    if pred.duplicated(["country", "target_date", "seed"]).any():
        raise ValueError("duplicate country/date/seed prediction")
    if set(pred.country) != set(COUNTRIES) or set(pred.seed) != set(SEEDS):
        raise ValueError("country or seed roster mismatch")
    expected_dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    for country in COUNTRIES:
        block = pred[pred.country == country]
        if len(block) != 1098 or set(block.target_date) != set(expected_dates):
            raise ValueError(f"incomplete date grid for {country}")
    if pred[["pred_L", "pred_C", "pred_R"]].isna().any().any():
        raise ValueError("non-finite frozen prediction")


def fit_affine_mae(local: np.ndarray, cross: np.ndarray, y: np.ndarray,
                   country: str) -> dict[str, Any]:
    
    m = len(y)
    X = np.column_stack([np.ones(m), local, cross]).astype(float)
    # Variables: b0,bL,bC,t_1..t_m,u_0,u_1,u_2
    nvar = 3 + m + 3
    c = np.zeros(nvar)
    c[3:3 + m] = 1.0
    c[3 + m:] = 1e-8
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for i in range(m):
        upper = np.zeros(nvar)
        upper[0:3] = -X[i]
        upper[3 + i] = -1.0
        rows.append(upper)
        rhs.append(-float(y[i]))
        lower = np.zeros(nvar)
        lower[0:3] = X[i]
        lower[3 + i] = -1.0
        rows.append(lower)
        rhs.append(float(y[i]))
    for j in range(3):
        plus = np.zeros(nvar)
        plus[j] = 1.0
        plus[3 + m + j] = -1.0
        rows.append(plus)
        rhs.append(0.0)
        minus = np.zeros(nvar)
        minus[j] = -1.0
        minus[3 + m + j] = -1.0
        rows.append(minus)
        rhs.append(0.0)
    bounds = [(-STACK_BOX, STACK_BOX)] * 3 + [(0.0, None)] * m + [(0.0, None)] * 3
    result = linprog(c, A_ub=np.vstack(rows), b_ub=np.asarray(rhs), bounds=bounds,
                     method="highs")
    if not result.success:
        raise RuntimeError(f"stack LP failed for {country}: {result.message}")
    coef = result.x[:3]
    constraint_matrix = np.vstack(rows)
    minimum_slack = float(np.min(np.asarray(rhs) - constraint_matrix @ result.x))
    if minimum_slack < -1e-7:
        raise RuntimeError(f"stack LP infeasible slack for {country}: {minimum_slack}")
    prediction = X @ coef
    mae = float(np.mean(np.abs(prediction - y)))
    return {
        "country": country,
        "intercept": float(coef[0]),
        "b_L": float(coef[1]),
        "b_C": float(coef[2]),
        "fit_rows": int(m),
        "fit_mae": mae,
        "lp_status": int(result.status),
        "minimum_constraint_slack": minimum_slack,
        "coefficient_at_box_bound": bool(np.any(np.isclose(np.abs(coef), STACK_BOX))),
        "lp_objective": float(result.fun),
        "tie_break_l1_weight": 1e-8,
        "coefficient_box": [-STACK_BOX, STACK_BOX],
        "role": STACK_ROLE,
    }


def load_stack_training(path: Path, expected_rows_per_country: int) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    dev = pd.read_csv(path)
    required = {"country", "seed", "split", "target_date", "y_true", "y_pred_local",
                "y_pred_cross", "scenario"}
    if not required.issubset(dev.columns):
        raise ValueError(f"stack training columns missing: {required - set(dev.columns)}")
    dev = dev[(dev.split == "validation") & (dev.scenario == "natural")].copy()
    dev["target_date"] = pd.to_datetime(dev["target_date"], errors="raise")
    if set(dev.seed.astype(int)) != set(SEEDS):
        raise ValueError("stack training seeds are not 11/22/33")
    if dev.target_date.dt.year.nunique() != 1 or dev.target_date.dt.year.iloc[0] != 2022:
        raise ValueError("stack training must be year 2022 only")
    expected_dates = pd.date_range("2022-01-01", "2022-12-27", freq="D")
    if len(expected_dates) != 361:
        raise AssertionError("unexpected 2022 validation date grid")
    coefficients: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for country in COUNTRIES:
        block = dev[dev.country == country].copy()
        if len(block) != expected_rows_per_country:
            raise ValueError(f"stack rows for {country}: expected {expected_rows_per_country}, got {len(block)}")
        if block.duplicated(["target_date", "seed"]).any():
            raise ValueError(f"duplicate stack-training rows for {country}")
        if set(block.target_date) != set(expected_dates):
            raise ValueError(f"stack training date grid mismatch for {country}")
        fit = fit_affine_mae(block.y_pred_local.to_numpy(float),
                             block.y_pred_cross.to_numpy(float),
                             block.y_true.to_numpy(float), country)
        coefficients[country] = fit
        rows.append(fit)
    return coefficients, rows


def attach_baselines(pred: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    label_map = labels.set_index(["country", "target_date"]).y
    out = pred.copy()
    for lag, name in [(2, "latest"), (7, "weekly")]:
        source_dates = out.target_date - pd.Timedelta(days=lag)
        keys = pd.MultiIndex.from_arrays([out.country, source_dates])
        out[f"pred_{name}"] = label_map.reindex(keys).to_numpy(float)
    if out[["pred_latest", "pred_weekly"]].isna().any().any():
        raise ValueError("missing source label for latest/weekly")
    return out


def circular_indices(n: int, draws: int, block: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (draws, math.ceil(n / block)))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return idx.reshape(draws, -1)[:, :n]


def paired_stats(daily: np.ndarray, block: int, draws: int, seed: int) -> dict[str, Any]:
    
    daily = np.asarray(daily, float)
    if daily.ndim != 2 or daily.shape[0] < 2:
        raise ValueError("daily difference matrix must be dates x countries")
    if not np.isfinite(daily).all():
        raise ValueError("non-finite paired difference")
    n = daily.shape[0]
    idx = circular_indices(n, draws, block, seed)
    boot_country = daily[idx].mean(axis=1)
    boot_equal = boot_country.mean(axis=1)
    observed = float(daily.mean(axis=0).mean())
    low, high = np.quantile(boot_equal, [0.025, 0.975])
    centered = daily - daily.mean(axis=0, keepdims=True)
    boot_null = centered[idx].mean(axis=1).mean(axis=1)
    p_value = float((1 + np.sum(np.abs(boot_null) >= abs(observed))) / (draws + 1))
    country_rows = []
    for j, country in enumerate(COUNTRIES):
        country_boot = daily[idx, j].mean(axis=1)
        c_low, c_high = np.quantile(country_boot, [0.025, 0.975])
        country_centered = daily[:, j] - daily[:, j].mean()
        country_null = country_centered[idx].mean(axis=1)
        country_p = float((1 + np.sum(np.abs(country_null) >= abs(daily[:, j].mean()))) / (draws + 1))
        country_rows.append({
            "country": country,
            "difference": float(daily[:, j].mean()),
            "ci95_low": float(c_low),
            "ci95_high": float(c_high),
            "p_value_unadjusted": country_p,
            "dates": int(n),
        })
    return {
        "difference": observed,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value_unadjusted": p_value,
        "bootstrap_draws": draws,
        "block_days": block,
        "bootstrap_seed": seed,
        "country_rows": country_rows,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, float)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p[idx])
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted.tolist()


def scalar_stats(daily: np.ndarray, block: int, draws: int, seed: int) -> dict[str, Any]:
    
    daily = np.asarray(daily, float)
    if daily.ndim != 1 or len(daily) < 2 or not np.isfinite(daily).all():
        raise ValueError("invalid scalar daily contrast")
    idx = circular_indices(len(daily), draws, block, seed)
    boot = daily[idx].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    centered = daily - daily.mean()
    null = centered[idx].mean(axis=1)
    p_value = float((1 + np.sum(np.abs(null) >= abs(daily.mean()))) / (draws + 1))
    return {"difference": float(daily.mean()), "ci95_low": float(low),
            "ci95_high": float(high), "p_value_unadjusted": p_value}


def leave_one_country_out_difference(country_rows: pd.DataFrame, candidate: str,
                                     reference: str, excluded: str) -> float:
    rows = country_rows[(country_rows.candidate == candidate) &
                        (country_rows.reference == reference) &
                        (country_rows.country != excluded)]
    expected = set(COUNTRIES) - {excluded}
    if set(rows.country) != expected or len(rows) != 2:
        raise ValueError("incomplete leave-one-country-out rows")
    return float(rows.difference.mean())


def interpretation(diff: float, holm_p: float) -> str:
    if holm_p < 0.05 and diff < 0:
        return "supports R improvement"
    if holm_p < 0.05 and diff > 0:
        return "supports R worsening"
    return "insufficient evidence"


def mase_lag7_denominator(labels: pd.DataFrame, country: str) -> float:
    
    all_country = labels[labels.country == country].set_index("target_date").y.sort_index()
    target_dates = pd.date_range(TRAIN_SCALE_START, TRAIN_SCALE_END, freq="D")
    target_values = all_country.reindex(target_dates)
    lagged_values = all_country.reindex(target_dates - pd.Timedelta(days=7))
    if target_values.isna().any() or lagged_values.isna().any():
        raise ValueError(f"missing label needed for MASE denominator: {country}")
    if len(target_dates) != 1794:
        raise AssertionError(f"expected 1794 MASE target dates, got {len(target_dates)}")
    return float(np.mean(np.abs(target_values.to_numpy(float) - lagged_values.to_numpy(float))))


def metric_frame(pred_with_errors: pd.DataFrame, raw_errors: pd.DataFrame,
                 labels: pd.DataFrame, scale: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], dict[str, float]]:
    rows = []
    thresholds: dict[str, Any] = {}
    mase_denominator: dict[str, float] = {}
    label_map = labels.set_index(["country", "target_date"]).y
    for country in COUNTRIES:
        denominator = mase_lag7_denominator(labels, country)
        mase_denominator[country] = denominator

        training = scale[scale.country == country]
        training_p90 = float(np.quantile(training.y.to_numpy(float), 0.90, method="linear"))
        year_labels = label_map.loc[country]
        year_labels = year_labels[(year_labels.index >= "2024-01-01") & (year_labels.index <= "2024-12-31")]
        if len(year_labels) != 366:
            raise AssertionError(f"expected 366 2024 labels for {country}")
        year_p90 = float(np.quantile(year_labels.to_numpy(float), 0.90, method="linear"))
        high_dates_year = year_labels[year_labels >= year_p90].index
        if len(high_dates_year) not in (36, 37):
            raise AssertionError(f"unexpected within-2024 top-decile count for {country}: {len(high_dates_year)}")
        low_dates_year = year_labels[year_labels < year_p90].index
        thresholds[country] = {
            "training_2019_2023_p90": training_p90,
            "within_2024_p90": year_p90,
            "within_2024_top_decile_dates": int(len(high_dates_year)),
        }

        for method in METHODS:
            item = pred_with_errors[(pred_with_errors.country == country) &
                                    (pred_with_errors.method == method)].copy()
            raw_item = raw_errors[(raw_errors.country == country) & (raw_errors.method == method)]
            if len(item) != 366 or len(raw_item) != 366 * len(SEEDS):
                raise AssertionError(f"unexpected metric rows for {country}/{method}")
            error = item.abs_error.to_numpy(float)
            mae = float(error.mean())
            rmse = float(np.sqrt(raw_item.squared_error.mean()))
            high_error = item[item.target_date.isin(high_dates_year)].abs_error.to_numpy(float)
            training_threshold_dates = item[item.target_date.isin(
                year_labels[year_labels >= training_p90].index)]
            rows.append({
                "country": country,
                "method": method,
                "dates": int(len(item)),
                "mae": mae,
                "rmse": rmse,
                "mase": mae / denominator,
                "mase_denominator_lag7": denominator,
                "training_2019_2023_p90": training_p90,
                "training_p90_high_dates_2024": int(len(training_threshold_dates)),
                "training_p90_set_empty": bool(len(training_threshold_dates) == 0),
                "within_2024_p90": year_p90,
                "within_2024_top_decile_dates": int(len(high_error)),
                "within_2024_top_decile_mae": float(high_error.mean()),
            })
    metrics = pd.DataFrame(rows)
    equal_rows = []
    for method in METHODS:
        current = metrics[metrics.method == method]
        equal_rows.append({
            "country": "equal_country_mean",
            "method": method,
            "dates": 366,
            "mae": float(current.mae.mean()),
            "rmse": float(current.rmse.mean()),
            "mase": float(current.mase.mean()),
            "mase_denominator_lag7": float("nan"),
            "training_2019_2023_p90": float("nan"),
            "training_p90_high_dates_2024": int(current.training_p90_high_dates_2024.sum()),
            "training_p90_set_empty": bool(current.training_p90_high_dates_2024.sum() == 0),
            "within_2024_p90": float("nan"),
            "within_2024_top_decile_dates": int(current.within_2024_top_decile_dates.sum()),
            "within_2024_top_decile_mae": float(current.within_2024_top_decile_mae.mean()),
        })
    metrics = pd.concat([metrics, pd.DataFrame(equal_rows)], ignore_index=True)
    if metrics[["mae", "rmse", "mase", "within_2024_top_decile_mae"]].isna().any().any():
        raise ValueError("unexpected NaN in E1 metrics")
    return metrics, thresholds, mase_denominator


def build_predictions(pred: pd.DataFrame, labels: pd.DataFrame,
                      coefficients: dict[str, dict[str, Any]]) -> pd.DataFrame:
    out = attach_baselines(pred, labels)
    out["pred_equal"] = 0.5 * out.pred_L + 0.5 * out.pred_C
    for country, fit in coefficients.items():
        mask = out.country == country
        out.loc[mask, "pred_stack"] = (
            fit["intercept"] + fit["b_L"] * out.loc[mask, "pred_L"].to_numpy(float)
            + fit["b_C"] * out.loc[mask, "pred_C"].to_numpy(float))
    if out[[f"pred_{m}" for m in METHODS]].isna().any().any():
        raise ValueError("missing E1 method prediction")
    return out


def error_tables(pred: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = pred.merge(labels[["country", "target_date", "y"]],
                        on=["country", "target_date"], how="left", validate="many_to_one")
    if merged.y.isna().any():
        raise ValueError("missing 2024 label")
    pieces = []
    for method in METHODS:
        item = merged[["country", "target_date", "seed"]].copy()
        item["method"] = method
        item["abs_error"] = np.abs(merged[f"pred_{method}"].to_numpy(float) - merged.y.to_numpy(float))
        item["squared_error"] = (merged[f"pred_{method}"].to_numpy(float) - merged.y.to_numpy(float)) ** 2
        pieces.append(item)
    raw = pd.concat(pieces, ignore_index=True)
    averaged = (raw.groupby(["country", "target_date", "method"], as_index=False)
                [["abs_error", "squared_error"]].mean())
    return raw, averaged


def daily_difference_matrix(averaged: pd.DataFrame, candidate: str, reference: str) -> np.ndarray:
    a = averaged[averaged.method == candidate].set_index(["country", "target_date"]).abs_error
    b = averaged[averaged.method == reference].set_index(["country", "target_date"]).abs_error
    diff = (a - b).rename("difference").reset_index()
    matrix = diff.pivot(index="target_date", columns="country", values="difference")
    matrix = matrix.reindex(columns=COUNTRIES).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete daily panel for {candidate}-{reference}")
    return matrix.to_numpy(float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path,
                        default=Path("materials/next_experiments/protocols/e1_strong_baselines_v1.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/runs/e1_strong_baselines_20261125"))
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    protocol_path = (workspace / args.protocol).resolve() if not args.protocol.is_absolute() else args.protocol
    output = (workspace / args.output).resolve() if not args.output.is_absolute() else args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol = read_json(protocol_path)
    if protocol.get("status") != "frozen_amendment_1_before_formal_run":
        raise ValueError("protocol is not in the amended frozen status")

    input_receipts: dict[str, Any] = {}
    paths = {
        "per_seed_predictions": workspace / protocol["inputs"]["per_seed_predictions"]["path"],
        "labels": workspace / protocol["inputs"]["labels"]["path"],
        "stack_training": workspace / protocol["inputs"]["stack_training"]["path"],
        "prior_scores": workspace / protocol["inputs"]["prior_scores"]["path"],
        "prior_baseline_results": workspace / protocol["inputs"]["prior_baseline_results"]["path"],
    }
    for key, path in paths.items():
        expected = protocol["inputs"][key]["sha256"]
        input_receipts[key] = verify_hash(path, expected, key)

    labels, scale = load_labels(paths["labels"])
    pred = pd.read_csv(paths["per_seed_predictions"], parse_dates=["target_date"])
    check_prediction_frame(pred)
    if pred.groupby(["country", "alpha"]).size().reset_index().groupby("country").size().gt(1).any():
        raise ValueError("alpha is not constant within country")
    alpha_map = pred.groupby("country").alpha.first().to_dict()
    if alpha_map != protocol["frozen_alpha"]:
        raise ValueError(f"alpha mismatch: {alpha_map}")

    coefficients, coefficient_rows = load_stack_training(
        paths["stack_training"], protocol["inputs"]["stack_training"]["rows_per_country"])
    for country, fit in coefficients.items():
        if fit["coefficient_at_box_bound"] or fit["minimum_constraint_slack"] < -1e-7:
            raise AssertionError(f"stacking constraint failed for {country}: {fit}")
    pred = build_predictions(pred, labels, coefficients)
    raw_errors, averaged_errors = error_tables(pred, labels)
    metrics, thresholds, mase_denominator = metric_frame(averaged_errors, raw_errors, labels, scale)
    print(metrics[metrics.country == "equal_country_mean"][["method", "mae", "mase"]].to_string(index=False))

    # Reproduction checks before new family decisions.
    prior = read_json(paths["prior_scores"])
    prior_primary = next(row for row in prior["comparisons"]
                         if row["candidate"] == "R" and row["reference"] == "L"
                         and row["country"] == "equal_country_mean")
    repro = paired_stats(daily_difference_matrix(averaged_errors, "R", "L"),
                         protocol["bootstrap"]["block_days"], protocol["bootstrap"]["draws"],
                         protocol["bootstrap"]["seed"])
    diff_tol = protocol["reproduction_checks"]["prior_primary_R_minus_L"]["tolerance"]
    if abs(repro["difference"] - prior_primary["mae_difference"]) > diff_tol:
        raise AssertionError("R-L point estimate does not reproduce the prior frozen score")
    for got, expected in zip([repro["ci95_low"], repro["ci95_high"]], prior_primary["ci95"]):
        if abs(got - expected) > diff_tol:
            raise AssertionError(f"R-L CI does not reproduce: {got} vs {expected}")

    expected_baselines = protocol["reproduction_checks"]["baseline_expected"]
    equal_metrics = metrics[metrics.country == "equal_country_mean"].set_index("method").mae
    for method, field in [("latest", "latest_equal_country_mae"), ("weekly", "weekly_equal_country_mae")]:
        if abs(equal_metrics[method] - expected_baselines[field]) > expected_baselines["tolerance"]:
            raise AssertionError(f"{method} baseline MAE does not reproduce report 19")

    protocol_family = [tuple(item.split("-", 1)) for item in protocol["primary_family"]["comparisons"]]
    if FAMILY != protocol_family or len(FAMILY) != protocol["primary_family"]["family_size"]:
        raise AssertionError(f"code family differs from frozen protocol: {FAMILY} vs {protocol_family}")

    rows = []
    country_rows = []
    daily_rows = []
    for candidate, reference in FAMILY:
        stats = paired_stats(daily_difference_matrix(averaged_errors, candidate, reference),
                             protocol["bootstrap"]["block_days"], protocol["bootstrap"]["draws"],
                             protocol["bootstrap"]["seed"])
        row = {
            "candidate": candidate,
            "reference": reference,
            "country": "equal_country_mean",
            "difference": stats["difference"],
            "ci95_low": stats["ci95_low"],
            "ci95_high": stats["ci95_high"],
            "p_value_unadjusted": stats["p_value_unadjusted"],
            "bootstrap_draws": stats["bootstrap_draws"],
            "block_days": stats["block_days"],
            "bootstrap_seed": stats["bootstrap_seed"],
        }
        rows.append(row)
        for item in stats["country_rows"]:
            country_rows.append({"candidate": candidate, "reference": reference, **item})
        matrix = daily_difference_matrix(averaged_errors, candidate, reference)
        for i, date in enumerate(sorted(averaged_errors.target_date.unique())):
            daily_rows.append({
                "candidate": candidate,
                "reference": reference,
                "target_date": str(pd.Timestamp(date).date()),
                **{f"diff_{c}": float(matrix[i, j]) for j, c in enumerate(COUNTRIES)},
                "diff_equal_country": float(matrix[i].mean()),
            })
    family = pd.DataFrame(rows)
    family["holm_adjusted_p"] = holm_adjust(family.p_value_unadjusted.tolist())
    family["interpretation"] = [interpretation(d, p) for d, p in
                                zip(family.difference, family.holm_adjusted_p)]
    country_family = pd.DataFrame(country_rows)
    country_family["interpretation"] = [
        "insufficient evidence" if (lo <= 0 <= hi) else
        ("exploratory unadjusted improvement" if diff < 0 else "exploratory unadjusted worsening")
        for diff, lo, hi in zip(country_family.difference,
                                country_family.ci95_low, country_family.ci95_high)
    ]

    # Affine stacking is secondary only and never enters the Holm family.
    stack_stats = paired_stats(daily_difference_matrix(averaged_errors, "R", "stack"),
                               protocol["bootstrap"]["block_days"], protocol["bootstrap"]["draws"],
                               protocol["bootstrap"]["seed"])
    stack_secondary = pd.DataFrame([{
        "candidate": "R", "reference": "stack", "country": "equal_country_mean",
        **{k: stack_stats[k] for k in ["difference", "ci95_low", "ci95_high", "p_value_unadjusted"]},
        "inference_role": STACK_ROLE,
    }])

    # Country contributions and leave-one-country-out sensitivity.
    contribution_rows = []
    for _, row in family.iterrows():
        for _, item in country_family[(country_family.candidate == row.candidate) &
                                      (country_family.reference == row.reference)].iterrows():
            contribution_rows.append({
                "candidate": row.candidate,
                "reference": row.reference,
                "country": item.country,
                "country_difference": item.difference,
                "one_third_contribution": item.difference / 3.0,
                "share_of_total_difference": (item.difference / 3.0) / row.difference
                if abs(row.difference) > 1e-15 else float("nan"),
                "leave_this_country_out_difference": leave_one_country_out_difference(
                    country_family, row.candidate, row.reference, item.country),
            })
    contributions = pd.DataFrame(contribution_rows)

    # Sensitivities: block lengths, seed-mean, K-7 MASE alternative scale.
    sensitivity: dict[str, Any] = {
        "role": "sensitivity only; does not alter primary family",
        "block_lengths": {},
        "seed_mean_aggregation": {},
        "thresholds": thresholds,
        "mase_denominator_lag7": mase_denominator,
    }
    for block in [7, 28]:
        block_rows = []
        for candidate, reference in FAMILY:
            stats = paired_stats(daily_difference_matrix(averaged_errors, candidate, reference),
                                 block, protocol["bootstrap"]["draws"], protocol["bootstrap"]["seed"])
            block_rows.append({"candidate": candidate, "reference": reference, **{
                k: stats[k] for k in ["difference", "ci95_low", "ci95_high", "p_value_unadjusted"]}})
        sensitivity["block_lengths"][str(block)] = block_rows

    mean_pred = pred.groupby(["country", "target_date"], as_index=False)[
        [f"pred_{m}" for m in METHODS]].mean()
    mean_merged = mean_pred.merge(labels[["country", "target_date", "y"]],
                                  on=["country", "target_date"], validate="one_to_one")
    for method in METHODS:
        error = np.abs(mean_merged[f"pred_{method}"].to_numpy(float) - mean_merged.y.to_numpy(float))
        mean_merged[f"ae_{method}"] = error
    for candidate, reference in FAMILY:
        pair = mean_merged.copy()
        pair["difference"] = pair[f"ae_{candidate}"] - pair[f"ae_{reference}"]
        daily = pair.groupby("target_date").difference.mean().sort_index().to_numpy(float)
        stats = scalar_stats(daily, protocol["bootstrap"]["block_days"],
                             protocol["bootstrap"]["draws"], protocol["bootstrap"]["seed"])
        sensitivity["seed_mean_aggregation"][f"{candidate}-{reference}"] = {
            "difference": float(daily.mean()),
            "ci95_low": stats["ci95_low"],
            "ci95_high": stats["ci95_high"],
        }

    pred.to_csv(output / "predictions_e1_2024.csv", index=False)
    raw_errors.to_csv(output / "errors_per_seed_e1.csv", index=False)
    averaged_errors.to_csv(output / "errors_seed_averaged_e1.csv", index=False)
    metrics.to_csv(output / "metrics_e1_by_country.csv", index=False)
    family.to_csv(output / "main_family_e1.csv", index=False)
    stack_secondary.to_csv(output / "stack_secondary_e1.csv", index=False)
    country_family.to_csv(output / "country_family_e1.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(output / "daily_differences_e1.csv", index=False)
    contributions.to_csv(output / "country_contributions_e1.csv", index=False)
    write_json(output / "stack_coefficients_e1.json", {"coefficients": coefficients,
                                                       "rows": coefficient_rows})
    write_json(output / "sensitivity_e1.json", sensitivity)

    high_carbon_all_empty = bool(metrics["training_p90_set_empty"].all())
    checks_passed = bool(
        not any(fit["coefficient_at_box_bound"] for fit in coefficients.values())
        and all(fit["minimum_constraint_slack"] >= -1e-7 for fit in coefficients.values())
        and FAMILY == protocol_family
        and not metrics[["mae", "rmse", "mase", "within_2024_top_decile_mae"]].isna().any().any()
    )
    if not checks_passed:
        raise AssertionError("E1 verification checks did not pass")
    verification = {
        "passed": checks_passed,
        "checks": {
            "protocol_frozen": True,
            "input_hashes": input_receipts,
            "prediction_rows": len(pred),
            "alpha_by_country": alpha_map,
            "alpha_constant_within_country": True,
            "country_date_rows": int(pred[["country", "target_date"]].drop_duplicates().shape[0]),
            "stack_fit_rows": {c: coefficients[c]["fit_rows"] for c in COUNTRIES},
            "prior_R_minus_L_reproduced": {
                "difference": repro["difference"],
                "ci95": [repro["ci95_low"], repro["ci95_high"]],
            },
            "baseline_reproduction": {
                "latest_equal_country_mae": float(equal_metrics["latest"]),
                "weekly_equal_country_mae": float(equal_metrics["weekly"]),
            },
            "stack_box_not_binding": all(not fit["coefficient_at_box_bound"] for fit in coefficients.values()),
            "high_carbon_training_p90_all_empty": high_carbon_all_empty,
            "required_metrics_finite": not metrics[["mae", "rmse", "mase", "within_2024_top_decile_mae"]].isna().any().any(),
            "family_names": [f"{a}-{b}" for a, b in FAMILY],
            "family_holm": family[["candidate", "reference", "difference",
                                   "holm_adjusted_p", "interpretation"]].to_dict("records"),
            "stack_secondary": stack_secondary.to_dict("records"),
            "label_flag_F_count": int((labels[(labels.target_date >= "2024-01-01") &
                                             (labels.target_date <= "2024-12-31")].FLAG == "F").sum()),
        },
    }
    write_json(output / "verification_e1.json", verification)

    output_hashes = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "run_manifest.json":
            output_hashes[path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256(protocol_path),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "input_receipts": input_receipts,
        "outputs": output_hashes,
        "evidence_role": protocol["evidence_role"],
        "labels_already_read": True,
    }
    write_json(output / "run_manifest.json", manifest)
    print("\nMain three-comparison family")
    print(family.to_string(index=False))
    print(f"\nOutputs written to {output}")


if __name__ == "__main__":
    main()
