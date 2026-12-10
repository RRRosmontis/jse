#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_experiments" / "src"))
from e1_strong_baselines import (COUNTRIES, SEEDS, circular_indices, holm_adjust,
                                 paired_stats)

ALPHA_C = {"BEL": 0.55, "DEU": 0.45, "FRA": 0.45}
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
BOOT = {"block_days": 14, "draws": 2000, "seed": 20261105}


def sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_labels(path: Path) -> pd.DataFrame:
    econ = pd.read_csv(path)
    econ["target_date"] = pd.to_datetime(econ["Timestamp"], format="%Y/%m/%d", errors="raise")
    labels = econ[econ.ISO.isin(COUNTRIES)][["ISO", "target_date", "Value"]].rename(
        columns={"ISO": "country", "Value": "y"})
    labels["y"] = pd.to_numeric(labels.y, errors="raise")
    return labels


def task_dir(root: Path, stage: str, country: str, seed: int) -> Path:
    return root / stage / f"msgnet__{country}__L2__s{seed}"


def load_dev_predictions(input_root: Path, country: str, seed: int) -> pd.DataFrame:
    
    l1 = pd.read_csv(input_root / "original_dev" / f"msgnet__{country}__L__s{seed}" /
                     "predictions_validation.csv")
    c = pd.read_csv(input_root / "original_dev" / f"msgnet__{country}__C__s{seed}" /
                    "predictions_validation.csv")
    l2 = pd.read_csv(input_root / "dev" / f"msgnet__{country}__L2__s{seed}" /
                     "predictions_validation.csv")
    for frame in (l1, c, l2):
        frame["target_date"] = pd.to_datetime(frame.target_date, errors="raise")
    keys = ["country", "target_date", "seed"]
    if len(l1) != 361 or len(c) != 361 or len(l2) != 361:
        raise ValueError(f"unexpected 2022 row count for {country}/s{seed}")
    merged = l1[keys + ["y_true", "y_pred"]].rename(columns={"y_pred": "L1"}).merge(
        c[keys + ["y_pred"]].rename(columns={"y_pred": "C"}), on=keys, validate="one_to_one").merge(
        l2[["target_date", "y_pred"]].rename(columns={"y_pred": "L2"}),
        on="target_date", validate="one_to_one")
    if not np.isfinite(merged[["L1", "C", "L2", "y_true"]].to_numpy()).all():
        raise ValueError("non-finite dev prediction")
    return merged


def select_alpha(rows: pd.DataFrame) -> tuple[float, list[dict[str, Any]]]:
    records = []
    for alpha in GRID:
        pred = rows.L1.to_numpy(float) + alpha * (rows.L2.to_numpy(float) - rows.L1.to_numpy(float))
        mae = float(np.abs(pred - rows.y_true.to_numpy(float)).mean())
        records.append({"alpha": float(alpha), "mae": mae})
    best = min(records, key=lambda r: (r["mae"], r["alpha"]))
    return float(best["alpha"]), records


def make_panel(errors: pd.DataFrame, candidate: str, reference: str) -> np.ndarray:
    a = errors[errors.method == candidate].set_index(["country", "target_date"]).abs_error
    b = errors[errors.method == reference].set_index(["country", "target_date"]).abs_error
    diff = (a - b).rename("difference").reset_index()
    matrix = diff.pivot(index="target_date", columns="country", values="difference")
    matrix = matrix.reindex(columns=COUNTRIES).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete panel {candidate}-{reference}")
    return matrix.to_numpy(float)


def scalar_stats(daily: np.ndarray, block: int, draws: int, seed: int) -> dict[str, Any]:
    daily = np.asarray(daily, float)
    idx = circular_indices(len(daily), draws, block, seed)
    boot = daily[idx].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    centered = daily - daily.mean()
    null = centered[idx].mean(axis=1)
    p = float((1 + np.sum(np.abs(null) >= abs(daily.mean()))) / (draws + 1))
    return {"difference": float(daily.mean()), "ci95_low": float(low),
            "ci95_high": float(high), "p_value_unadjusted": p, "dates": int(len(daily))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path,
                        default=Path("materials/next_experiments/e2a/inputs"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/e2a/results"))
    parser.add_argument("--labels", type=Path,
                        default=Path("materials/实验交接_20261120/核查资料/econ.csv"))
    parser.add_argument("--protocol", type=Path,
                        default=Path("materials/next_experiments/e2a/e2a_local_local_v1.json"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = args.inputs
    labels = load_labels(args.labels)

    # 2022 alpha_LL selection using only masked L2 and L1.
    alpha_records = []
    alpha_ll = {}
    dev_rows = {}
    for country in COUNTRIES:
        pieces = []
        for seed in SEEDS:
            pieces.append(load_dev_predictions(inputs, country, seed))
        rows = pd.concat(pieces, ignore_index=True)
        if rows.duplicated(["country", "target_date", "seed"]).any():
            raise ValueError(f"duplicate 2022 selection rows for {country}")
        alpha, curve = select_alpha(rows)
        alpha_ll[country] = alpha
        alpha_records.append({"country": country, "alpha_LL": alpha,
                              "selection_rows": len(rows), "curve": curve})
        dev_rows[country] = rows

    # 2024 frozen L1/C and newly trained L2.
    pred = pd.read_csv(inputs / "predictions_per_seed_frozen.csv", parse_dates=["target_date"])
    if len(pred) != 3294:
        raise ValueError("unexpected 2024 L/C row count")
    final_parts = []
    for country in COUNTRIES:
        for seed in SEEDS:
            frame = pd.read_csv(task_dir(inputs, "final", country, seed) / "predictions.csv",
                                parse_dates=["target_date"])
            if len(frame) != 366 or frame.y_pred.isna().any():
                raise ValueError(f"unexpected final L2 rows {country}/s{seed}")
            frame["country"] = country
            frame["seed"] = seed
            final_parts.append(frame[["country", "target_date", "seed", "y_pred"]])
    l2 = pd.concat(final_parts, ignore_index=True)
    data = pred.merge(l2, on=["country", "target_date", "seed"], how="left", validate="one_to_one")
    data = data.merge(labels[["country", "target_date", "y"]], on=["country", "target_date"],
                      how="left", validate="many_to_one")
    if data[["pred_L", "pred_C", "pred_R", "y_pred", "y"]].isna().any().any():
        raise ValueError("missing final E2a prediction or label")
    data["pred_L2"] = data.y_pred
    data["alpha_c"] = data.country.map(ALPHA_C)
    data["alpha_ll"] = data.country.map(alpha_ll)
    data["pred_R_cross"] = data.pred_L + data.alpha_c * (data.pred_C - data.pred_L)
    data["pred_R_LL_common"] = data.pred_L + data.alpha_c * (data.pred_L2 - data.pred_L)
    data["pred_R_LL_policy"] = data.pred_L + data.alpha_ll * (data.pred_L2 - data.pred_L)
    max_r_delta = float(np.max(np.abs(data.pred_R_cross - data.pred_R)))

    methods = ["L", "R", "R_cross", "R_LL_common", "R_LL_policy", "L2"]
    prediction_columns = {"L": "pred_L", "R": "pred_R", "R_cross": "pred_R_cross",
                          "R_LL_common": "pred_R_LL_common", "R_LL_policy": "pred_R_LL_policy",
                          "L2": "pred_L2"}
    pieces = []
    for method in methods:
        item = data[["country", "target_date", "seed"]].copy()
        item["method"] = method
        item["abs_error"] = np.abs(data[prediction_columns[method]]
                                   .to_numpy(float) - data.y.to_numpy(float))
        pieces.append(item)
    errors = pd.concat(pieces, ignore_index=True)
    errors = errors.groupby(["country", "target_date", "method"], as_index=False).abs_error.mean()
    metrics = errors.groupby(["country", "method"], as_index=False).abs_error.mean()
    metrics = metrics.rename(columns={"abs_error": "mae"})
    equal = metrics.groupby("method", as_index=False).mae.mean()
    equal["country"] = "equal_country_mean"

    contrasts = [("R_cross", "R_LL_common", "primary_common_alpha"),
                 ("R_cross", "R_LL_policy", "secondary_policy_alpha"),
                 ("R_LL_common", "L", "local_ensemble_vs_local"),
                 ("R_cross", "L", "cross_vs_local"),
                 ("L2", "L", "masked_capacity_vs_local")]
    primary_stats = {}
    rows = []
    country_rows = []
    for candidate, reference, role in contrasts:
        panel = make_panel(errors, candidate, reference)
        stats = paired_stats(panel, BOOT["block_days"], BOOT["draws"], BOOT["seed"])
        rows.append({"candidate": candidate, "reference": reference, "role": role,
                     **{k: stats[k] for k in ["difference", "ci95_low", "ci95_high",
                                              "p_value_unadjusted"]},
                     "bootstrap_draws": BOOT["draws"], "block_days": BOOT["block_days"],
                     "bootstrap_seed": BOOT["seed"]})
        for item in stats["country_rows"]:
            country_rows.append({"candidate": candidate, "reference": reference, "role": role,
                                 **item})
        if role == "primary_common_alpha":
            primary_stats = stats
    contrast_frame = pd.DataFrame(rows)
    country_frame = pd.DataFrame(country_rows)
    policy_stats = next(row for row in rows if row["role"] == "secondary_policy_alpha")
    if primary_stats["ci95_high"] < 0 and policy_stats["ci95_high"] < 0:
        interpretation = "supports cross-border specificity under both alpha policies"
    elif primary_stats["ci95_low"] > 0 and policy_stats["ci95_low"] > 0:
        interpretation = "supports local ensemble over cross-border"
    else:
        interpretation = "no evidence beyond a local-only ensemble"
    verification = {
        "passed": bool(abs(max_r_delta) <= 1e-10),
        "max_abs_R_cross_vs_frozen_R": max_r_delta,
        "alpha_C": ALPHA_C,
        "alpha_LL": alpha_ll,
        "primary_interpretation": interpretation,
        "primary_ci95": [primary_stats["ci95_low"], primary_stats["ci95_high"]],
        "policy_ci95": [policy_stats["ci95_low"], policy_stats["ci95_high"]],
        "alpha_bias_note": "common alpha_C is applied to both arms; the each-arm policy uses alpha_LL and is reported separately",
        "rows_2022": {c: len(dev_rows[c]) for c in COUNTRIES},
    }
    if not verification["passed"]:
        raise AssertionError("R_cross does not reproduce frozen R")
    primary = contrast_frame[contrast_frame.role == "primary_common_alpha"].iloc[0].to_dict()
    write = {
        "status": "complete",
        "evidence_role": "retrospective_mechanism_2024",
        "alpha_selection": alpha_records,
        "metrics": metrics.to_dict("records"),
        "equal_country_metrics": equal.to_dict("records"),
        "contrasts": contrast_frame.to_dict("records"),
        "country_contrasts": country_frame.to_dict("records"),
        "primary": primary,
        "primary_interpretation": interpretation,
        "verification": verification,
    }
    (args.output / "e2a_results.json").write_text(
        json.dumps(write, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    contrast_frame.to_csv(args.output / "contrasts_e2a.csv", index=False)
    country_frame.to_csv(args.output / "country_contrasts_e2a.csv", index=False)
    metrics.to_csv(args.output / "metrics_e2a_by_country.csv", index=False)
    equal.to_csv(args.output / "metrics_e2a_equal_country.csv", index=False)
    (args.output / "e2a_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(equal.to_string(index=False))
    print("\nPrimary:", primary)
    print("interpretation:", interpretation)
    print("outputs:", args.output)


if __name__ == "__main__":
    main()
