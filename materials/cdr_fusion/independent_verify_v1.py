#!/usr/bin/env python3


from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


UNITS = ["msgnet__augmented", "msgnet__natural", "timexer__augmented", "timexer__natural"]
COUNTRIES = ["BEL", "DEU", "FRA"]
LAYERS = [f"{country}|{bin_id}" for country in COUNTRIES for bin_id in range(4)]
DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
METHODS = ["local", "direct_C", "fixed_R", "pressure_fixed", "mono", "cdr", "binary_ltt", "global_certificate"]
WEIGHT = 1.0 / (3.0 * 22.0 * 3.0)
TOL = 1e-10
BOOTSTRAP_SEED = 20261105
BOOTSTRAP_DRAWS = 2000
BLOCK_DAYS = 14


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def max_abs(left, right) -> float:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape:
        return math.inf
    if a.size == 0:
        return 0.0
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    valid = ~np.isnan(a)
    if not np.any(valid):
        return 0.0
    return float(np.max(np.abs(a[valid] - b[valid])))


def json_load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def circular_block_ci(values: np.ndarray) -> tuple[float, float]:
    
    values = np.asarray(values, dtype=float)
    n = values.size
    if np.all(values == 0.0):
        return 0.0, 0.0
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    block_count = int(math.ceil(n / BLOCK_DAYS))
    starts = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, block_count))
    indices = (starts[:, :, None] + np.arange(BLOCK_DAYS)[None, None, :]) % n
    indices = indices.reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
    draws = values[indices].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    default_project = Path("/data/public/AgentX/paper-xb/研究实施/rq1_deep_models")
    parser.add_argument("--project-root", type=Path, default=default_project)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--external-root", type=Path)
    parser.add_argument("--econ", type=Path, default=Path("/data/public/AgentX/paper-xb/核查资料/econ.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_root.resolve()
    run_root = (args.run_root or project / "runs/cdr_fusion_20261122").resolve()
    external_root = (args.external_root or project / "runs/rq1_2024_pressure_external").resolve()
    econ_path = args.econ.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == run_root or run_root in output_dir.parents:
        raise ValueError("Output must be outside the main CDR run root")
    if output_dir == external_root or external_root in output_dir.parents:
        raise ValueError("Output must be outside the external-pressure run root")
    output_dir.mkdir(parents=True, exist_ok=False)

    hash_inventory: dict[str, str] = {}

    def record_hash(path: Path) -> str:
        path = path.resolve()
        value = sha256(path)
        try:
            key = str(path.relative_to(project))
        except ValueError:
            key = str(path)
        hash_inventory[key] = value
        return value

    prepare_manifest = json_load(run_root / "prepare_manifest.json")
    prediction_manifest = json_load(run_root / "predictions_pre_label_manifest.json")
    labels_receipt = json_load(run_root / "labels_read_receipt.json")
    reference_scores = pd.read_csv(run_root / "scores.csv")
    reference_contrasts = pd.read_csv(run_root / "contrasts.csv")
    reference_daily = pd.read_csv(run_root / "daily_errors.csv")
    old_scores = pd.read_csv(external_root / "scores_external_pressure_2024.csv")
    for path in [
        run_root / "prepare_manifest.json",
        run_root / "predictions_pre_label_manifest.json",
        run_root / "labels_read_receipt.json",
        run_root / "scores.csv",
        run_root / "contrasts.csv",
        run_root / "daily_errors.csv",
        external_root / "scores_external_pressure_2024.csv",
        econ_path,
    ]:
        record_hash(path)

    labels = pd.read_csv(econ_path, usecols=["ISO", "Timestamp", "Value", "FLAG"])
    labels["target_date"] = pd.to_datetime(labels["Timestamp"], format="%Y/%m/%d").dt.strftime("%Y-%m-%d")
    labels = labels[labels["ISO"].isin(COUNTRIES) & labels["target_date"].str.startswith("2024")].copy()
    labels = labels.rename(columns={"ISO": "country", "Value": "y_true"})
    if labels.duplicated(["country", "target_date"]).any():
        raise ValueError("Duplicate 2024 labels")
    label_flag_counts = {str(k): int(v) for k, v in labels["FLAG"].value_counts().items()}
    labels_hash = hash_inventory[str(econ_path)]

    unit_results: dict[str, dict] = {}
    recomputed_cap_rows: list[dict] = []
    recomputed_cell_rows: list[dict] = []
    recomputed_score_rows: list[dict] = []
    recomputed_daily_rows: list[dict] = []
    recomputed_contrast_rows: list[dict] = []
    external_regression_rows: list[dict] = []
    daily_by_unit: dict[str, pd.DataFrame] = {}
    score_lookup: dict[tuple[str, str], float] = {}
    external_hash_mismatches: list[str] = []
    external_source_hash = hashlib.sha256()
    external_source_file_count = 0

    for unit in UNITS:
        selection_dir = run_root / "selection" / unit
        calibration_dir = run_root / "calibration" / unit
        selection_path = selection_dir / "selection.json"
        candidates_path = selection_dir / "cap_ucb_candidates.csv"
        receipt_path = selection_dir / "selection_receipt.json"
        validation_path = run_root / "data" / "dev" / f"{unit}__validation.csv"
        development_path = run_root / "data" / "dev" / f"{unit}__development.csv"
        selection = json_load(selection_path)
        selection_receipt = json_load(receipt_path)
        candidates = pd.read_csv(candidates_path)
        selection_hash = record_hash(selection_path)
        record_hash(candidates_path)
        record_hash(receipt_path)
        validation_hash = record_hash(validation_path)
        development_hash = record_hash(development_path)

        # Selection receipt, eight frozen candidates, and tie-break consistency.
        candidate_pairs = set(zip(candidates["cap_quantile"].astype(float), candidates["ucb_type"].astype(str)))
        expected_pairs = {(q, ucb) for q in [0.25, 0.5, 0.75, 0.9] for ucb in ["hoeffding", "empirical_bernstein"]}
        selection_checks = {
            "eight_candidates": len(candidates) == 8 and candidate_pairs == expected_pairs,
            "all_active_dose_zero": bool(np.all(candidates["active_dose_coverage"].to_numpy(float) == 0.0)),
            "all_mean_effective_dose_zero": bool(np.all(candidates["mean_effective_dose"].to_numpy(float) == 0.0)),
            "all_mock_mae_tied": bool(candidates["mock_mae"].nunique(dropna=False) == 1),
            "selected_q25_hoeffding": selection["selected_cap_quantile"] == 0.25 and selection["selected_ucb_type"] == "hoeffding",
            "selection_receipt_hash": selection_receipt["selection_sha256"] == selection_hash,
            "selection_input_hash": selection["selection_input_sha256"] == validation_hash,
            "no_calibration_or_test_labels": not selection["calibration_labels_used"] and not selection["test_labels_used"],
        }

        # Recompute final full-2022 Q25 caps from raw prepared validation rows.
        validation = pd.read_csv(
            validation_path,
            usecols=["country", "target_date", "y_true", "y_pred_local", "missing_ratio", "recency"],
        )
        validation["layer"] = validation["country"] + "|" + (
            2 * (validation["missing_ratio"] > 0.1).astype(int) + (validation["recency"] > 0).astype(int)
        ).astype(str)
        validation["abs_local"] = np.abs(validation["y_true"] - validation["y_pred_local"])
        country_quantiles = validation.groupby("country")["abs_local"].quantile(0.25).to_dict()
        cap_error = 0.0
        country_quantile_error = 0.0
        cap_rows_ok = True
        cap_fallback_ok = True
        for layer in LAYERS:
            country = layer.split("|")[0]
            layer_values = validation.loc[validation["layer"] == layer, "abs_local"]
            rows = int(layer_values.size)
            layer_quantile = float(layer_values.quantile(0.25)) if rows else math.nan
            fallback = rows < 100
            cap = float(country_quantiles[country] if fallback else layer_quantile)
            recorded = selection["caps"][layer]
            cap_error = max(cap_error, abs(cap - float(recorded["cap"])))
            country_quantile_error = max(
                country_quantile_error, abs(float(country_quantiles[country]) - float(recorded["country_quantile"]))
            )
            cap_rows_ok = cap_rows_ok and rows == int(recorded["rows"])
            cap_fallback_ok = cap_fallback_ok and fallback == bool(recorded["fallback"])
            recomputed_cap_rows.append({
                "unit": unit,
                "layer": layer,
                "rows": rows,
                "country_quantile": country_quantiles[country],
                "fallback": fallback,
                "cap": cap,
            })
        selection_checks.update({
            "validation_rows": len(validation) == int(prepare_manifest["units"][unit]["outputs"]["validation"]["rows"]),
            "cap_values": cap_error <= TOL,
            "country_quantiles": country_quantile_error <= TOL,
            "cap_support_rows": cap_rows_ok,
            "cap_fallback_flags": cap_fallback_ok,
        })
        gate_hash_ok = True
        for country, gate_receipt in selection["gate_hashes"].items():
            gate_path = Path(gate_receipt["path"])
            actual_gate_hash = record_hash(gate_path)
            gate_hash_ok = gate_hash_ok and actual_gate_hash == gate_receipt["sha256"]
        selection_checks["gate_hashes"] = gate_hash_ok

        # Development 2023: q, layer, capped direction, zero-filled block contributions.
        development = pd.read_csv(development_path)
        development["target_date"] = pd.to_datetime(development["target_date"])
        development["day"] = (development["target_date"] - pd.Timestamp("2023-01-01")).dt.days
        if development["day"].min() != 0 or development["day"].max() != 362:
            raise ValueError(f"Unexpected development dates for {unit}")
        m = development["missing_ratio"].to_numpy(float)
        r = development["recency"].to_numpy(float)
        beta_missing = development["country"].map({c: selection["gates"][c]["beta_missing"] for c in COUNTRIES}).to_numpy(float)
        beta_recency = development["country"].map({c: selection["gates"][c]["beta_recency"] for c in COUNTRIES}).to_numpy(float)
        q = np.exp(-beta_missing * m - beta_recency * r / 28.0)
        q[(m >= 1.0) | (r >= 28.0)] = 0.0
        development["q"] = q
        development["layer"] = development["country"] + "|" + (
            2 * (m > 0.1).astype(int) + (r > 0).astype(int)
        ).astype(str)
        development["cap"] = development["layer"].map({layer: selection["caps"][layer]["cap"] for layer in LAYERS})
        alpha = development["country"].map({c: selection["gates"][c]["alpha_base_02"] for c in COUNTRIES}).to_numpy(float)
        raw_direction = alpha * (development["y_pred_cross"].to_numpy(float) - development["y_pred_local"].to_numpy(float))
        development["direction"] = development["q"].to_numpy(float) * np.clip(
            raw_direction, -development["cap"].to_numpy(float), development["cap"].to_numpy(float)
        )
        development["unit_radius_contribution"] = development["cap"] * development["q"] * WEIGHT / 14.0
        calibration = development.loc[development["day"] < 350].copy()
        calibration["block"] = calibration["day"] // 14
        calibration["base_abs_error"] = np.abs(calibration["y_true"] - calibration["y_pred_local"])
        epsilon = 0.05 / (12.0 * 4.0)
        certified_doses: dict[str, float] = {}
        support_checks = True
        cdr_json_for_support = json_load(calibration_dir / "cdr.json")
        for layer in LAYERS:
            subset = calibration.loc[calibration["layer"] == layer]
            occupied_rows = int(len(subset))
            occupied_blocks = int(subset["block"].nunique())
            eligible = occupied_rows >= 100 and occupied_blocks >= 5
            base_radii = subset.groupby("block")["unit_radius_contribution"].sum().reindex(range(25), fill_value=0.0).to_numpy(float)
            layer_record = cdr_json_for_support["certificate"]["layers"][layer]
            support_checks = support_checks and occupied_rows == int(layer_record["occupied_rows"])
            support_checks = support_checks and occupied_blocks == int(layer_record["occupied_blocks"])
            support_checks = support_checks and eligible == bool(layer_record["eligible"])
            passing_doses = [0.0]
            for dose in DOSES:
                if dose == 0.0:
                    cell = {
                        "unit": unit, "layer": layer, "eligible": eligible, "dose": dose,
                        "mean": 0.0, "width": 0.0, "ucb": 0.0, "epsilon": np.nan,
                        "k": 25, "ucb_type": "deterministic_zero", "passed": True,
                    }
                elif not eligible:
                    cell = {
                        "unit": unit, "layer": layer, "eligible": eligible, "dose": dose,
                        "mean": math.nan, "width": math.nan, "ucb": math.nan, "epsilon": epsilon,
                        "k": 25, "ucb_type": selection["selected_ucb_type"], "passed": False,
                    }
                else:
                    row_loss = (
                        np.abs(subset["y_true"] - (subset["y_pred_local"] + dose * subset["direction"]))
                        - subset["base_abs_error"]
                    ) * WEIGHT
                    block_values = (
                        pd.DataFrame({"block": subset["block"].to_numpy(int), "loss": row_loss.to_numpy(float)})
                        .groupby("block")["loss"].sum().reindex(range(25), fill_value=0.0).to_numpy(float) / 14.0
                    )
                    mean = float(block_values.mean())
                    radii = dose * base_radii
                    width = float(math.sqrt(2.0 * math.log(1.0 / epsilon) * np.sum(radii * radii)) / 25.0)
                    ucb = mean + width
                    passed = bool(ucb <= 0.0)
                    cell = {
                        "unit": unit, "layer": layer, "eligible": eligible, "dose": dose,
                        "mean": mean, "width": width, "ucb": ucb, "epsilon": epsilon,
                        "k": 25, "ucb_type": "hoeffding", "passed": passed,
                    }
                    if passed:
                        passing_doses.append(dose)
                recomputed_cell_rows.append(cell)
            certified_doses[layer] = max(passing_doses) if eligible else 0.0

        recomputed_cells = pd.DataFrame(recomputed_cell_rows)
        recomputed_cells = recomputed_cells.loc[recomputed_cells["unit"] == unit].copy()
        reference_cells = pd.read_csv(calibration_dir / "cdr_cells.csv")
        cell_comparison = recomputed_cells.merge(
            reference_cells, on=["unit", "layer", "dose"], how="outer", suffixes=("_new", "_ref"), indicator=True
        )
        numeric_cell_errors = {
            field: max_abs(cell_comparison[f"{field}_new"], cell_comparison[f"{field}_ref"])
            for field in ["mean", "width", "ucb", "epsilon", "k"]
        }
        categorical_cells_ok = bool(
            np.all(cell_comparison["_merge"] == "both")
            and np.all(cell_comparison["eligible_new"].astype(bool) == cell_comparison["eligible_ref"].astype(bool))
            and np.all(cell_comparison["ucb_type_new"] == cell_comparison["ucb_type_ref"])
            and np.all(cell_comparison["passed_new"].astype(bool) == cell_comparison["passed_ref"].astype(bool))
        )
        cdr_json_path = calibration_dir / "cdr.json"
        cdr_json = json_load(cdr_json_path)
        cdr_json_hash = record_hash(cdr_json_path)
        record_hash(calibration_dir / "cdr_cells.csv")
        binary_json_path = calibration_dir / "binary_ltt.json"
        global_json_path = calibration_dir / "global_certificate.json"
        binary_json = json_load(binary_json_path)
        global_json = json_load(global_json_path)
        record_hash(binary_json_path)
        record_hash(calibration_dir / "binary_ltt_cells.csv")
        record_hash(global_json_path)
        record_hash(calibration_dir / "global_certificate_cells.csv")
        expected_tail = pd.date_range("2023-12-17", "2023-12-29").strftime("%Y-%m-%d").tolist()
        cdr_layers_zero = all(value == 0.0 for value in certified_doses.values())
        recorded_cdr_zero = all(float(v["certified_dose"]) == 0.0 for v in cdr_json["certificate"]["layers"].values())
        binary_zero = all(float(v["certified_dose"]) == 0.0 for v in binary_json["certificate"]["layers"].values())
        global_zero = all(float(v["certified_dose"]) == 0.0 for v in global_json["certificate"]["layers"].values())
        binary_positive_fail = all(not bool(cell["passed"]) for cell in binary_json["certificate"]["cells"] if cell["dose"] > 0)
        global_positive_fail = all(not bool(cell["passed"]) for cell in global_json["certificate"]["cells"] if cell["dose"] > 0)
        calibration_checks = {
            "development_rows": len(development) == int(prepare_manifest["units"][unit]["outputs"]["development"]["rows"]),
            "development_hash": cdr_json["calibration_input_sha256"] == development_hash,
            "selection_hash_in_certificate": cdr_json["selection_sha256"] == selection_hash,
            "25_complete_blocks_and_13_day_tail": cdr_json["certificate"]["k_blocks"] == 25 and cdr_json["certificate"]["excluded_tail"] == expected_tail,
            "epsilon_allocation": abs(float(cdr_json["certificate"]["epsilon_per_cell"]) - epsilon) <= 1e-18 and abs(float(cdr_json["certificate"]["delta_allocated"]) - 0.05) <= 1e-18,
            "support_100_rows_5_blocks": support_checks,
            "cell_shape_and_categories": len(cell_comparison) == 60 and categorical_cells_ok,
            "cell_numeric_values": max(numeric_cell_errors.values()) <= TOL,
            "recomputed_12_layer_doses_zero": cdr_layers_zero,
            "recorded_12_layer_doses_zero": recorded_cdr_zero,
            "binary_receipt_zero": binary_zero and binary_positive_fail,
            "global_receipt_zero": global_zero and global_positive_fail,
        }

        # Prediction 2024: raw-row identity, fixed forecast-time formulas, and zero CDR doses.
        prediction_path = run_root / "predictions" / f"{unit}.csv"
        prediction_hash = record_hash(prediction_path)
        prediction = pd.read_csv(prediction_path)
        p_m = prediction["missing_ratio"].to_numpy(float)
        p_r = prediction["recency"].to_numpy(float)
        p_bm = prediction["country"].map({c: selection["gates"][c]["beta_missing"] for c in COUNTRIES}).to_numpy(float)
        p_br = prediction["country"].map({c: selection["gates"][c]["beta_recency"] for c in COUNTRIES}).to_numpy(float)
        p_q = np.exp(-p_bm * p_m - p_br * p_r / 28.0)
        p_q[(p_m >= 1.0) | (p_r >= 28.0)] = 0.0
        p_layer = prediction["country"] + "|" + (
            2 * (p_m > 0.1).astype(int) + (p_r > 0).astype(int)
        ).astype(str)
        p_cap = p_layer.map({layer: selection["caps"][layer]["cap"] for layer in LAYERS}).to_numpy(float)
        p_alpha = prediction["country"].map({c: selection["gates"][c]["alpha_base_02"] for c in COUNTRIES}).to_numpy(float)
        p_direction = p_q * np.clip(
            p_alpha * (prediction["pred__direct_C"].to_numpy(float) - prediction["pred__local"].to_numpy(float)),
            -p_cap, p_cap,
        )
        prediction_formula_errors = {
            "q": max_abs(p_q, prediction["q"]),
            "cap": max_abs(p_cap, prediction["cap"]),
            "direction": max_abs(p_direction, prediction["direction"]),
            "cdr_minus_local": max_abs(prediction["pred__cdr"], prediction["pred__local"]),
            "binary_minus_local": max_abs(prediction["pred__binary_ltt"], prediction["pred__local"]),
            "global_minus_local": max_abs(prediction["pred__global_certificate"], prediction["pred__local"]),
        }
        layer_mismatches = int(np.sum(p_layer.to_numpy(str) != prediction["layer"].to_numpy(str)))
        prediction_checks = {
            "72468_rows": len(prediction) == 72468 == int(prediction_manifest["units"][unit]["rows"]),
            "prediction_hash": prediction_hash == prediction_manifest["units"][unit]["sha256"],
            "complete_unique_design": not prediction.duplicated(["country", "target_date", "seed", "scenario"]).any()
            and prediction["target_date"].nunique() == 366 and prediction["scenario"].nunique() == 22
            and prediction["country"].nunique() == 3 and prediction["seed"].nunique() == 3,
            "forecast_time_q_cap_direction": max(prediction_formula_errors["q"], prediction_formula_errors["cap"], prediction_formula_errors["direction"]) <= TOL,
            "forecast_time_layer": layer_mismatches == 0,
            "cdr_certified_dose_zero": bool(np.all(prediction["certified_dose__cdr"].to_numpy(float) == 0.0)),
            "cdr_effective_dose_zero": bool(np.all(prediction["effective_dose__cdr"].to_numpy(float) == 0.0)),
            "cdr_equals_local": prediction_formula_errors["cdr_minus_local"] <= TOL,
            "binary_global_equal_local": max(prediction_formula_errors["binary_minus_local"], prediction_formula_errors["global_minus_local"]) <= TOL,
            "local_fallback_receipt": set(prediction["fusion_mode"].unique()) == {"local"}
            and set(prediction["fallback_reason"].unique()) == {"no_positive_certificate"},
            "selection_calibration_hashes_in_rows": set(prediction["selection_hash"].unique()) == {selection_hash}
            and set(prediction["calibration_hash"].unique()) == {cdr_json_hash},
        }

        # Independently attach ECON labels and compute eight-method country-equal MAE.
        scored = prediction.merge(
            labels[["country", "target_date", "y_true"]],
            on=["country", "target_date"], how="left", validate="many_to_one"
        )
        labels_complete = bool(scored["y_true"].notna().all())
        for method in METHODS:
            scored[f"ae__{method}"] = np.abs(scored["y_true"] - scored[f"pred__{method}"])
        country_daily = scored.groupby(["target_date", "country"], as_index=False)[[f"ae__{m}" for m in METHODS]].mean()
        daily = country_daily.groupby("target_date")[[f"ae__{m}" for m in METHODS]].mean().sort_index()
        daily.columns = METHODS
        daily_by_unit[unit] = daily
        for method in METHODS:
            value = float(daily[method].mean())
            score_lookup[(unit, method)] = value
            recomputed_score_rows.append({"unit": unit, "method": method, "mae": value})
        for target_date, row in daily.iterrows():
            recomputed_daily_rows.append({"unit": unit, "target_date": target_date, **{m: float(row[m]) for m in METHODS}})
        prediction_checks["labels_complete"] = labels_complete

        # Row-level regression against original external per-seed mono/pressure files.
        unit_external_max = {"mono": 0.0, "pressure_fixed": 0.0}
        unit_external_rows = 0
        backbone, training_mode = unit.split("__")
        for country in COUNTRIES:
            task = external_root / "tasks" / f"external__{backbone}__{country}__{training_mode}"
            task_summary = json_load(task / "summary.json")
            summary_hashes = {Path(item["path"]).name: item["sha256"] for item in task_summary["wide_files"]}
            for scenario in sorted(prediction["scenario"].unique()):
                external_path = task / "method_predictions" / f"{scenario}.csv"
                external_hash = sha256(external_path)
                external_source_hash.update(f"{external_path}:{external_hash}\n".encode("utf-8"))
                external_source_file_count += 1
                if external_hash != summary_hashes[external_path.name]:
                    external_hash_mismatches.append(str(external_path))
                external = pd.read_csv(
                    external_path,
                    usecols=["country", "target_date", "seed", "pred__mono_full", "pred__pressure_fixed_alpha"],
                )
                original = prediction.loc[
                    (prediction["country"] == country) & (prediction["scenario"] == scenario),
                    ["country", "target_date", "seed", "pred__mono", "pred__pressure_fixed"],
                ]
                regression = original.merge(
                    external, on=["country", "target_date", "seed"], how="outer", validate="one_to_one", indicator=True
                )
                unit_external_rows += len(regression)
                if not np.all(regression["_merge"] == "both"):
                    unit_external_max["mono"] = math.inf
                    unit_external_max["pressure_fixed"] = math.inf
                    continue
                unit_external_max["mono"] = max(
                    unit_external_max["mono"], max_abs(regression["pred__mono"], regression["pred__mono_full"])
                )
                unit_external_max["pressure_fixed"] = max(
                    unit_external_max["pressure_fixed"], max_abs(regression["pred__pressure_fixed"], regression["pred__pressure_fixed_alpha"])
                )
        external_regression_rows.append({"unit": unit, "rows": unit_external_rows, **{f"max_abs__{k}": v for k, v in unit_external_max.items()}})
        prediction_checks["external_mono_pressure_row_regression"] = unit_external_rows == 72468 and max(unit_external_max.values()) <= TOL

        unit_results[unit] = {
            "selection": {
                "checks": selection_checks,
                "candidate_rows": int(len(candidates)),
                "mock_mae": sorted(candidates["mock_mae"].unique().tolist()),
                "max_abs_cap_error": cap_error,
                "max_abs_country_quantile_error": country_quantile_error,
                "validation_rows": int(len(validation)),
                "validation_sha256": validation_hash,
                "selection_sha256": selection_hash,
                "pass": all(selection_checks.values()),
            },
            "calibration": {
                "checks": calibration_checks,
                "development_rows": int(len(development)),
                "development_sha256": development_hash,
                "complete_block_rows": int(len(calibration)),
                "excluded_tail_rows": int(len(development) - len(calibration)),
                "occupied_rows": {layer: int(record["occupied_rows"]) for layer, record in cdr_json["certificate"]["layers"].items()},
                "recomputed_certified_doses": certified_doses,
                "max_abs_cell_errors": numeric_cell_errors,
                "pass": all(calibration_checks.values()),
            },
            "prediction": {
                "checks": prediction_checks,
                "rows": int(len(prediction)),
                "sha256": prediction_hash,
                "formula_max_abs_errors": prediction_formula_errors,
                "layer_mismatches": layer_mismatches,
                "external_regression": {"rows": unit_external_rows, "rows_detail": unit_external_rows, "max_abs": unit_external_max},
                "pass": all(prediction_checks.values()),
            },
        }

    recomputed_scores = pd.DataFrame(recomputed_score_rows)
    score_comparison = recomputed_scores.merge(reference_scores, on=["unit", "method"], suffixes=("_new", "_ref"), validate="one_to_one")
    score_comparison["abs_error"] = np.abs(score_comparison["mae_new"] - score_comparison["mae_ref"])
    max_score_error = float(score_comparison["abs_error"].max())

    recomputed_daily = pd.DataFrame(recomputed_daily_rows)
    daily_comparison = recomputed_daily.merge(reference_daily, on=["unit", "target_date"], suffixes=("_new", "_ref"), validate="one_to_one")
    daily_method_errors = {m: max_abs(daily_comparison[f"{m}_new"], daily_comparison[f"{m}_ref"]) for m in METHODS}
    max_daily_error = max(daily_method_errors.values())

    contrast_error = {"difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    contrast_lookup: dict[tuple[str, str, str], dict] = {}
    for _, reference in reference_contrasts.iterrows():
        unit = reference["unit"]
        candidate = reference["candidate"]
        comparator = reference["reference"]
        daily_difference = (daily_by_unit[unit][candidate] - daily_by_unit[unit][comparator]).to_numpy(float)
        difference = score_lookup[(unit, candidate)] - score_lookup[(unit, comparator)]
        low, high = circular_block_ci(daily_difference)
        row = {
            "unit": unit, "candidate": candidate, "reference": comparator,
            "difference": difference, "ci95_low": low, "ci95_high": high,
            "block_days": 14, "draws": 2000, "bootstrap_seed": BOOTSTRAP_SEED,
        }
        recomputed_contrast_rows.append(row)
        contrast_lookup[(unit, candidate, comparator)] = row
        for field in contrast_error:
            contrast_error[field] = max(contrast_error[field], abs(float(row[field]) - float(reference[field])))

    old_regression_errors = {
        "candidate_mae": 0.0, "reference_mae": 0.0, "difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0
    }
    old_regression_rows = 0
    for _, old in old_scores.iterrows():
        unit = f"{old['backbone']}__{old['training_mode']}"
        key = (unit, "mono", "pressure_fixed")
        if key not in contrast_lookup:
            old_regression_errors = {k: math.inf for k in old_regression_errors}
            continue
        new = contrast_lookup[key]
        old_ci = json.loads(old["ci95"])
        comparisons = {
            "candidate_mae": (score_lookup[(unit, "mono")], old["candidate_mae"]),
            "reference_mae": (score_lookup[(unit, "pressure_fixed")], old["reference_mae"]),
            "difference": (new["difference"], old["mae_difference"]),
            "ci95_low": (new["ci95_low"], old_ci[0]),
            "ci95_high": (new["ci95_high"], old_ci[1]),
        }
        for field, (new_value, old_value) in comparisons.items():
            old_regression_errors[field] = max(old_regression_errors[field], abs(float(new_value) - float(old_value)))
        old_regression_rows += 1

    # Hash and row-count reconciliation across the pre-label and label-read receipts.
    receipt_checks = {
        "pre_label_manifest_hash": labels_receipt["pre_label_manifest_sha256"] == hash_inventory[str((run_root / "predictions_pre_label_manifest.json").relative_to(project))],
        "econ_hash": labels_receipt["source_sha256"] == labels_hash,
        "econ_rows": len(labels) == 1098 == int(labels_receipt["rows"]),
        "econ_flags": label_flag_counts == {str(k): int(v) for k, v in labels_receipt["flags"].items()},
        "score_rows": len(score_comparison) == 32,
        "daily_rows": len(daily_comparison) == 1464,
        "contrast_rows": len(recomputed_contrast_rows) == 28,
        "old_regression_rows": old_regression_rows == 4,
        "external_source_hashes": len(external_hash_mismatches) == 0,
    }
    global_checks = {
        "eight_method_scores": max_score_error <= TOL,
        "daily_errors": max_daily_error <= TOL,
        "all_contrast_point_estimates_and_cis": max(contrast_error.values()) <= TOL,
        "old_external_scores_regression": max(old_regression_errors.values()) <= TOL,
        "all_receipts_and_row_counts": all(receipt_checks.values()),
        "all_unit_checks": all(
            unit_results[u][section]["pass"] for u in UNITS for section in ["selection", "calibration", "prediction"]
        ),
    }

    failures = []
    for unit in UNITS:
        for section in ["selection", "calibration", "prediction"]:
            for name, passed in unit_results[unit][section]["checks"].items():
                if not passed:
                    failures.append(f"{unit}.{section}.{name}")
    failures.extend(name for name, passed in {**global_checks, **receipt_checks}.items() if not passed)
    failures.extend(f"external_source_hash:{path}" for path in external_hash_mismatches)
    failures = sorted(set(failures))

    report = {
        "verification": {
            "name": "CDR-Fusion v1 four-unit independent verification",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "implementation": str(Path(__file__).resolve()),
            "main_cdr_modules_imported_or_called": False,
            "numeric_tolerance": TOL,
            "formula": {
                "q": "exp(-beta_missing*m-beta_recency*r/28), then q=0 if m>=1 or r>=28",
                "layer": "country|(2*I(m>0.1)+I(r>0))",
                "direction": "q*clip(alpha_base_02*(C-L),-cap,cap)",
                "weight": WEIGHT,
                "block": "sum row contributions / 14; 25 blocks; exclude final 13 days",
                "hoeffding": "mean + sqrt(2*log(1/epsilon)*sum(block_radius^2))/25",
                "bootstrap": "fresh default_rng(20261105) per contrast; 27 circular 14-day blocks; truncate to 366; 2000 means; percentile 2.5/97.5",
            },
        },
        "overall_pass": not failures,
        "failures": failures,
        "units": unit_results,
        "labels": {"rows": int(len(labels)), "flag_counts": label_flag_counts, "sha256": labels_hash},
        "scores": {"rows": int(len(score_comparison)), "max_abs_error": max_score_error},
        "daily_errors": {"rows": int(len(daily_comparison)), "max_abs_error": max_daily_error, "by_method": daily_method_errors},
        "contrasts": {"rows": len(recomputed_contrast_rows), "max_abs_error": contrast_error},
        "old_external_scores_regression": {"rows": old_regression_rows, "max_abs_error": old_regression_errors},
        "external_row_regression": {
            "rows_per_unit": {row["unit"]: row["rows"] for row in external_regression_rows},
            "source_file_count": external_source_file_count,
            "combined_path_sha256": external_source_hash.hexdigest(),
            "hash_mismatches": external_hash_mismatches,
        },
        "receipt_checks": receipt_checks,
        "global_checks": global_checks,
        "input_sha256": dict(sorted(hash_inventory.items())),
        "evidence_boundaries": [
            "2022 eight-candidate zero activity and Q25/Hoeffding tie-break are receipt-level checks; mock MAE and empirical-Bernstein candidates were not re-run.",
            "Final Q25 caps are recomputed from prepared validation2022 raw rows; gates are authenticated by SHA256 and then applied independently.",
            "Prepared development/prediction generation and base-model training/replication are outside this numerical replay.",
            "2024 is retrospective previously used evidence, not untouched confirmatory evidence.",
            "Numerical agreement does not prove macroblock independence or stable layer-conditional deployment risks.",
        ],
    }

    recomputed_caps_df = pd.DataFrame(recomputed_cap_rows)
    all_cells_df = pd.DataFrame(recomputed_cell_rows)
    contrasts_df = pd.DataFrame(recomputed_contrast_rows)
    external_df = pd.DataFrame(external_regression_rows)
    recomputed_caps_df.to_csv(output_dir / "recomputed_selection_caps.csv", index=False)
    all_cells_df.to_csv(output_dir / "recomputed_cdr_cells.csv", index=False)
    recomputed_scores.to_csv(output_dir / "recomputed_scores.csv", index=False)
    recomputed_daily.to_csv(output_dir / "recomputed_daily_errors.csv", index=False)
    contrasts_df.to_csv(output_dir / "recomputed_contrasts.csv", index=False)
    external_df.to_csv(output_dir / "external_regression_summary.csv", index=False)
    report_path = output_dir / "independent_verification.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output_manifest = {
        "output_sha256": {
            path.name: sha256(path)
            for path in sorted(output_dir.iterdir()) if path.is_file() and path.name != "output_manifest.json"
        }
    }
    (output_dir / "output_manifest.json").write_text(json.dumps(output_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "overall_pass": report["overall_pass"],
        "failures": failures,
        "max_score_error": max_score_error,
        "max_daily_error": max_daily_error,
        "max_contrast_error": contrast_error,
        "max_old_regression_error": old_regression_errors,
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
