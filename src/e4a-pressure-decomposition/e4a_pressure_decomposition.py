#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from e1_strong_baselines import circular_indices, holm_adjust, paired_stats

UNITS = [
    ("msgnet", "natural"),
    ("msgnet", "augmented"),
    ("timexer", "natural"),
    ("timexer", "augmented"),
]
COUNTRIES = ["FRA", "DEU", "BEL"]
METHODS = ["local_alpha0", "direct_C", "fixed_R_02", "pressure_fixed_alpha",
           "mono_full", "mono_missing_only", "mono_recency_only", "grouped_alpha"]
FAMILIES = {
    "natural": ["natural"],
    "random": [f"random{level}_p{seed}" for level in (10, 30, 50) for seed in (101, 202, 303)],
    "block": [f"block{length}_p{seed}" for length in (1, 3, 7) for seed in (101, 202, 303)],
    "delay": ["delay1", "delay3", "delay7"],
}
SEVERE = {
    "natural": ["natural"],
    "random": ["random50_p101", "random50_p202", "random50_p303"],
    "block": ["block7_p101", "block7_p202", "block7_p303"],
    "delay": ["delay7"],
}
ALL_SCENARIOS = [scenario for family in ("natural", "random", "block", "delay")
                 for scenario in FAMILIES[family]]
UNIT_KEYS = [f"{b}__{m}" for b, m in UNITS]
PRIOR_KEYS = {
    "msgnet__natural": "msgnet_natural",
    "msgnet__augmented": "msgnet_augmented",
    "timexer__natural": "timexer_natural",
    "timexer__augmented": "timexer_augmented",
}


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


def load_raw_package(tar_path: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    receipts: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile()
                   and len(Path(m.name).parts) == 4
                   and Path(m.name).parts[0] == "tasks"
                   and Path(m.name).parts[2] == "method_predictions"
                   and m.name.endswith(".csv")]
        if len(members) != 264:
            raise ValueError(f"expected 264 method prediction files, got {len(members)}")
        for member in members:
            parts = Path(member.name).parts
            if len(parts) != 4 or parts[0] != "tasks" or parts[2] != "method_predictions" \
                    or not parts[3].endswith(".csv"):
                raise ValueError(f"unexpected archive member: {member.name}")
            fileobj = archive.extractfile(member)
            if fileobj is None:
                raise ValueError(f"cannot read {member.name}")
            raw = fileobj.read()
            frame = pd.read_csv(io.BytesIO(raw))
            required = {"country", "target_date", "seed", "backbone", "training_mode",
                        "scenario", "missing_ratio", "recency"} | {f"pred__{m}" for m in METHODS}
            if not required.issubset(frame.columns):
                raise ValueError(f"missing columns in {member.name}: {required - set(frame.columns)}")
            if len(frame) != 1098:
                raise ValueError(f"{member.name}: expected 1098 rows, got {len(frame)}")
            frame["target_date"] = pd.to_datetime(frame["target_date"], errors="raise")
            if frame.duplicated(["country", "target_date", "seed"]).any():
                raise ValueError(f"{member.name}: duplicate keys")
            pred_columns = [f"pred__{method}" for method in METHODS]
            if not np.isfinite(frame[pred_columns].to_numpy(float)).all():
                raise ValueError(f"{member.name}: non-finite method prediction")
            scenario = parts[3][:-4]
            if frame.scenario.nunique() != 1 or frame.scenario.iloc[0] != scenario:
                raise ValueError(f"{member.name}: scenario mismatch")
            unit = f"{frame.backbone.iloc[0]}__{frame.training_mode.iloc[0]}"
            if unit not in UNIT_KEYS:
                raise ValueError(f"unexpected unit {unit}")
            frames.append(frame)
            receipts.append({"member": member.name, "bytes": len(raw),
                             "sha256": hashlib.sha256(raw).hexdigest()})
    all_rows = pd.concat(frames, ignore_index=True)
    expected_rows = 264 * 1098
    if len(all_rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} strategy rows, got {len(all_rows)}")
    keys = ["backbone", "training_mode", "country", "target_date", "seed", "scenario"]
    if all_rows.duplicated(keys).any():
        raise ValueError("duplicate strategy prediction")
    expected_dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    for unit in UNIT_KEYS:
        backbone, mode = unit.split("__")
        current = all_rows[(all_rows.backbone == backbone) & (all_rows.training_mode == mode)]
        if len(current) != 72468:
            raise ValueError(f"{unit}: expected 72468 strategy rows, got {len(current)}")
        if set(current.country) != set(COUNTRIES):
            raise ValueError(f"{unit}: country roster mismatch")
        if set(current.seed) != {11, 22, 33}:
            raise ValueError(f"{unit}: seed roster mismatch")
        if set(current.scenario) != set(ALL_SCENARIOS):
            raise ValueError(f"{unit}: scenario roster mismatch")
        if set(current.target_date) != set(expected_dates):
            raise ValueError(f"{unit}: target-date grid mismatch")
        for scenario in ALL_SCENARIOS:
            block = current[current.scenario == scenario]
            if len(block) != 3294 or block.duplicated(["country", "target_date", "seed"]).any():
                raise ValueError(f"{unit}/{scenario}: incomplete or duplicated grid")
    return all_rows, receipts


def load_labels(path: Path) -> pd.DataFrame:
    econ = pd.read_csv(path)
    econ["target_date"] = pd.to_datetime(econ["Timestamp"], format="%Y/%m/%d", errors="raise")
    labels = econ[(econ.ISO.isin(COUNTRIES)) &
                  (econ.target_date >= "2024-01-01") &
                  (econ.target_date <= "2024-12-31")][["ISO", "target_date", "Value"]].copy()
    labels = labels.rename(columns={"ISO": "country", "Value": "y"})
    labels["y"] = pd.to_numeric(labels.y, errors="raise")
    if len(labels) != 1098 or labels.y.isna().any() or labels.duplicated(["country", "target_date"]).any():
        raise ValueError("2024 label grid is not exactly three countries x 366 days")
    return labels


def build_errors(raw: pd.DataFrame, labels: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    merged = raw.merge(labels, on=["country", "target_date"], how="left", validate="many_to_one")
    if merged.y.isna().any():
        raise ValueError("missing label after merge")
    if merged[[f"pred__{method}" for method in METHODS]].isna().any().any():
        raise ValueError("missing method prediction after merge")
    keys = ["backbone", "training_mode", "country", "target_date", "scenario"]
    group_sizes = merged.groupby(keys, sort=False).size()
    if not (group_sizes == len([11, 22, 33])).all():
        raise ValueError("every strategy group must contain exactly three seeds before averaging")
    ae_columns = []
    for method in METHODS:
        column = f"ae__{method}"
        merged[column] = np.abs(merged[f"pred__{method}"].to_numpy(float) - merged.y.to_numpy(float))
        ae_columns.append(column)
    averaged = merged.groupby(keys, as_index=False, sort=False)[ae_columns].mean()
    errors = averaged.melt(id_vars=keys, value_vars=ae_columns,
                           var_name="method", value_name="abs_error")
    errors["method"] = errors.method.str.replace("ae__", "", regex=False)
    if errors.abs_error.isna().any():
        raise ValueError("non-finite seed-averaged error")
    return len(merged), errors


def method_metrics(errors: pd.DataFrame) -> pd.DataFrame:
    country = (errors.groupby(["backbone", "training_mode", "country", "method"],
                              as_index=False).abs_error.mean()
               .rename(columns={"abs_error": "mae"}))
    equal = (country.groupby(["backbone", "training_mode", "method"], as_index=False).mae.mean())
    equal["country"] = "equal_country_mean"
    out = pd.concat([country, equal], ignore_index=True)
    out["unit"] = out.backbone + "__" + out.training_mode
    return out[["unit", "backbone", "training_mode", "method", "country", "mae"]]


def scenario_series(errors: pd.DataFrame, unit: str, scenarios: list[str],
                    country: str | None = None) -> np.ndarray:
    backbone, mode = unit.split("__")
    current = errors[(errors.backbone == backbone) & (errors.training_mode == mode) &
                     (errors.scenario.isin(scenarios))]
    if country is not None:
        current = current[current.country == country]
    if current.empty:
        raise ValueError(f"empty scenario series for {unit}")
    matrix = (current.groupby(["target_date", "country"], as_index=False).abs_error.mean()
              .pivot(index="target_date", columns="country", values="abs_error"))
    matrix = matrix.reindex(columns=COUNTRIES).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete panel for {unit}")
    if country is not None:
        return matrix[country].to_numpy(float)
    return matrix.to_numpy(float)


def difference_series(errors: pd.DataFrame, unit: str, scenarios: list[str],
                      reference: str = "pressure_fixed_alpha",
                      candidate: str = "mono_full") -> np.ndarray:
    a = errors[(errors.method == candidate) & (errors.backbone == unit.split("__")[0]) &
               (errors.training_mode == unit.split("__")[1]) & (errors.scenario.isin(scenarios))]
    b = errors[(errors.method == reference) & (errors.backbone == unit.split("__")[0]) &
               (errors.training_mode == unit.split("__")[1]) & (errors.scenario.isin(scenarios))]
    a = a.groupby(["target_date", "country"], as_index=False).abs_error.mean()
    b = b.groupby(["target_date", "country"], as_index=False).abs_error.mean()
    merged = a.merge(b, on=["target_date", "country"], suffixes=("_a", "_b"), validate="one_to_one")
    merged["difference"] = merged.abs_error_a - merged.abs_error_b
    matrix = merged.pivot(index="target_date", columns="country", values="difference")
    matrix = matrix.reindex(columns=COUNTRIES).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete difference panel for {unit}")
    return matrix.to_numpy(float)


def scalar_stats(daily: np.ndarray, block: int, draws: int, seed: int) -> dict[str, Any]:
    daily = np.asarray(daily, float)
    idx = circular_indices(len(daily), draws, block, seed)
    boot = daily[idx].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    centered = daily - daily.mean()
    null = centered[idx].mean(axis=1)
    p_value = float((1 + np.sum(np.abs(null) >= abs(daily.mean()))) / (draws + 1))
    return {"difference": float(daily.mean()), "ci95_low": float(low),
            "ci95_high": float(high), "p_value_unadjusted": p_value,
            "dates": int(len(daily))}


def simultaneous_interval(daily: np.ndarray, family_size: int, block: int,
                          draws: int, seed: int) -> tuple[float, float]:
    alpha = 0.05 / family_size
    idx = circular_indices(len(daily), draws, block, seed)
    boot = daily[idx].mean(axis=1).mean(axis=1)
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def flat_stats(stats: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in stats.items() if key != "country_rows"}


def holm_rows(frame: pd.DataFrame, family_size: int) -> pd.DataFrame:
    if len(frame) != family_size:
        raise ValueError(f"Holm family size mismatch: rows={len(frame)}, declared={family_size}")
    out = frame.copy()
    out["holm_adjusted_p"] = holm_adjust(out.p_value_unadjusted.tolist())
    out["family_size"] = family_size
    out["holm_reject_05"] = out.holm_adjusted_p < 0.05
    out["interpretation"] = [
        ("supports mono improvement" if diff < 0 else "supports mono worsening")
        if reject else "insufficient evidence"
        for diff, reject in zip(out.difference, out.holm_reject_05)
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path,
                        default=Path("materials/next_experiments/protocols/e4a_pressure_decomposition_v1.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/runs/e4a_pressure_decomposition_20261125"))
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    protocol_path = (workspace / args.protocol).resolve() if not args.protocol.is_absolute() else args.protocol
    output = (workspace / args.output).resolve() if not args.output.is_absolute() else args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol = read_json(protocol_path)
    if protocol.get("status") != "frozen_after_dry_run_before_formal_scores":
        raise ValueError("protocol is not in the post-dry-run frozen state")

    input_receipts = {}
    for key in ["method_predictions_tar", "labels", "prior_scores", "prior_contrasts",
                "prior_metrics", "replicated_base_identity"]:
        item = protocol["inputs"][key]
        input_receipts[key] = verify_hash(workspace / item["path"], item["sha256"], key)

    raw, file_receipts = load_raw_package(workspace / protocol["inputs"]["method_predictions_tar"]["path"])
    if len(file_receipts) != protocol["reproduction_checks"]["expected_files"]:
        raise AssertionError("method file count mismatch")
    labels = load_labels(workspace / protocol["inputs"]["labels"]["path"])
    strategy_rows, errors = build_errors(raw, labels)
    if strategy_rows != protocol["reproduction_checks"]["expected_unit_rows"]:
        raise AssertionError(f"expected {protocol['reproduction_checks']['expected_unit_rows']} strategy prediction rows, got {strategy_rows}")

    metrics = method_metrics(errors)
    # Reproduce report-20 method MAEs at all22 equal-country.
    prior_metrics = pd.read_csv(workspace / protocol["inputs"]["prior_metrics"]["path"])
    prior_all = prior_metrics[(prior_metrics.aggregation_level == "overall") &
                              (prior_metrics.country == "equal_country_mean")]
    check_rows = []
    for unit in UNIT_KEYS:
        backbone, mode = unit.split("__")
        for method in ["mono_full", "pressure_fixed_alpha", "fixed_R_02", "local_alpha0"]:
            got = metrics[(metrics.unit == unit) & (metrics.method == method) &
                          (metrics.country == "equal_country_mean")].mae
            old = prior_all[(prior_all.backbone == backbone) & (prior_all.training_mode == mode) &
                            (prior_all.method == method)].mae
            if len(got) != 1 or len(old) != 1:
                raise AssertionError(f"cannot align prior metric {unit}/{method}")
            delta = abs(float(got.iloc[0]) - float(old.iloc[0]))
            check_rows.append({"unit": unit, "method": method, "max_abs_difference": delta})
            if delta > 1e-8:
                raise AssertionError(f"MAE does not reproduce report 20: {unit}/{method} delta={delta}")

    # Reproduce prior four primary contrasts.
    prior_scores = pd.read_csv(workspace / protocol["inputs"]["prior_scores"]["path"], dtype=str)
    prior_scores["ci95"] = prior_scores["ci95"].apply(json.loads)
    prior_scores["mae_difference"] = prior_scores["mae_difference"].astype(float)
    b = protocol["bootstrap"]
    primary_rows = []
    reproduction = {}
    for unit in UNIT_KEYS:
        series = difference_series(errors, unit, ALL_SCENARIOS)
        stats = paired_stats(series, b["block_days"], b["draws"], b["seed"])
        old = prior_scores[(prior_scores.backbone == unit.split("__")[0]) &
                           (prior_scores.training_mode == unit.split("__")[1]) &
                           (prior_scores.scenario == "equal_scenario_mean") &
                           (prior_scores.aggregation_level == "overall")]
        if len(old) != 1:
            raise AssertionError(f"cannot align prior score for {unit}")
        old = old.iloc[0]
        if int(old.block_days) != b["block_days"] or int(old.draws) != b["draws"] or int(old.bootstrap_seed) != b["seed"]:
            raise AssertionError(f"prior bootstrap settings changed for {unit}")
        if abs(stats["difference"] - old.mae_difference) > protocol["reproduction_checks"]["point_tolerance"]:
            raise AssertionError(f"point mismatch for {unit}")
        for got, want in zip([stats["ci95_low"], stats["ci95_high"]], old.ci95):
            if abs(got - want) > protocol["reproduction_checks"]["ci_tolerance"]:
                raise AssertionError(f"CI mismatch for {unit}: {got} vs {want}")
        simultaneous_low, simultaneous_high = simultaneous_interval(
            series, 4, b["block_days"], b["draws"], b["seed"])
        row = {
            "unit": unit,
            "candidate": "mono_full",
            "reference": "pressure_fixed_alpha",
            "scenario_set": "all22",
            **flat_stats(stats),
            "bonferroni_98_75_ci_low": simultaneous_low,
            "bonferroni_98_75_ci_high": simultaneous_high,
        }
        primary_rows.append(row)
        reproduction[unit] = {
            "point": stats["difference"],
            "ci95": [stats["ci95_low"], stats["ci95_high"]],
            "reported_point": float(old.mae_difference),
            "reported_ci95": [float(x) for x in old.ci95],
        }
    primary = holm_rows(pd.DataFrame(primary_rows), 4)
    primary["model_identity"] = primary.unit.map(lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")
    primary["inference_role"] = "primary_four_unit_holm_family"
    primary["direction"] = "negative_better"

    family_rows = []
    for unit in UNIT_KEYS:
        unit_rows = []
        for family, scenarios in FAMILIES.items():
            stats = paired_stats(difference_series(errors, unit, scenarios),
                                 b["block_days"], b["draws"], b["seed"])
            unit_rows.append({"unit": unit, "family": family, "scenario_count": len(scenarios),
                              **flat_stats(stats)})
        adjusted = holm_rows(pd.DataFrame(unit_rows), 4)
        family_rows.append(adjusted)
    family = pd.concat(family_rows, ignore_index=True)
    family["candidate"] = "mono_full"
    family["reference"] = "pressure_fixed_alpha"
    family["direction"] = "negative_better"
    family["model_identity"] = family.unit.map(lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")
    family["inference_role"] = "secondary_family_holm_within_unit"
    family["cross_unit_multiplicity_adjusted"] = False

    severe_rows = []
    for unit in UNIT_KEYS:
        for severity, scenarios in SEVERE.items():
            stats = paired_stats(difference_series(errors, unit, scenarios),
                                 b["block_days"], b["draws"], b["seed"])
            severe_rows.append({"unit": unit, "severity": severity,
                                "scenario_count": len(scenarios), **flat_stats(stats)})
    severe = pd.DataFrame(severe_rows)
    severe["candidate"] = "mono_full"
    severe["reference"] = "pressure_fixed_alpha"
    severe["direction"] = "negative_better"
    severe["post_hoc_selected"] = False
    severe["inference_role"] = "descriptive_design_fixed_no_holm"
    severe["model_identity"] = severe.unit.map(lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")

    country_rows = []
    for unit in UNIT_KEYS:
        for country in COUNTRIES:
            series = difference_series(errors, unit, ALL_SCENARIOS)[:, COUNTRIES.index(country)]
            stats = scalar_stats(series, b["block_days"], b["draws"], b["seed"])
            country_rows.append({"unit": unit, "country": country,
                                 "scenario_set": "all22", **stats})
    country_all = pd.DataFrame(country_rows)
    country_all["candidate"] = "mono_full"
    country_all["reference"] = "pressure_fixed_alpha"
    country_all["direction"] = "negative_better"
    country_all["inference_role"] = "exploratory_unadjusted"
    country_all["model_identity"] = country_all.unit.map(lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")
    country_all["interpretation"] = np.where(
        (country_all.ci95_low > 0) | (country_all.ci95_high < 0),
        np.where(country_all.difference < 0, "exploratory unadjusted improvement", "exploratory unadjusted worsening"),
        "insufficient evidence")

    scenario_equal_rows = []
    scenario_country_rows = []
    for unit in UNIT_KEYS:
        for family_name, scenarios in FAMILIES.items():
            for scenario in scenarios:
                stats = paired_stats(difference_series(errors, unit, [scenario]),
                                     b["block_days"], b["draws"], b["seed"])
                scenario_equal_rows.append({"unit": unit, "family": family_name,
                                            "scenario": scenario, **flat_stats(stats)})
                for country in COUNTRIES:
                    series = difference_series(errors, unit, [scenario])[:, COUNTRIES.index(country)]
                    cs = scalar_stats(series, b["block_days"], b["draws"], b["seed"])
                    scenario_country_rows.append({"unit": unit, "family": family_name,
                                                  "scenario": scenario, "country": country, **cs})
    scenario_equal = pd.DataFrame(scenario_equal_rows)
    scenario_equal["candidate"] = "mono_full"
    scenario_equal["reference"] = "pressure_fixed_alpha"
    scenario_equal["direction"] = "negative_better"
    scenario_country = pd.DataFrame(scenario_country_rows)
    scenario_country["candidate"] = "mono_full"
    scenario_country["reference"] = "pressure_fixed_alpha"
    scenario_country["direction"] = "negative_better"
    for frame in (scenario_equal, scenario_country):
        frame["inference_role"] = "exploratory_unadjusted"
        frame["model_identity"] = frame.unit.map(
            lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")
    scenario_equal["interpretation"] = np.where(
        (scenario_equal.ci95_low > 0) | (scenario_equal.ci95_high < 0),
        np.where(scenario_equal.difference < 0, "descriptive improvement", "descriptive worsening"),
        "insufficient evidence")
    scenario_country["interpretation"] = np.where(
        (scenario_country.ci95_low > 0) | (scenario_country.ci95_high < 0),
        np.where(scenario_country.difference < 0, "descriptive improvement", "descriptive worsening"),
        "insufficient evidence")

    observed_worst = []
    for unit in UNIT_KEYS:
        block = scenario_equal[scenario_equal.unit == unit]
        row = block.loc[block.difference.idxmax()].to_dict()
        row["selection"] = "post_hoc_observed_maximum_descriptive_only"
        row["inference_role"] = "descriptive_only_no_holm"
        row["post_hoc_selected"] = True
        for field in ["p_value_unadjusted", "ci95_low", "ci95_high", "interpretation",
                      "bootstrap_draws", "block_days", "bootstrap_seed"]:
            row.pop(field, None)
        observed_worst.append(row)
    observed_worst = pd.DataFrame(observed_worst)
    observed_worst["model_identity"] = observed_worst.unit.map(lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")

    primary.to_csv(output / "unit_primary_e4a.csv", index=False)
    family.to_csv(output / "family_by_unit_e4a.csv", index=False)
    severe.to_csv(output / "severe_family_e4a.csv", index=False)
    country_all.to_csv(output / "country_all22_e4a.csv", index=False)
    scenario_equal.to_csv(output / "scenario_equal_country_e4a.csv", index=False)
    scenario_country.to_csv(output / "country_scenario_e4a.csv", index=False)
    observed_worst.to_csv(output / "observed_worst_e4a.csv", index=False)
    metrics["model_identity"] = metrics.unit.map(
        lambda u: "replicated_base_strict" if u.startswith("msgnet__") else "external_secondary")
    metrics.to_csv(output / "method_mae_e4a.csv", index=False)

    identity_receipt = read_json(workspace / protocol["inputs"]["replicated_base_identity"]["path"])
    identity_ok = (
        identity_receipt.get("base_model_identity") == "replicated_base_strict"
        and identity_receipt.get("labels_read_after_scores") is True
        and abs(float(identity_receipt.get("external_natural_matches_base_max", float("inf")))) <= 1e-12
    )
    reproduction_ok = all(
        abs(item["point"] - item["reported_point"]) <= protocol["reproduction_checks"]["point_tolerance"]
        and max(abs(a - b) for a, b in zip(item["ci95"], item["reported_ci95"]))
            <= protocol["reproduction_checks"]["ci_tolerance"]
        for item in reproduction.values())
    counts_ok = (
        len(file_receipts) == 264
        and strategy_rows == 289872
        and len(errors) == 772992
        and raw.target_date.nunique() == 366
    )
    checks_passed = bool(identity_ok and reproduction_ok and counts_ok)
    if not checks_passed:
        raise AssertionError("E4a verification checks did not pass")
    verification = {
        "passed": checks_passed,
        "checks": {
            "protocol_frozen": True,
            "input_hashes": input_receipts,
            "method_files": len(file_receipts),
            "strategy_prediction_rows": strategy_rows,
            "prediction_value_evaluations": strategy_rows * len(METHODS),
            "seed_averaged_groups": len(errors) // len(METHODS),
            "seed_averaged_long_rows": len(errors),
            "units": UNIT_KEYS,
            "scenarios": len(ALL_SCENARIOS),
            "dates": int(raw.target_date.nunique()),
            "replicated_base_identity_ok": identity_ok,
            "reproduction_within_tolerance": reproduction_ok,
            "counts_ok": counts_ok,
            "mae_reproduction_max_abs": float(max(row["max_abs_difference"] for row in check_rows)),
            "prior_primary_reproduction": reproduction,
            "primary_holm": primary[["unit", "difference", "holm_adjusted_p",
                                     "interpretation"]].to_dict("records"),
        },
        "method_file_receipts": file_receipts,
    }
    write_json(output / "verification_e4a.json", verification)

    output_hashes = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "run_manifest.json":
            output_hashes[path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    run_manifest = {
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
        "important_limits": protocol["important_limits"],
        "model_identity": {"msgnet__natural": "replicated_base_strict", "msgnet__augmented": "replicated_base_strict", "timexer__natural": "external_secondary", "timexer__augmented": "external_secondary"},
    }
    write_json(output / "run_manifest.json", run_manifest)
    print(primary[["unit", "difference", "ci95_low", "ci95_high",
                   "p_value_unadjusted", "holm_adjusted_p", "interpretation"]].to_string(index=False))
    print(f"\nOutputs written to {output}")


if __name__ == "__main__":
    main()
