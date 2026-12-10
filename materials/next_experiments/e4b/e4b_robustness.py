#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_experiments" / "src"))
from e1_strong_baselines import COUNTRIES, holm_adjust, paired_stats
from e4a_pressure_decomposition import (ALL_SCENARIOS, UNIT_KEYS, build_errors,
                                        load_labels, load_raw_package,
                                        method_metrics, scenario_series)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main_panel(errors: pd.DataFrame, candidate: str, reference: str) -> np.ndarray:
    a = errors[errors.method == candidate].set_index(["country", "target_date"]).abs_error
    b = errors[errors.method == reference].set_index(["country", "target_date"]).abs_error
    matrix = (a - b).rename("difference").reset_index().pivot(
        index="target_date", columns="country", values="difference")
    matrix = matrix.reindex(columns=COUNTRIES).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete main panel {candidate}-{reference}")
    return matrix.to_numpy(float)


def main_robustness(errors: pd.DataFrame, labels: pd.DataFrame, protocol: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for candidate, reference in [("R", "L"), ("R", "latest"), ("R", "equal")]:
        matrix = main_panel(errors, candidate, reference)
        for block in protocol["main_robustness"]["block_days"]:
            stats = paired_stats(matrix, block, 2000, 20261105)
            rows.append({"candidate": candidate, "reference": reference, "block_days": block,
                         "primary_block": block == 14, **{k: stats[k] for k in
                         ["difference", "ci95_low", "ci95_high", "p_value_unadjusted"]}})
    sensitivity = pd.DataFrame(rows)
    label_map = labels.set_index(["country", "target_date"]).y
    errors = errors.merge(label_map.rename("y"), left_on=["country", "target_date"],
                          right_index=True, how="left", validate="many_to_one")
    if errors.y.isna().any():
        raise ValueError("missing labels for robustness groups")
    group_rows = []
    for country in COUNTRIES:
        block = errors[errors.country == country].copy()
        country_mae = block.groupby("method", as_index=False).abs_error.mean().set_index("method").abs_error
        for method in ["R", "L", "C", "latest", "weekly", "equal"]:
            group_rows.append({"section": "country_mase", "country": country, "group": method,
                               "metric": "mase_vs_weekly", "value": float(country_mae[method] / country_mae["weekly"]),
                               "n_dates": int(block.target_date.nunique()), "exploratory": True})
        improvement = country_mae["L"] - country_mae["R"]
        group_rows.append({"section": "country_contribution", "country": country, "group": "R-L",
                           "metric": "absolute_improvement", "value": float(improvement),
                           "n_dates": int(block.target_date.nunique()), "exploratory": True})
        threshold = float(labels[labels.country == country].y.quantile(.9))
        groups = {
            "DJF": block.target_date.dt.month.isin([12, 1, 2]),
            "MAM": block.target_date.dt.month.isin([3, 4, 5]),
            "JJA": block.target_date.dt.month.isin([6, 7, 8]),
            "SON": block.target_date.dt.month.isin([9, 10, 11]),
            "weekend": block.target_date.dt.dayofweek >= 5,
            "weekday": block.target_date.dt.dayofweek < 5,
            "high_carbon_top_decile": block.y >= threshold,
            "other_days": block.y < threshold,
        }
        for name, mask in groups.items():
            part = block[mask]
            if part.empty:
                continue
            r_mae = float(part[part.method == "R"].abs_error.mean())
            l_mae = float(part[part.method == "L"].abs_error.mean())
            group_rows.append({"section": "subgroup", "country": country, "group": name,
                               "metric": "R-L", "value": r_mae - l_mae,
                               "n_dates": int(part.target_date.nunique()), "exploratory": True})
    contributions = [x for x in group_rows if x["section"] == "country_contribution"]
    total = sum(x["value"] for x in contributions)
    for row in contributions:
        group_rows.append({"section": "country_contribution", "country": row["country"], "group": "R-L",
                           "metric": "share_of_point_improvement", "value": row["value"] / total,
                           "n_dates": row["n_dates"], "exploratory": True})
    return sensitivity, pd.DataFrame(group_rows)


def pressure_robustness(errors: pd.DataFrame, protocol: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    absolute = method_metrics(errors)
    rows = []
    for unit in protocol["pressure_robustness"]["units"]:
        unit_rows = []
        for candidate, reference in protocol["pressure_robustness"]["contrasts"]:
            a = scenario_series(errors[errors.method == candidate], unit, ALL_SCENARIOS)
            b = scenario_series(errors[errors.method == reference], unit, ALL_SCENARIOS)
            stats = paired_stats(a - b, 14, 2000, 20261105)
            unit_rows.append({"unit": unit, "candidate": candidate, "reference": reference,
                              **{k: stats[k] for k in ["difference", "ci95_low", "ci95_high",
                                                       "p_value_unadjusted"]}})
        p = holm_adjust([x["p_value_unadjusted"] for x in unit_rows])
        for row, hp in zip(unit_rows, p):
            row["holm_adjusted_p"] = hp
            row["family_size"] = len(unit_rows)
            rows.append(row)
    return absolute, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    main_in = protocol["main_inputs"]
    pressure_in = protocol["pressure_inputs"]
    input_files = [Path(main_in["errors"]), Path(main_in["labels"]), Path(pressure_in["tar"]),
                   Path(pressure_in["reference_method_mae"]), Path(pressure_in["reference_unit_primary"])]
    for path in input_files:
        if not path.exists():
            raise FileNotFoundError(path)
    input_hashes = {str(p): sha(p) for p in input_files}
    if input_hashes != protocol.get("expected_hashes", {}):
        raise AssertionError("E4b total input hashes differ from frozen protocol")
    (args.output / "input_hashes.json").write_text(
        json.dumps(input_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Validate the complete raw archive and persist every member receipt before scoring.
    raw, receipts = load_raw_package(Path(pressure_in["tar"]))
    (args.output / "raw_member_hashes.json").write_text(
        json.dumps(receipts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    labels = load_labels(Path(main_in["labels"]))
    errors = pd.read_csv(main_in["errors"], parse_dates=["target_date"])
    if len(errors) != 7686 or errors.duplicated(["country", "target_date", "method"]).any():
        raise ValueError("invalid main errors grid")
    sensitivity, groups = main_robustness(errors, load_labels(Path(main_in["labels"])), protocol)
    merged_count, pressure_errors = build_errors(raw, labels)
    absolute, contrasts = pressure_robustness(pressure_errors, protocol)
    reference = pd.read_csv(pressure_in["reference_method_mae"])
    merged = absolute.merge(reference, on=["unit", "backbone", "training_mode", "method", "country"],
                            suffixes=("_new", "_old"), validate="one_to_one")
    if len(merged) != len(reference):
        raise AssertionError("method metric grid changed")
    max_mae_error = float((merged.mae_new - merged.mae_old).abs().max())
    old_primary = pd.read_csv(pressure_in["reference_unit_primary"])
    primary_checks = []
    for old in old_primary.itertuples(index=False):
        new = contrasts[(contrasts.unit == old.unit) &
                        (contrasts.candidate == "mono_full") &
                        (contrasts.reference == "pressure_fixed_alpha")].iloc[0]
        primary_checks.append({"unit": old.unit,
                               "difference_error": abs(new.difference - old.difference),
                               "ci95_low_error": abs(new.ci95_low - old.ci95_low),
                               "ci95_high_error": abs(new.ci95_high - old.ci95_high)})
    checks = {"method_mae_reproduced": max_mae_error < 1e-9,
              "pressure_primary_reproduced": all(c["difference_error"] < 1e-9 and
                                               c["ci95_low_error"] < 1e-5 and c["ci95_high_error"] < 1e-5
                                               for c in primary_checks),
              "strategy_rows": merged_count == 289872,
              "raw_file_count": len(receipts) == 264}
    verification = {"passed": all(checks.values()), "checks": checks,
                    "primary_checks": primary_checks,
                    "input_hashes": input_hashes,
                    "raw_member_hashes_file": "raw_member_hashes.json",
                    "raw_member_hashes_sha256": sha(args.output / "raw_member_hashes.json"),
                    "raw_member_count": len(receipts),
                    "script_sha256": sha(Path(__file__).resolve()),
                    "protocol_sha256": sha(args.protocol),
                    "evidence_role": protocol["evidence_role"]}
    if not verification["passed"]:
        raise AssertionError(verification)
    sensitivity.to_csv(args.output / "main_block_sensitivity.csv", index=False)
    groups.to_csv(args.output / "main_group_metrics.csv", index=False)
    absolute.to_csv(args.output / "pressure_absolute_mae.csv", index=False)
    contrasts.to_csv(args.output / "pressure_contrasts.csv", index=False)
    (args.output / "verification_e4b.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    outputs = {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    result_manifest = {"status": "complete", "protocol_sha256": verification["protocol_sha256"],
                       "script_sha256": verification["script_sha256"],
                       "verification_sha256": sha(args.output / "verification_e4b.json"),
                       "evidence_role": protocol["evidence_role"], "output_hashes": outputs}
    (args.output / "result_manifest.json").write_text(
        json.dumps(result_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    run_manifest = {"protocol_sha256": verification["protocol_sha256"],
                    "script_sha256": verification["script_sha256"],
                    "result_manifest_sha256": sha(args.output / "result_manifest.json"),
                    "output_hashes": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    (args.output / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(sensitivity.to_string(index=False))
    print(contrasts.groupby("unit").head(1).to_string(index=False))


if __name__ == "__main__":
    main()
