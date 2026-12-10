#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_experiments" / "src"))
from e1_strong_baselines import circular_indices


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_labels(path: Path, countries: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["target_date"] = pd.to_datetime(frame.Timestamp, format="%Y/%m/%d", errors="raise")
    out = frame[frame.ISO.isin(countries)][["ISO", "target_date", "Value"]].rename(
        columns={"ISO": "country", "Value": "y"})
    out["y"] = pd.to_numeric(out.y, errors="raise")
    return out


def build_daily(data: pd.DataFrame, candidate: str, reference: str, countries: list[str]) -> np.ndarray:
    methods = {"L": "pred_L", "R_cross": "pred_R_cross",
               "R_LL_common": "pred_R_LL_common", "R_LL_policy": "pred_R_LL_policy"}
    pieces = []
    for method in (candidate, reference):
        item = data[["country", "target_date", "seed"]].copy()
        item["method"] = method
        item["abs_error"] = np.abs(data[methods[method]].to_numpy(float) - data.y.to_numpy(float))
        pieces.append(item)
    errors = pd.concat(pieces, ignore_index=True)
    errors = errors.groupby(["country", "target_date", "method"], as_index=False).abs_error.mean()
    a = errors[errors.method == candidate].set_index(["country", "target_date"]).abs_error
    b = errors[errors.method == reference].set_index(["country", "target_date"]).abs_error
    matrix = (a - b).rename("difference").reset_index().pivot(
        index="target_date", columns="country", values="difference")
    matrix = matrix.reindex(columns=countries).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete panel {candidate}-{reference}")
    return matrix.to_numpy(float)


def tost(daily: np.ndarray, margin: float, block: int, draws: int, seed: int) -> dict:
    daily = np.asarray(daily, float)
    idx = circular_indices(len(daily), draws, block, seed)
    boot = daily[idx].mean(axis=1)
    ci95 = np.quantile(boot, [0.025, 0.975])
    ci90 = np.quantile(boot, [0.05, 0.95])
    p_lower = float((1 + np.sum(boot <= -margin)) / (draws + 1))
    p_upper = float((1 + np.sum(boot >= margin)) / (draws + 1))
    p = max(p_lower, p_upper)
    equivalent = bool(ci90[0] > -margin and ci90[1] < margin and p <= 0.05)
    return {"margin": margin, "difference": float(daily.mean()),
            "ci95_low": float(ci95[0]), "ci95_high": float(ci95[1]),
            "ci90_low": float(ci90[0]), "ci90_high": float(ci90[1]),
            "p_lower": p_lower, "p_upper": p_upper, "tost_p": p,
            "equivalent": equivalent,
            "decision": "equivalent_within_margin" if equivalent else "equivalence_not_established"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    spec = protocol["data"]
    countries = spec["countries"]
    seeds = spec["seeds"]
    alpha_c, alpha_ll = spec["alpha_C"], spec["alpha_LL"]
    frozen_path = Path(spec["frozen_per_seed"])
    input_files = [frozen_path, Path(spec["labels"]), Path(spec["reference_e2a_results"]),
                   Path(spec["alpha_selection_file"])]
    for country in countries:
        for seed in seeds:
            input_files.append(Path(spec["masked_l2_final_root"]) /
                               f"msgnet__{country}__L2__s{seed}" / "predictions.csv")
    for path in input_files:
        if not path.exists():
            raise FileNotFoundError(path)
    input_hashes = {str(p): sha(p) for p in sorted(set(input_files), key=str)}
    expected = protocol.get("expected_hashes", {})
    if input_hashes != expected:
        raise AssertionError("E2b input hashes differ from frozen protocol")
    (args.output / "input_hashes.json").write_text(
        json.dumps(input_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    alpha_selection = json.loads(Path(spec["alpha_selection_file"]).read_text(encoding="utf-8"))
    if alpha_selection.get("alpha_C") != alpha_c or alpha_selection.get("alpha_LL") != alpha_ll:
        raise AssertionError("alpha dictionaries differ from frozen E2a selection")
    pred = pd.read_csv(frozen_path, parse_dates=["target_date"])
    if len(pred) != 3294 or pred.duplicated(["country", "target_date", "seed"]).any():
        raise ValueError("invalid frozen per-seed prediction grid")
    parts = []
    for country in countries:
        for seed in seeds:
            path = Path(spec["masked_l2_final_root"]) / f"msgnet__{country}__L2__s{seed}" / "predictions.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path, parse_dates=["target_date"])
            if len(frame) != 366 or frame.y_pred.isna().any() or frame.target_date.duplicated().any():
                raise ValueError(f"invalid L2 task {country}/{seed}")
            frame["country"], frame["seed"] = country, seed
            parts.append(frame[["country", "target_date", "seed", "y_pred"]])
    l2 = pd.concat(parts, ignore_index=True)
    if len(l2) != 3294 or l2.duplicated(["country", "target_date", "seed"]).any():
        raise ValueError("invalid L2 merge grid")
    data = pred.merge(l2, on=["country", "target_date", "seed"], validate="one_to_one")
    if len(data) != 3294:
        raise ValueError(f"inner merge lost rows: {len(data)}")
    if not (data.groupby(["country", "target_date"]).seed.nunique() == 3).all():
        raise ValueError("country/date does not contain exactly three seeds after merge")
    labels = load_labels(Path(spec["labels"]), countries)
    data = data.merge(labels, on=["country", "target_date"], how="left", validate="many_to_one")
    if data.y.isna().any():
        raise ValueError("missing 2024 label")
    data["alpha_c"] = data.country.map(alpha_c)
    data["alpha_ll"] = data.country.map(alpha_ll)
    data["pred_R_cross"] = data.pred_L + data.alpha_c * (data.pred_C - data.pred_L)
    data["pred_R_LL_common"] = data.pred_L + data.alpha_c * (data.y_pred - data.pred_L)
    data["pred_R_LL_policy"] = data.pred_L + data.alpha_ll * (data.y_pred - data.pred_L)
    if not np.isfinite(data[["pred_R_cross", "pred_R_LL_common", "pred_R_LL_policy"]].to_numpy()).all():
        raise ValueError("nonfinite reconstructed prediction")
    max_r_delta = float(np.max(np.abs(data.pred_R_cross - data.pred_R)))
    if max_r_delta > 1e-10:
        raise AssertionError(f"R_cross does not reproduce frozen R: {max_r_delta}")
    boot = protocol["inference"]
    block, draws, seed = 14, int(boot["bootstrap"].split("B=")[1].split(",")[0]), int(boot["bootstrap"].split("seed=")[1])
    margins = [float(protocol["equivalence_margins"]["primary_kg_co2_per_mwh"]),
               float(protocol["equivalence_margins"]["sensitivity_kg_co2_per_mwh"])]
    rows, daily_rows = [], []
    for candidate, reference, role in [("R_cross", "R_LL_common", "primary_common_alpha"),
                                        ("R_cross", "R_LL_policy", "secondary_policy_alpha")]:
        matrix = build_daily(data, candidate, reference, countries)
        daily = matrix.mean(axis=1)
        dates = sorted(data.target_date.unique())
        for i, date in enumerate(dates):
            daily_rows.append({"target_date": str(date)[:10], "role": role,
                               **{c: float(matrix[i, j]) for j, c in enumerate(countries)},
                               "equal_country_difference": float(daily[i])})
        for margin in margins:
            result = tost(daily, margin, block, draws, seed)
            rows.append({"candidate": candidate, "reference": reference, "role": role,
                         "primary_margin": margin == margins[0], **result,
                         "block_days": block, "bootstrap_draws": draws, "bootstrap_seed": seed})
    results = pd.DataFrame(rows)
    daily_frame = pd.DataFrame(daily_rows)
    reference = pd.read_csv(spec["reference_e2a_results"])
    checks = []
    for role in ["primary_common_alpha", "secondary_policy_alpha"]:
        old = reference[reference.role == role].iloc[0]
        new = results[(results.role == role) & (results.margin == margins[0])].iloc[0]
        checks.append({"role": role,
                       "point_error": abs(new.difference - old.difference),
                       "ci95_low_error": abs(new.ci95_low - old.ci95_low),
                       "ci95_high_error": abs(new.ci95_high - old.ci95_high)})
    verification = {
        "passed": all(c["point_error"] < 1e-9 and c["ci95_low_error"] < 1e-5 and c["ci95_high_error"] < 1e-5
                      for c in checks),
        "reproduction_checks": checks,
        "max_abs_R_cross_vs_frozen_R": max_r_delta,
        "tost_definition": "p_lower=P(bootstrap mean<=-delta), p_upper=P(bootstrap mean>=delta), p=max; 90% equivalence interval",
        "primary_margin": margins[0], "sensitivity_margin": margins[1],
        "evidence_role": protocol["evidence_role"],
        "input_hashes": input_hashes,
        "script_sha256": sha(Path(__file__).resolve()),
        "protocol_sha256": sha(args.protocol),
    }
    if not verification["passed"]:
        raise AssertionError(f"E2b reproduction failed: {checks}")
    results.to_csv(args.output / "e2b_tost_results.csv", index=False)
    daily_frame.to_csv(args.output / "e2b_daily_contrasts.csv", index=False)
    (args.output / "verification_e2b.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result_manifest = {"status": "complete", "protocol_sha256": verification["protocol_sha256"],
                       "script_sha256": verification["script_sha256"],
                       "verification_sha256": sha(args.output / "verification_e2b.json"),
                       "primary_margin": margins[0], "sensitivity_margin": margins[1],
                       "evidence_role": protocol["evidence_role"],
                       "outputs": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    (args.output / "result_manifest.json").write_text(
        json.dumps(result_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    run_manifest = {"protocol_sha256": verification["protocol_sha256"],
                    "script_sha256": verification["script_sha256"],
                    "result_manifest_sha256": sha(args.output / "result_manifest.json"),
                    "output_hashes": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    (args.output / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
