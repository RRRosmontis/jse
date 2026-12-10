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
DOSES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
B = 9999
RANK = int(math.ceil((B + 1) * 0.95))
SEEDS = {"primary": 20261125, "secondary": 20261126}
CHUNK = 128
TOL = 1e-10
EXPECTED_RECEIPT = "7e006fe028dd43b361d87c81b3666419be0df74c4493075fbbd4a78210c84644"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def max_abs(a, b) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        return math.inf
    if x.size == 0:
        return 0.0
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        return math.inf
    valid = ~np.isnan(x)
    return float(np.max(np.abs(x[valid] - y[valid]))) if np.any(valid) else 0.0


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def hac_diagnostic(X: np.ndarray, lag: int = 14):
    
    n = len(X)
    mean = X.mean(axis=0)
    centered = X - mean
    gamma0 = np.sum(centered * centered, axis=0) / n
    lrv = gamma0.copy()
    for k in range(1, lag + 1):
        gamma_k = np.sum(centered[:-k] * centered[k:], axis=0) / n
        lrv += 2.0 * (1.0 - k / (lag + 1.0)) * gamma_k
    degenerate = (~np.isfinite(gamma0)) | (~np.isfinite(lrv)) | (gamma0 <= 1e-12) | (lrv <= 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        ac1 = (np.sum(centered[:-1] * centered[1:], axis=0) / n) / gamma0
        ratio = lrv / gamma0
    valid = ~degenerate[:, 1:]
    ac_values = np.abs(ac1[:, 1:][valid])
    ratio_values = ratio[:, 1:][valid]
    diagnostics = {
        "median_abs_lag1_autocorrelation": float(np.median(ac_values)),
        "median_lrv_gamma0_ratio": float(np.median(ratio_values)),
        "nondegenerate_coordinates": int(valid.sum()),
        "share_lrv_gamma0_ratio_gt4": float(np.mean(ratio_values > 4.0)),
    }
    return mean, gamma0, lrv, degenerate, diagnostics


def raw_cmb(X: np.ndarray, ell: int, seed: int):
    
    n = len(X)
    mean = X.mean(axis=0)
    positive_mean = mean[:, 1:]
    block_count = int(math.ceil(n / ell))
    rng = np.random.default_rng(seed)
    m_s_parts = []
    m_h_parts = []
    for start in range(0, B, CHUNK):
        size = min(CHUNK, B - start)
        starts = rng.integers(0, n, size=(size, block_count))
        indices = (starts[:, :, None] + np.arange(ell)[None, None, :]) % n
        indices = indices.reshape(size, -1)[:, :n]
        bootstrap_mean = X[indices].mean(axis=1)[:, :, 1:]
        m_s_parts.append(np.max(positive_mean[None, :, :] - bootstrap_mean, axis=(1, 2)))
        m_h_parts.append(np.max(bootstrap_mean - positive_mean[None, :, :], axis=(1, 2)))
    m_s = np.concatenate(m_s_parts)
    m_h = np.concatenate(m_h_parts)
    q_safe = float(np.sort(m_s)[RANK - 1])
    q_harm = float(np.sort(m_h)[RANK - 1])
    U = np.zeros_like(mean)
    L = np.zeros_like(mean)
    U[:, 1:] = positive_mean + q_safe
    L[:, 1:] = positive_mean - q_harm
    return {"mean": mean, "q_safe": q_safe, "q_harm": q_harm, "U": U, "L": L, "M_S": m_s, "M_H": m_h}


def layer_decisions(
    X: np.ndarray,
    row_count: np.ndarray,
    active_weight_daily: np.ndarray,
    U: np.ndarray,
    L: np.ndarray,
    degenerate: np.ndarray,
):
    n = len(X)
    complete_days = (n // 14) * 14
    occupied_rows = row_count.sum(axis=0)
    occupied_blocks = (row_count[:complete_days].reshape(-1, 14, 12).max(axis=1) > 0).sum(axis=0)
    active_weight = active_weight_daily.mean(axis=0)
    doses = np.zeros(12)
    reasons = []
    states = []
    qualified = []
    safe_prefixes = []
    harm_suffixes = []
    for h in range(12):
        support = bool(occupied_rows[h] >= 100 and occupied_blocks[h] >= 5)
        qualified.append(support)
        safe = []
        if support:
            for j in range(1, 5):
                if degenerate[h, j] or U[h, j] > 0.0:
                    break
                safe.append(float(DOSES[j]))
        harm = []
        if support:
            for j in range(4, 0, -1):
                if degenerate[h, j] or L[h, j] <= 0.0:
                    break
                harm.append(float(DOSES[j]))
        doses[h] = max(safe) if safe else 0.0
        safe_prefixes.append(safe)
        harm_suffixes.append(harm)
        reasons.append("insufficient_evidence" if support and not safe and not harm else ("insufficient_support" if not support else "complete"))
        states.append("insufficient" if support and not safe and not harm else ("insufficient_support" if not support else "complete"))
    active_coverage = float(np.sum(active_weight * doses))
    by_country = {country: float(np.sum(active_weight[i * 4:(i + 1) * 4] * doses[i * 4:(i + 1) * 4])) for i, country in enumerate(COUNTRIES)}
    signature = [[float(doses[h]), reasons[h]] for h in range(12)]
    return {
        "doses": doses,
        "reasons": reasons,
        "states": states,
        "qualified": qualified,
        "safe_prefixes": safe_prefixes,
        "harm_suffixes": harm_suffixes,
        "occupied_rows": occupied_rows,
        "occupied_blocks": occupied_blocks,
        "active_weight": active_weight,
        "active_coverage": active_coverage,
        "active_by_country": by_country,
        "countries_with_nonzero_active": int(sum(value != 0.0 for value in by_country.values())),
        "signature": signature,
        "any_safe": bool(np.any(doses > 0.0)),
        "unit_local": bool(np.all(doses == 0.0)),
    }


def stability(primary, secondary, primary_decisions, secondary_decisions):
    safe_difference = abs(primary["q_safe"] - secondary["q_safe"]) / abs(primary["q_safe"])
    harm_difference = abs(primary["q_harm"] - secondary["q_harm"]) / abs(primary["q_harm"])
    decisions_match = primary_decisions["signature"] == secondary_decisions["signature"]
    stable = bool(decisions_match and safe_difference <= 0.02 and harm_difference <= 0.02)
    return {
        "decisions_match": bool(decisions_match),
        "primary_signature": primary_decisions["signature"],
        "secondary_signature": secondary_decisions["signature"],
        "q_harm_relative_difference": float(harm_difference),
        "q_safe_relative_difference": float(safe_difference),
        "stable": stable,
        "tolerance": 0.02,
    }


def unit_state(stability_result, decisions):
    if not stability_result["stable"]:
        return "numerically_unstable", "numerically_unstable", True
    return ("complete" if not decisions["any_safe"] else "complete"), None, bool(decisions["unit_local"])


def main():
    parser = argparse.ArgumentParser()
    default_root = Path("/data/public/AgentX/paper-xb/研究实施/rq1_deep_models/runs/cdr_fusion_20261122")
    parser.add_argument("--run-root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == run_root or run_root in output_dir.parents:
        raise ValueError("Independent output must be outside the main run root")
    output_dir.mkdir(parents=True, exist_ok=False)
    cmb_root = run_root / "cmb_development"
    gate_path = cmb_root / "calibration_gate.json"
    gate = load_json(gate_path)
    hashes = {"cmb_development/calibration_gate.json": sha256(gate_path)}
    unit_reports = {}
    recomputed_cells = []
    sensitivity_rows = []

    for unit in UNITS:
        unit_dir = cmb_root / unit
        summary = load_json(unit_dir / "calibration_summary.json")
        certificate = load_json(unit_dir / "certificate_2023.json")
        same_certificate = load_json(unit_dir / "certificate_2023_same350.json")
        cells = pd.read_csv(unit_dir / "cmb_cells_2023.csv")
        for name in ["calibration_summary.json", "certificate_2023.json", "certificate_2023_same350.json", "cmb_cells_2023.csv", "daily_2023.npz", "signed_max_2023.npz"]:
            hashes[f"cmb_development/{unit}/{name}"] = sha256(unit_dir / name)
        with np.load(unit_dir / "daily_2023.npz", allow_pickle=False) as data:
            dates = data["dates"].copy()
            X = data["X"].copy()
            R = data["R"].copy()
            row_count = data["row_count"].copy()
            active_weight_daily = data["active_weight"].copy()
        with np.load(unit_dir / "signed_max_2023.npz", allow_pickle=False) as data:
            saved_replicates = {name: data[name].copy() for name in data.files}

        checks = {
            "daily_file_hash": summary["daily_receipt"]["sha256"] == hashes[f"cmb_development/{unit}/daily_2023.npz"],
            "signed_max_file_hash": summary["signed_max_sha256"] == hashes[f"cmb_development/{unit}/signed_max_2023.npz"],
            "certificate_hash": summary["certificate_sha256"] == hashes[f"cmb_development/{unit}/certificate_2023.json"],
            "array_hashes": all(array_sha256(array) == summary["daily_receipt"][f"{name}_sha256"] for name, array in [("X", X), ("R", R), ("row_count", row_count), ("active_weight", active_weight_daily)]),
            "daily_axes": X.shape == (363, 12, 5) and R.shape == (363, 12, 5) and row_count.shape == (363, 12) and active_weight_daily.shape == (363, 12),
            "finite_and_contiguous_dates": bool(np.isfinite(X).all() and np.isfinite(R).all() and dates[0] == "2023-01-01" and dates[-1] == "2023-12-29" and np.all(np.diff(dates.astype("datetime64[D]").astype(int)) == 1)),
            "row_weight": summary["daily_receipt"]["row_weight"] == 1.0 / 198.0,
            "fixed_protocol": certificate["B"] == B and certificate["ell"] == 14 and certificate["seed"] == SEEDS["primary"] and certificate["rank"] == RANK and certificate["max_coordinates"] == 48,
            "asymptotic_flags": certificate["asymptotic"] and not certificate["finite_sample"] and not certificate["distribution_free"] and not certificate["anytime"],
        }

        mean, gamma0, lrv, degenerate, dependence = hac_diagnostic(X, 14)
        primary = raw_cmb(X, 14, SEEDS["primary"])
        secondary = raw_cmb(X, 14, SEEDS["secondary"])
        primary_decisions = layer_decisions(X, row_count, active_weight_daily, primary["U"], primary["L"], degenerate)
        secondary_decisions = layer_decisions(X, row_count, active_weight_daily, secondary["U"], secondary["L"], degenerate)
        stable = stability(primary, secondary, primary_decisions, secondary_decisions)
        state, reason_code, unit_local = unit_state(stable, primary_decisions)
        final_decisions = primary_decisions.copy()
        if not stable["stable"]:
            final_decisions.update({
                "doses": np.zeros(12),
                "reasons": ["numerically_unstable"] * 12,
                "states": ["no_decision"] * 12,
                "safe_prefixes": [[] for _ in LAYERS],
                "harm_suffixes": [[] for _ in LAYERS],
                "active_weight": np.zeros(12),
                "active_coverage": 0.0,
                "active_by_country": {country: 0.0 for country in COUNTRIES},
                "countries_with_nonzero_active": 0,
                "any_safe": False,
                "unit_local": True,
            })
        if stable["stable"]:
            layer_support_check = all(
                int(primary_decisions["occupied_rows"][h]) == certificate["layers"][layer]["occupied_rows"]
                and int(primary_decisions["occupied_blocks"][h]) == certificate["layers"][layer]["occupied_blocks"]
                and abs(primary_decisions["active_weight"][h] - certificate["layers"][layer]["active_weight"]) <= TOL
                and primary_decisions["qualified"][h] == certificate["layers"][layer]["qualified_support"]
                and primary_decisions["safe_prefixes"][h] == certificate["layers"][layer]["safe_prefix"]
                and primary_decisions["harm_suffixes"][h] == certificate["layers"][layer]["harm_suffix"]
                for h, layer in enumerate(LAYERS)
            )
            expected_layer_reasons = {"insufficient_evidence"}
        else:
            layer_support_check = all(
                "occupied_rows" not in certificate["layers"][layer]
                and "occupied_blocks" not in certificate["layers"][layer]
                and "active_weight" not in certificate["layers"][layer]
                and certificate["layers"][layer]["certified_dose"] == 0.0
                and certificate["layers"][layer]["state"] == "no_decision"
                and certificate["layers"][layer]["safe_prefix"] == []
                and certificate["layers"][layer]["harm_suffix"] == []
                for layer in LAYERS
            )
            expected_layer_reasons = {"numerically_unstable"}

        errors = {
            "mean": max_abs(mean, certificate["mean"]),
            "gamma0": max_abs(gamma0, certificate["hac"]["gamma0"]),
            "lrv": max_abs(lrv, certificate["hac"]["lrv"]),
            "U": max_abs(primary["U"], certificate["U"]),
            "L": max_abs(primary["L"], certificate["L"]),
            "q_safe": abs(primary["q_safe"] - certificate["q_safe"]),
            "q_harm": abs(primary["q_harm"] - certificate["q_harm"]),
            "M_S_primary": max_abs(primary["M_S"], saved_replicates["M_S_primary"]),
            "M_H_primary": max_abs(primary["M_H"], saved_replicates["M_H_primary"]),
            "M_S_secondary": max_abs(secondary["M_S"], saved_replicates["M_S_secondary"]),
            "M_H_secondary": max_abs(secondary["M_H"], saved_replicates["M_H_secondary"]),
        }
        dependence_errors = {key: abs(dependence[key] - summary["dependence"][key]) for key in dependence}
        checks.update({
            "daily_mean_hac_U_L_q": max(errors.values()) <= TOL,
            "degenerate_flags": bool(np.array_equal(degenerate, np.asarray(certificate["hac"]["degenerate"], dtype=bool))),
            "dependence_diagnostics": max(dependence_errors.values()) <= TOL and summary["dependence"]["nondegenerate_coordinates"] == 48,
            "dual_seed_stability_fields": stable == certificate["numerical_stability"] and certificate["numerically_stable"] == stable["stable"] and summary["numerically_stable"] == stable["stable"],
            "all_12_layers_zero": bool(np.all(primary_decisions["doses"] == 0.0) and np.all(secondary_decisions["doses"] == 0.0) and np.all(final_decisions["doses"] == 0.0)),
            "layer_reasons": final_decisions["reasons"] == [certificate["layers"][layer]["reason_code"] for layer in LAYERS] and set(final_decisions["reasons"]) == expected_layer_reasons,
            "layer_support_and_weights": layer_support_check,
            "top_state_reason": certificate["state"] == state and certificate["reason_code"] == reason_code,
            "no_2024_labels_flags": not summary["test_2024_labels_read"] and not summary["new_period_labels_read"],
        })
        checks["active_and_unit_state"] = bool(
            final_decisions["active_coverage"] == certificate["active_coverage"] == summary["active_coverage"] == 0.0
            and final_decisions["active_by_country"] == summary["active_by_country"]
            and final_decisions["countries_with_nonzero_active"] == summary["countries_with_nonzero_active"] == 0
            and certificate["any_safe"] is False and unit_local and certificate["unit_local"]
        )

        # Cell-level comparison, including stability fallback and support fields.
        new_rows = []
        for h, layer in enumerate(LAYERS):
            for j, dose in enumerate(DOSES):
                new_rows.append({
                    "unit": unit, "layer": layer, "dose": float(dose), "mean": mean[h, j], "gamma0": gamma0[h, j], "lrv": lrv[h, j],
                    "degenerate": bool(degenerate[h, j]), "ucb": primary["U"][h, j], "lcb": primary["L"][h, j],
                    "certified_dose": final_decisions["doses"][h], "reason_code": final_decisions["reasons"][h],
                    "occupied_rows": int(primary_decisions["occupied_rows"][h]) if stable["stable"] else np.nan,
                    "occupied_blocks": int(primary_decisions["occupied_blocks"][h]) if stable["stable"] else np.nan,
                    "active_weight": final_decisions["active_weight"][h],
                })
        new_cells = pd.DataFrame(new_rows)
        recomputed_cells.extend(new_rows)
        comparison = new_cells.merge(cells, on=["layer", "dose"], suffixes=("_new", "_ref"), validate="one_to_one")
        cell_errors = {field: max_abs(comparison[f"{field}_new"], comparison[f"{field}_ref"]) for field in ["mean", "gamma0", "lrv", "ucb", "lcb", "certified_dose", "occupied_rows", "occupied_blocks", "active_weight"]}
        checks["cell_values"] = len(comparison) == 60 and max(cell_errors.values()) <= TOL
        checks["cell_categories"] = bool(
            np.all(comparison["degenerate_new"].astype(bool) == comparison["degenerate_ref"].astype(bool))
            and np.all(comparison["reason_code_new"] == comparison["reason_code_ref"])
        )

        # Exact same-350 audit with both frozen seeds.
        X350 = X[:350]
        mean350, gamma0350, lrv350, degenerate350, _ = hac_diagnostic(X350, 14)
        primary350 = raw_cmb(X350, 14, SEEDS["primary"])
        secondary350 = raw_cmb(X350, 14, SEEDS["secondary"])
        decisions350 = layer_decisions(X350, row_count[:350], active_weight_daily[:350], primary350["U"], primary350["L"], degenerate350)
        secondary_decisions350 = layer_decisions(X350, row_count[:350], active_weight_daily[:350], secondary350["U"], secondary350["L"], degenerate350)
        stable350 = stability(primary350, secondary350, decisions350, secondary_decisions350)
        state350, reason350, unit_local350 = unit_state(stable350, decisions350)
        same_errors = {
            "mean": max_abs(mean350, same_certificate["mean"]),
            "gamma0": max_abs(gamma0350, same_certificate["hac"]["gamma0"]),
            "lrv": max_abs(lrv350, same_certificate["hac"]["lrv"]),
            "U": max_abs(primary350["U"], same_certificate["U"]),
            "L": max_abs(primary350["L"], same_certificate["L"]),
            "q_safe": abs(primary350["q_safe"] - same_certificate["q_safe"]),
            "q_harm": abs(primary350["q_harm"] - same_certificate["q_harm"]),
        }
        full_signature = (state, reason_code, stable["primary_signature"])
        full_signature350 = (state350, reason350, stable350["primary_signature"])
        same_signature_match = full_signature == full_signature350
        checks.update({
            "same350_values": max(same_errors.values()) <= TOL,
            "same350_stability": stable350 == same_certificate["numerical_stability"] and same_certificate["numerically_stable"] == stable350["stable"],
            "same350_zero_active": bool(np.all(decisions350["doses"] == 0.0) and decisions350["active_coverage"] == summary["same350_active_coverage"] == 0.0),
            "same350_state_reason": same_certificate["state"] == state350 and same_certificate["reason_code"] == reason350 and unit_local350,
            "same350_signature": same_signature_match == summary["same350_signature_match"],
            "same350_tail": summary["same350_tail_excluded"] == dates[350:].tolist(),
        })

        # Frozen ell=7/28 sensitivity branches, primary seed only as recorded in gate.
        sensitivity_errors = {}
        for ell in [7, 28]:
            result = raw_cmb(X, ell, SEEDS["primary"])
            decisions = layer_decisions(X, row_count, active_weight_daily, result["U"], result["L"], degenerate)
            recorded = summary["sensitivities"][str(ell)]
            sensitivity_errors[str(ell)] = {
                "q_safe": abs(result["q_safe"] - recorded["q_safe"]),
                "q_harm": abs(result["q_harm"] - recorded["q_harm"]),
            }
            sensitivity_rows.append({"unit": unit, "ell": ell, "q_safe": result["q_safe"], "q_harm": result["q_harm"], "active_coverage": decisions["active_coverage"]})
            checks[f"ell{ell}_zero_and_q"] = bool(
                max(sensitivity_errors[str(ell)].values()) <= TOL
                and np.all(decisions["doses"] == 0.0)
                and decisions["active_coverage"] == recorded["active_coverage"] == 0.0
                and decisions["unit_local"] == recorded["unit_local"] is True
                and all(recorded["doses"][layer] == 0.0 for layer in LAYERS)
            )

        unit_reports[unit] = {
            "checks": checks,
            "pass": all(checks.values()),
            "errors": errors,
            "cell_errors": cell_errors,
            "dependence_errors": dependence_errors,
            "dependence_recomputed": dependence,
            "q_primary": {"safe": primary["q_safe"], "harm": primary["q_harm"]},
            "q_secondary": {"safe": secondary["q_safe"], "harm": secondary["q_harm"]},
            "numerical_stability": stable,
            "state": state,
            "reason_code": reason_code,
            "active_coverage": primary_decisions["active_coverage"],
            "same350": {"errors": same_errors, "stability": stable350, "state": state350, "reason_code": reason350, "signature_match": same_signature_match},
            "sensitivity_errors": sensitivity_errors,
            "daily_sha256": summary["daily_receipt"]["sha256"],
            "signed_max_sha256": summary["signed_max_sha256"],
            "certificate_sha256": summary["certificate_sha256"],
        }

    # Gate arithmetic and absence of 2024/new-period CMB artifacts.
    all_summaries = {unit: load_json(cmb_root / unit / "calibration_summary.json") for unit in UNITS}
    nonvacuity_metrics = all(
        summary["active_coverage"] >= 0.10 and summary["countries_with_nonzero_active"] >= 2
        for summary in all_summaries.values()
    )
    forbidden_paths = ["cmb_predictions", "cmb_scores.csv", "cmb_contrasts.csv", "cmb_2024", "cmb_test_2024"]
    forbidden_existing = [name for name in forbidden_paths if (run_root / name).exists()]
    cmb_2024_files = [str(path.relative_to(cmb_root)) for path in cmb_root.rglob("*2024*")]
    global_checks = {
        "primary_gate_false": gate["primary_2023_nonvacuity_gate"] is False and nonvacuity_metrics is False,
        "all_units_zero_active": all(summary["active_coverage"] == 0.0 and summary["countries_with_nonzero_active"] == 0 for summary in all_summaries.values()),
        "primary_dependence_warning_false": gate["primary_dependence_warning"] is False and not any(summary["dependence"]["strong_dependence_warning"] for summary in all_summaries.values()),
        "new_period_locked": gate["new_period_allowed"] is False and gate["test_2024_prediction_allowed"] is False,
        "receipt_hash": gate["receipt_sha256"] == EXPECTED_RECEIPT,
        "no_2024_artifacts": not forbidden_existing and not cmb_2024_files,
        "all_unit_checks": all(report["pass"] for report in unit_reports.values()),
    }
    failures = sorted(
        [f"{unit}.{name}" for unit, report in unit_reports.items() for name, passed in report["checks"].items() if not passed]
        + [name for name, passed in global_checks.items() if not passed]
    )
    report = {
        "verification": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "main_modules_imported_or_called": False,
            "tolerance": TOL,
            "B": B,
            "rank": RANK,
            "seeds": SEEDS,
            "primary_ell": 14,
            "formula": "M_S=max(mean-m_star), M_H=max(m_star-mean); fixed rank order statistic; U=mean+q_safe, L=mean-q_harm",
            "hac": "gamma_lag denominator n; Bartlett 1-lag/15; lag 1..14; diagnostic only",
        },
        "overall_pass": not failures,
        "failures": failures,
        "units": unit_reports,
        "global_checks": global_checks,
        "forbidden_existing": forbidden_existing,
        "cmb_2024_files": cmb_2024_files,
        "input_sha256": dict(sorted(hashes.items())),
        "evidence_boundaries": [
            "Development-only numerical replay; no 2024/new-period prediction or scoring artifacts were present.",
            "Two units are numerically unstable by the frozen q-relative-difference rule even though all decisions are zero.",
            "Numerical agreement does not establish true finite-sample 90% coverage or guarantees under strong dependence.",
            "HAC/autocorrelation summaries are diagnostics, not proof of weak dependence.",
        ],
    }
    pd.DataFrame(recomputed_cells).to_csv(output_dir / "recomputed_cmb_cells.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(output_dir / "recomputed_cmb_sensitivities.csv", index=False)
    report_path = output_dir / "cmb_independent_verification.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {"output_sha256": {path.name: sha256(path) for path in sorted(output_dir.iterdir()) if path.is_file() and path.name != "output_manifest.json"}}
    (output_dir / "output_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "overall_pass": report["overall_pass"], "failures": failures,
        "unit_pass": {unit: value["pass"] for unit, value in unit_reports.items()},
        "stable": {unit: value["numerical_stability"]["stable"] for unit, value in unit_reports.items()},
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
