#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    paths = protocol["inputs"]
    input_files = [Path(v) for v in paths.values()]
    actual_by_key = {key: sha(Path(path)) for key, path in paths.items()}
    if actual_by_key != protocol["expected_hashes"]:
        raise AssertionError("E3b input hashes differ from frozen protocol")
    input_hashes = {str(p): actual_by_key[key] for key, p in paths.items()}
    (args.output / "input_hashes.json").write_text(
        json.dumps(input_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    support = pd.read_csv(paths["support"])
    bridge = pd.read_csv(paths["bridge_configs"])
    factorial = pd.read_csv(paths["factorial"])
    if not (bridge.max_safe_dose == 0).all() or not (factorial.max_safe_dose == 0).all():
        raise AssertionError("E3b expects all E3a configurations to be zero")
    required = {"unit", "config", "group", "dose", "eligible", "rows", "active_rows",
                "occupied_blocks", "mean", "width", "ucb", "passed", "epsilon",
                "required_blocks_same_effect", "cap_clip_fraction"}
    if not required.issubset(support.columns):
        raise ValueError("support schema missing columns")
    if len(support) != 134:
        raise ValueError(f"unexpected E3a support rows: {len(support)}")
    curve_rows = []
    for row in support.itertuples(index=False):
        mean, width = float(row.mean), float(row.width)
        for k in [5, 10, 15, 20, 25]:
            ucb_k = mean + width * np.sqrt(25.0 / k)
            curve_rows.append({"unit": row.unit, "config": row.config, "group": row.group,
                               "dose": row.dose, "blocks": k, "mean": mean,
                               "width_at_25": width, "ucb_at_k": ucb_k,
                               "required_blocks_same_effect": row.required_blocks_same_effect,
                               "required_years_same_effect": row.required_blocks_same_effect * 14 / 365,
                               "active_rows": row.active_rows, "occupied_blocks": row.occupied_blocks})
    power = pd.DataFrame(curve_rows)
    zero_rows = []
    for row in support.itertuples(index=False):
        if not row.eligible:
            reason = "ineligible_support"
        elif row.mean >= 0:
            reason = "mean_nonnegative"
        elif row.width > abs(row.mean):
            reason = "width_exceeds_effect"
        else:
            reason = "other_or_boundary"
        zero_rows.append({"unit": row.unit, "config": row.config, "group": row.group,
                          "dose": row.dose, "reason": reason, "mean": row.mean,
                          "width": row.width, "ucb": row.ucb,
                          "required_blocks_same_effect": row.required_blocks_same_effect,
                          "required_years_same_effect": row.required_blocks_same_effect * 14 / 365})
    reasons = pd.DataFrame(zero_rows)
    c7 = support[support.config == "C7_all22_layer12_q_cap_grid"]
    expected_required = np.where(support["mean"].to_numpy(float) < 0,
                                 25.0 * (support["width"].to_numpy(float) /
                                         np.abs(support["mean"].to_numpy(float))) ** 2,
                                 np.inf)
    checks = {
        "all_bridge_zero": bool((bridge.max_safe_dose == 0).all() and bridge.all_zero.all()),
        "all_factorial_zero": bool((factorial.max_safe_dose == 0).all() and factorial.all_zero.all()),
        "bridge_row_count": len(bridge) == 14,
        "factorial_row_count": len(factorial) == 16,
        "unit_rosters": set(bridge.unit) == set(protocol["units"]) and set(factorial.unit) == set(protocol["units"]),
        "C7_48_per_unit": bool(set(c7.unit) == set(protocol["units"]) and (c7.groupby("unit").size() == 48).all()),
        "C7_12_groups_and_4_doses": bool((c7.groupby("unit").group.nunique() == 12).all() and
                                          (c7.groupby("unit").dose.nunique() == 4).all()),
        "support_keys_unique": not support.duplicated(["unit", "config", "group", "dose"]).any(),
        "support_core_finite": bool(np.isfinite(support[["mean", "width", "ucb", "epsilon", "dose",
                                                           "rows", "cap_clip_fraction", "active_rows",
                                                           "occupied_blocks"]].to_numpy(float)).all()),
        "ucb_equals_mean_plus_width": bool(np.allclose(support.ucb.to_numpy(float),
                                                        support["mean"].to_numpy(float) + support.width.to_numpy(float))),
        "passed_consistent_with_ucb": bool((support.passed == (support.ucb <= 0)).all()),
        "eligible_consistent_with_support": bool((support.eligible ==
            ((support.active_rows >= 100) & (support.occupied_blocks >= 5))).all()),
        "all_support_failed": bool((~support.passed).all()),
        "all_support_eligible": bool(support.eligible.all()),
        "required_formula_and_inf_rule": bool(np.allclose(support.required_blocks_same_effect.to_numpy(float),
                                                             expected_required)),
        "K0_identity": bool(np.allclose(power[power.blocks == 25].ucb_at_k.to_numpy(),
                                         power[power.blocks == 25]["mean"].to_numpy() +
                                         power[power.blocks == 25].width_at_25.to_numpy(), atol=1e-12)),
        "finite_curve": bool(np.isfinite(power.ucb_at_k).all()),
        "no_nan_reasons": bool(reasons.reason.notna().all()),
    }
    verification = {"passed": all(checks.values()), "checks": checks,
                    "input_hashes": input_hashes, "protocol_sha256": sha(args.protocol),
                    "script_sha256": sha(Path(__file__).resolve()),
                    "evidence_role": protocol["evidence_role"],
                    "planning_only": True, "no_new_certificate": True}
    if not verification["passed"]:
        raise AssertionError(verification)
    power.to_csv(args.output / "power_curve.csv", index=False)
    reasons.to_csv(args.output / "zero_reasons.csv", index=False)
    (args.output / "verification_e3b.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs = {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    (args.output / "result_manifest.json").write_text(json.dumps({"status": "complete", "protocol_sha256": verification["protocol_sha256"], "script_sha256": verification["script_sha256"], "verification_sha256": sha(args.output / "verification_e3b.json"), "evidence_role": protocol["evidence_role"], "output_hashes": outputs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({"protocol_sha256": verification["protocol_sha256"], "script_sha256": verification["script_sha256"], "result_manifest_sha256": sha(args.output / "result_manifest.json"), "output_hashes": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(reasons.reason.value_counts().to_string())
    print(reasons.sort_values("required_blocks_same_effect").head(5).to_string(index=False))


if __name__ == "__main__":
    main()
