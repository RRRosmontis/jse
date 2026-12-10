
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import cdr_asymptotic as cmb
from cdr_replay import (LAYERS, add_direction, add_reliability, atomic_json, load_prepared,
                        read_json, sha256_file)

RUN_ROOT = Path("/data/public/AgentX/paper-xb/研究实施/rq1_deep_models/runs/cdr_fusion_20261122")
UNITS = ("timexer__natural", "timexer__augmented", "msgnet__natural", "msgnet__augmented")


def jsonable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [jsonable(v) for v in value]
    return value


def array_sha256(value) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def require_receipt(code_dir: Path) -> dict:
    path = code_dir/"key_boundary_receipt.json"
    if not path.is_file():
        raise RuntimeError("CMB real development replay requires the independent key-boundary receipt")
    receipt = read_json(path)
    if receipt.get("development_replay_allowed") is not True \
            or receipt.get("new_period_allowed") is not False \
            or receipt.get("strong_serial_dependence_claim") is not False:
        raise RuntimeError("invalid CMB development replay receipt flags")
    if receipt.get("core_sha256") != sha256_file(code_dir/"cdr_asymptotic.py") \
            or receipt.get("simulation_sha256") != sha256_file(code_dir/"cdr_asymptotic_simulation.py"):
        raise RuntimeError("CMB core/simulation hash differs from reviewed receipt")
    return receipt


def subset_daily(daily: dict, n: int) -> dict:
    if n < 1 or n > len(daily["dates"]): raise ValueError("invalid daily subset")
    return {key: (value[:n] if key != "dates" else value[:n]) for key, value in daily.items()}


def save_daily(path: Path, daily: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, dates=np.asarray(daily["dates"]), X=daily["X"], R=daily["R"],
                        row_count=daily["row_count"], active_weight=daily["active_weight"])
    return {"path": str(path), "sha256": sha256_file(path), "n_days": len(daily["dates"]),
            "X_sha256": array_sha256(daily["X"]), "R_sha256": array_sha256(daily["R"]),
            "row_count_sha256": array_sha256(daily["row_count"]),
            "active_weight_sha256": array_sha256(daily["active_weight"]),
            "axes": {"X": "[date,12,5]", "R": "[date,12,5]",
                     "row_count": "[date,12]", "active_weight": "[date,12]"},
            "row_weight": 1/198,
            "dtypes": {"X": str(daily["X"].dtype), "R": str(daily["R"].dtype),
                       "row_count": str(daily["row_count"].dtype),
                       "active_weight": str(daily["active_weight"].dtype)}}


def run_two_seed(daily: dict, B: int, ell: int) -> tuple[dict, dict, dict]:
    primary_boot = cmb.raw_signed_max_cmb(daily["X"], B=B, seed=cmb.SEED_PRIMARY,
                                          ell=ell, chunk_size=cmb.DEFAULT_CHUNK)
    secondary_boot = cmb.raw_signed_max_cmb(daily["X"], B=B, seed=cmb.SEED_SECONDARY,
                                            ell=ell, chunk_size=cmb.DEFAULT_CHUNK)
    primary = cmb.certify_cmb(daily, bootstrap=primary_boot, ell=ell)
    secondary = cmb.certify_cmb(daily, bootstrap=secondary_boot, ell=ell)
    stable = cmb.stabilize_two_seed_certificates(primary, secondary)
    return stable, primary_boot, secondary_boot


def active_by_country(certificate: dict) -> dict:
    output = {}
    for country in ("BEL", "DEU", "FRA"):
        value = 0.0
        for b in range(4):
            info = certificate["layers"][f"{country}|{b}"]
            if info.get("certified_dose", 0.0) > 0:
                value += float(info.get("active_weight", 0.0))*3
        output[country] = value
    return output


def dependence_diagnostics(daily: dict) -> dict:
    X = daily["X"][:, :, 1:]
    lag1, ratios = [], []
    for h in range(12):
        for j in range(4):
            values = X[:, h, j]
            gamma0, lrv = cmb.newey_west_lrv(values, lag=cmb.HAC_LAG)
            if gamma0 > cmb.HAC_ABS_TOL:
                ratios.append(lrv/gamma0)
                centered = values-values.mean()
                denominator = float(centered@centered)
                if denominator > 0:
                    lag1.append(float(centered[1:]@centered[:-1]/denominator))
    median_lag1 = float(np.median(np.abs(lag1))) if lag1 else 0.0
    median_ratio = float(np.median(ratios)) if ratios else 0.0
    return {"nondegenerate_coordinates": len(ratios),
            "median_abs_lag1_autocorrelation": median_lag1,
            "median_lrv_gamma0_ratio": median_ratio,
            "share_lrv_gamma0_ratio_gt4": float(np.mean(np.asarray(ratios) > 4)) if ratios else 0.0,
            "strong_dependence_warning": bool(median_lag1 > .6 or median_ratio > 4),
            "interpretation": "diagnostic only; AR(.85) simulation showed substantial undercoverage"}


def cells_frame(certificate: dict, daily: dict) -> pd.DataFrame:
    rows = []
    for i, layer in enumerate(LAYERS):
        info = certificate["layers"][layer]
        for j, dose in enumerate(cmb.DOSE_GRID):
            rows.append({"layer": layer, "dose": dose,
                         "mean": float(np.asarray(certificate.get("mean", daily["X"].mean(axis=0)))[i, j]) if "mean" in certificate else float(daily["X"].mean(axis=0)[i, j]),
                         "gamma0": certificate["hac"]["gamma0"][i][j],
                         "lrv": certificate["hac"]["lrv"][i][j],
                         "degenerate": certificate["hac"]["degenerate"][i][j],
                         "ucb": certificate["U"][i][j], "lcb": certificate["L"][i][j],
                         "certified_dose": info.get("certified_dose", 0.),
                         "reason_code": info.get("reason_code"),
                         "occupied_rows": info.get("occupied_rows"),
                         "occupied_blocks": info.get("occupied_blocks"),
                         "active_weight": info.get("active_weight", 0.)})
    return pd.DataFrame(rows)


def calibrate_unit(root: Path, unit: str, B: int) -> dict:
    selection = read_json(root/f"selection/{unit}/selection.json")
    frame = add_reliability(load_prepared(root, unit, "development"), selection["gates"])
    frame = add_direction(frame, selection["gates"], selection["caps"])
    daily = cmb.build_daily_arrays(frame)
    if len(daily["dates"]) != 363: raise RuntimeError("2023 development must have 363 days")
    daily350 = subset_daily(daily, 350)
    out = root/f"cmb_development/{unit}"
    daily_receipt = save_daily(out/"daily_2023.npz", daily)
    certificate, boot1, boot2 = run_two_seed(daily, B=B, ell=14)
    cert350, _, _ = run_two_seed(daily350, B=B, ell=14)
    np.savez_compressed(out/"signed_max_2023.npz", M_S_primary=boot1["M_S"], M_H_primary=boot1["M_H"],
                        M_S_secondary=boot2["M_S"], M_H_secondary=boot2["M_H"])
    certificate["mean"] = daily["X"].mean(axis=0)
    cert350["mean"] = daily350["X"].mean(axis=0)
    atomic_json(out/"certificate_2023.json", jsonable(certificate))
    atomic_json(out/"certificate_2023_same350.json", jsonable(cert350))
    cells_frame(certificate, daily).to_csv(out/"cmb_cells_2023.csv", index=False)
    sensitivities = {}
    for ell in (7, 28):
        boot = cmb.raw_signed_max_cmb(daily["X"], B=B, seed=cmb.SEED_PRIMARY, ell=ell)
        cert = cmb.certify_cmb(daily, bootstrap=boot, ell=ell)
        sensitivities[str(ell)] = {"active_coverage": cert.get("active_coverage", 0.),
                                   "unit_local": cert.get("unit_local"),
                                   "q_safe": cert.get("q_safe"), "q_harm": cert.get("q_harm"),
                                   "doses": {h: v.get("certified_dose", 0.) for h, v in cert["layers"].items()}}
    countries = active_by_country(certificate)
    signature_match = cmb.certificate_signature(certificate) == cmb.certificate_signature(cert350)
    dependence = dependence_diagnostics(daily)
    summary = {"unit": unit, "evidence_identity": "2023 development asymptotic diagnostic only",
               "asymptotic": True, "distribution_free": False, "finite_sample": False,
               "B": B, "ell": 14, "n_days": 363,
               "active_coverage": certificate.get("active_coverage", 0.),
               "active_by_country": countries,
               "countries_with_nonzero_active": sum(v > 0 for v in countries.values()),
               "numerically_stable": certificate.get("numerical_stability", {}).get("stable", False),
               "same350_active_coverage": cert350.get("active_coverage", 0.),
               "same350_signature_match": signature_match,
               "same350_tail_excluded": daily["dates"][350:],
               "sensitivities": sensitivities, "dependence": dependence,
               "test_2024_labels_read": False, "new_period_labels_read": False,
               "daily_receipt": daily_receipt,
               "certificate_sha256": sha256_file(out/"certificate_2023.json"),
               "signed_max_sha256": sha256_file(out/"signed_max_2023.npz")}
    atomic_json(out/"calibration_summary.json", jsonable(summary))
    return summary


def calibrate(args) -> None:
    if args.bootstrap != 9999 or tuple(args.units) != UNITS:
        raise RuntimeError("real development calibration requires all four units and formal B=9999")
    receipt = require_receipt(Path(__file__).resolve().parent)
    root = Path(args.run_root)
    summaries = {}
    for unit in args.units:
        print(f"CMB 2023 development calibration: {unit}", flush=True)
        summaries[unit] = calibrate_unit(root, unit, B=args.bootstrap)
    primary = summaries["timexer__natural"]
    primary_gate = bool(primary["numerically_stable"] and primary["active_coverage"] >= .10
                        and primary["countries_with_nonzero_active"] >= 2)
    output = {"receipt_sha256": sha256_file(Path(__file__).resolve().with_name("key_boundary_receipt.json")),
              "units": summaries, "primary_2023_nonvacuity_gate": primary_gate,
              "primary_dependence_warning": primary["dependence"]["strong_dependence_warning"],
              "new_period_allowed": False, "test_2024_prediction_allowed": primary_gate,
              "note": "2024 prediction is a separate phase and remains locked in this invocation"}
    atomic_json(root/"cmb_development/calibration_gate.json", jsonable(output))
    print(json.dumps({"primary_gate": primary_gate,
                      "active": primary["active_coverage"],
                      "countries": primary["countries_with_nonzero_active"],
                      "dependence_warning": primary["dependence"]["strong_dependence_warning"]}))


def predict(args) -> None:
    raise NotImplementedError("2024 CMB prediction requires a separately reviewed 2023 gate")


def score(args) -> None:
    raise NotImplementedError("2024 CMB scoring requires completed pre-label predictions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("calibrate", "predict", "score"))
    parser.add_argument("--run-root", default=str(RUN_ROOT))
    parser.add_argument("--bootstrap", type=int, default=9999)
    parser.add_argument("--units", nargs="+", default=list(UNITS))
    args = parser.parse_args()
    if args.bootstrap < 19 or set(args.units)-set(UNITS): raise ValueError("invalid B/units")
    {"calibrate": calibrate, "predict": predict, "score": score}[args.phase](args)


if __name__ == "__main__":
    main()
