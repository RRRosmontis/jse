#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import cdr_asymptotic as cmb

CONDITIONS = (
    "independent_safe", "independent_unsafe", "null_boundary",
    "mixed_safe_unsafe", "low_safe_high_unsafe", "nonmonotonic",
    "AR_0.3_safe", "AR_0.6_safe", "AR_0.85_unsafe",
    "long_memory_0.98_safe", "heavy_tail_safe", "missing_blocks_safe",
    "occupancy_drift_safe", "conditional_drift", "zero_effect",
    "constant_nonzero", "near_zero_variance", "sparse_occupancy",
    "informative_missing", "model_generation_change", "repeated_look_invalid",
)
METHODS = ("CDR-CMB", "raw-argmax", "safe-only", "harm-only", "per-cell-invalid",
           "repeated_look_invalid")
DEFAULT_REPETITIONS = 1000
DEFAULT_BOOTSTRAP = 199
DEFAULT_SEED = 20261127
N_DAYS = 350
BASE_PROBS = np.array([.4, .3, .2, .1])
DRIFT_PROBS = np.array([.1, .2, .3, .4])
SPARSE_PROBS = np.array([.97, .01, .01, .01])
ACTIVE_PROBABILITY = .8
CAP_Q = 8.0
RISK_TOL = 1e-12
G = np.asarray(cmb.DOSE_GRID, dtype=float)


def wilson_interval(successes: int, total: int,
                    z: float = 1.959963984540054) -> list[float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("invalid binomial count")
    p = successes / total
    den = 1 + z*z/total
    center = (p + z*z/(2*total))/den
    half = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/den
    return [max(0., center-half), min(1., center+half)]


def dose_profile(condition: str) -> tuple[np.ndarray, np.ndarray]:
    
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    positive = G[1:]
    if condition in {"null_boundary", "zero_effect"}:
        base = np.zeros(4)
    elif condition in {"independent_unsafe", "AR_0.85_unsafe", "repeated_look_invalid"}:
        base = 2*positive
    elif condition == "low_safe_high_unsafe":
        base = -4*positive + 8*positive**2
    elif condition == "nonmonotonic":
        base = -2*positive + 4*positive**3
    else:
        base = -2*positive
    mu_cal = np.tile(np.concatenate([[0.], base])[None, :], (12, 1))
    if condition == "mixed_safe_unsafe":
        mu_cal = np.empty((12, 5))
        for h in range(12):
            sign = -1. if h % 4 < 2 else 1.
            mu_cal[h] = sign * 2*G
    mu_cal[:, 0] = 0.
    mu_deploy = mu_cal.copy()
    if condition in {"conditional_drift", "informative_missing"}:
        mu_deploy = np.tile(2*G[None, :], (12, 1))
    elif condition == "model_generation_change":
        mu_deploy = np.tile(4*G[None, :], (12, 1))
    return mu_cal, mu_deploy


def _innovation_chain(rng: np.random.Generator, n: int, phi: float,
                      heavy: bool, common_rho: float = .5) -> np.ndarray:
    
    values = np.asarray([-4., -1., 0., 1., 4.]) if heavy else np.asarray([-1., 0., 1.])
    probs = np.asarray([.01, .12, .74, .12, .01]) if heavy else np.asarray([.25, .5, .25])
    transition = phi*np.eye(len(values)) + (1-phi)*probs[None, :]
    cumulative = np.cumsum(transition, axis=1)
    n_sequences = 1 + 48
    states = np.empty((n, n_sequences), dtype=int)
    states[0] = rng.choice(len(values), size=n_sequences, p=probs)
    for t in range(1, n):
        uniforms = rng.random(n_sequences)
        states[t] = (uniforms[:, None] > cumulative[states[t-1]]).sum(axis=1)
    realized = values[states]
    common = realized[:, 0]
    idiosyncratic = realized[:, 1:].reshape(n, 12, 4)
    return math.sqrt(common_rho)*common[:, None, None] \
        + math.sqrt(1-common_rho)*idiosyncratic


def _occupancy(rng: np.random.Generator, n: int, condition: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    fixed = condition in {"constant_nonzero", "near_zero_variance"}
    sparse = condition == "sparse_occupancy"
    time_varying = condition == "occupancy_drift_safe"
    base = SPARSE_PROBS if sparse else BASE_PROBS
    row_count = np.zeros((n, 12), dtype=int)
    fixed_counts = None
    for t in range(n):
        for country in range(3):
            probs = base
            if time_varying:
                fraction = t/max(1, n-1)
                probs = (1-fraction)*BASE_PROBS + fraction*DRIFT_PROBS
            if fixed and fixed_counts is not None:
                counts = fixed_counts[country]
            else:
                counts = rng.multinomial(66, probs)
            row_count[t, country*4:(country+1)*4] = counts
        if fixed and fixed_counts is None:
            fixed_counts = row_count[0].reshape(3, 4).copy()
    deploy = np.tile((SPARSE_PROBS if sparse else BASE_PROBS), 3)
    if condition == "occupancy_drift_safe":
        deploy = np.tile(DRIFT_PROBS, 3)
    return row_count, row_count/198.0, deploy/3.0


def make_condition(condition: str, seed: int, n: int = N_DAYS,
                   B: int = DEFAULT_BOOTSTRAP) -> dict[str, Any]:
    
    rng = np.random.default_rng(seed)
    mu_cal, mu_deploy = dose_profile(condition)
    phi = 0.
    if condition.startswith("AR_0.3"): phi = .3
    elif condition.startswith("AR_0.6"): phi = .6
    elif condition.startswith("AR_0.85"): phi = .85
    elif condition.startswith("long_memory"): phi = .98
    heavy = condition == "heavy_tail_safe"
    sigma = .5
    if condition in {"zero_effect", "constant_nonzero"}: sigma = 0.
    elif condition == "near_zero_variance": sigma = 1e-10
    innovations = _innovation_chain(rng, n, phi, heavy)
    row_count, pi, deploy_probs = _occupancy(rng, n, condition)
    X = np.zeros((n, 12, 5), dtype=float)
    X[:, :, 1:] = pi[:, :, None]*(mu_cal[None, :, 1:] + sigma*G[None, None, 1:]*innovations)
    R = CAP_Q*pi[:, :, None]*G[None, None, :]
    active = pi*ACTIVE_PROBABILITY
    if condition == "zero_effect":
        active[:] = 0.0
    missing = np.zeros(n, dtype=bool)
    if condition in {"missing_blocks_safe", "informative_missing"}:
        for start, length in ((30, 14), (100, 28), (200, 42)):
            missing[start:min(n, start+length)] = True
        X[missing] = 0.; R[missing] = 0.; active[missing] = 0.
    from datetime import date, timedelta
    dates = [(date(2023, 1, 1)+timedelta(days=i)).isoformat() for i in range(n)]
    daily = cmb.validate_daily_arrays(dates, X, R, row_count, active, np.ones(n))
    boot_seed = int(rng.integers(1, 2**31-1))
    bootstrap = cmb.raw_signed_max_cmb(X, B=B, seed=boot_seed, ell=14)
    certificate = cmb.certify_cmb(daily, bootstrap=bootstrap, ell=14)
    return {"daily": daily, "bootstrap": bootstrap, "certificate": certificate,
            "mu_cal": mu_cal, "mu_deploy": mu_deploy, "deploy_probs": deploy_probs,
            "condition": condition, "missing": missing, "boot_seed": boot_seed}


def _generic_certificate(daily: dict[str, Any], source: dict[str, Any],
                         mode: str) -> dict[str, Any]:
    
    if source.get("state") == "numerically_unstable":
        return source
    output, active = {}, 0.
    rows = daily["row_count"].sum(axis=0)
    blocks = cmb._occupied_blocks(daily["row_count"], ell=14)
    hac = source["hac"]
    for i, layer in enumerate(cmb.LAYERS):
        qualified = bool(rows[i] >= cmb.MIN_ROWS and blocks[i] >= cmb.MIN_OCCUPIED_BLOCKS)
        if not qualified:
            result = {"safe_prefix": [], "harm_suffix": [], "certified_dose": 0.,
                      "reason_code": "insufficient_support", "audit_failure": False}
        else:
            ucb = {d: float(source["U"][i, j]) for j, d in enumerate(cmb.DOSE_GRID)}
            lcb = {d: float(source["L"][i, j]) for j, d in enumerate(cmb.DOSE_GRID)}
            if mode == "safe-only":
                lcb = {d: -math.inf for d in cmb.DOSE_GRID}
                result = cmb.fixed_sequence_with_degeneracy(ucb, lcb, hac["degenerate"][i])
            elif mode == "harm-only":
                ucb = {d: math.inf for d in cmb.DOSE_GRID}
                result = cmb.fixed_sequence_with_degeneracy(ucb, lcb, hac["degenerate"][i])
            elif mode == "per-cell":
                result = cmb.fixed_sequence_with_degeneracy(ucb, lcb, hac["degenerate"][i])
            elif mode == "raw-argmax":
                passed = [cmb.DOSE_GRID[j] for j in range(1, 5)
                          if source["U"][i, j] <= 0 and not hac["degenerate"][i, j]]
                dose = max(passed) if passed else 0.
                result = {"safe_prefix": passed, "harm_suffix": [], "certified_dose": dose,
                          "reason_code": "now_fuse" if dose > 0 else "inconclusive",
                          "audit_failure": False}
            else:
                raise ValueError(mode)
        output[layer] = result
        if result["certified_dose"] > 0:
            active += float(daily["active_weight"][:, i].mean())
    return {"state": source.get("state"), "layers": output, "active_coverage": active,
            "U": source["U"], "L": source["L"], "unit_local": active == 0.}


def _per_cell_certificate(daily: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    if source.get("state") == "numerically_unstable": return source
    modified = dict(source)
    modified["U"] = np.asarray(source["U"]).copy()
    modified["L"] = np.asarray(source["L"]).copy()
    n = daily["X"].shape[0]
    mean = daily["X"].mean(axis=0)
    se = np.sqrt(np.maximum(source["hac"]["lrv"], 0.)/n)
    z = 1.6448536269514722
    modified["U"][:, 1:] = mean[:, 1:] + z*se[:, 1:]
    modified["L"][:, 1:] = mean[:, 1:] - z*se[:, 1:]
    modified["U"][:, 0] = modified["L"][:, 0] = 0.
    # Reuse fixed sequences with the modified bounds and the same HAC mask.
    return _generic_certificate(daily, modified, "per-cell")


def calibration_zero_filled_truth(generated: dict[str, Any]) -> np.ndarray:
    
    condition = generated["condition"]
    if condition in {"constant_nonzero", "near_zero_variance"}:
        occupancy = generated["daily"]["row_count"][0].astype(float)/198.0
    else:
        if condition == "occupancy_drift_safe":
            per_country = (BASE_PROBS+DRIFT_PROBS)/2.0
        elif condition == "sparse_occupancy":
            per_country = SPARSE_PROBS
        else:
            per_country = BASE_PROBS
        occupancy = np.tile(per_country/3.0, 3)
    available_fraction = float((~generated["missing"]).mean())
    return generated["mu_cal"]*(occupancy*available_fraction)[:, None]


def evaluate_certificate(certificate: dict[str, Any], generated: dict[str, Any]) -> dict[str, Any]:
    mu = generated["mu_deploy"]
    p = generated["deploy_probs"]
    layers = certificate["layers"]
    safe_false = harm_false = conflict = False
    strict_safe_false = False
    selected = np.zeros(12)
    any_harm = False
    for i, layer in enumerate(cmb.LAYERS):
        info = layers[layer]
        safe = info.get("safe_prefix", [])
        harm = info.get("harm_suffix", [])
        safe_false |= any(mu[i, cmb.DOSE_GRID.index(d)] > RISK_TOL for d in safe)
        strict_safe_false |= any(mu[i, cmb.DOSE_GRID.index(d)] >= -RISK_TOL for d in safe)
        harm_false |= any(mu[i, cmb.DOSE_GRID.index(d)] <= RISK_TOL for d in harm)
        conflict |= bool(info.get("audit_failure", False))
        any_harm |= bool(harm)
        selected[i] = float(info.get("certified_dose", 0.))
    dose_indices = np.rint(selected*4).astype(int)
    conditional = mu[np.arange(12), dose_indices]
    first_excess = float(conditional @ p)
    first_active = float(((selected > 0)*ACTIVE_PROBABILITY) @ p)
    drift = generated["condition"] in {"conditional_drift", "informative_missing", "model_generation_change"}
    expected = first_excess/26 if drift else first_excess
    active = first_active/26 if drift else first_active
    U, L = certificate.get("U"), certificate.get("L")
    simultaneous = None
    if U is not None and L is not None:
        nu_cal = calibration_zero_filled_truth(generated)
        simultaneous = bool(np.all(nu_cal[:, 1:] <= U[:, 1:]+1e-12)
                            and np.all(nu_cal[:, 1:] >= L[:, 1:]-1e-12))
    reasons = [info.get("reason_code") for info in layers.values()]
    return {
        "safe_false": bool(safe_false), "harm_false": bool(harm_false),
        "joint_false": bool(safe_false or harm_false),
        "strict_safe_false": bool(strict_safe_false),
        "simultaneous_coverage": simultaneous,
        "now_fuse": bool((selected > 0).any()),
        "stop_exact": any(r == "stop_exact_fusion" for r in reasons),
        "stop_exact_all": all(r == "stop_exact_fusion" for r in reasons),
        "nonvacuous_success": bool(active >= .10 and not conflict),
        "any_harm": bool(any_harm),
        "inconclusive": not bool((selected > 0).any()) and not any_harm,
        "conflict": bool(conflict),
        "active_coverage": float(certificate.get("active_coverage", 0.)),
        "deployment_active_coverage": active,
        "mean_dose": float(selected @ p),
        "expected_excess": float(expected),
        "expected_violation": bool(expected > RISK_TOL),
        "first_exposed_block_excess": first_excess if drift else None,
        "post_revocation_expected_excess": 0. if drift else None,
        "no_decision": certificate.get("state") in {"no_decision", "numerically_unstable"},
    }


def _repeated_look_certificate(seed: int, B: int) -> tuple[dict[str, Any], dict[str, Any]]:
    
    full = make_condition("repeated_look_invalid", seed, n=N_DAYS, B=B)
    candidates = []
    for look in (70, 140, 210, 280, 350):
        if look == 350:
            cert = full["certificate"]
        else:
            daily = {key: (value[:look] if key != "dates" else value[:look])
                     for key, value in full["daily"].items()}
            cert = cmb.certify_cmb(daily, B=B, seed=seed+look, ell=14)
        total = sum(v.get("certified_dose", 0.) for v in cert["layers"].values())
        candidates.append((total, look, cert))
    _, selected_look, selected = max(candidates, key=lambda x: (x[0], -x[1]))
    selected = dict(selected); selected["selected_look"] = selected_look
    selected["repeated_look_invalid"] = True
    return full["certificate"], selected


def run_condition(condition: str, repetitions: int, B: int, seed: int) -> dict[str, Any]:
    records: dict[str, list[dict[str, Any]]] = {}
    for r in range(repetitions):
        generated = make_condition(condition, seed + 17*r, B=B)
        source = generated["certificate"]
        certificates = {
            "CDR-CMB": source,
            "raw-argmax": _generic_certificate(generated["daily"], source, "raw-argmax"),
            "safe-only": _generic_certificate(generated["daily"], source, "safe-only"),
            "harm-only": _generic_certificate(generated["daily"], source, "harm-only"),
            "per-cell-invalid": _per_cell_certificate(generated["daily"], source),
        }
        if condition == "repeated_look_invalid":
            main, repeated = _repeated_look_certificate(seed + 17*r, B)
            certificates["CDR-CMB"] = main
            certificates["repeated_look_invalid"] = repeated
        for method, certificate in certificates.items():
            records.setdefault(method, []).append(evaluate_certificate(certificate, generated))
    methods = {method: summarize_records(values) for method, values in records.items()}
    return {"condition": condition, "methods": methods,
            "exact_mu_cal": dose_profile(condition)[0].tolist(),
            "exact_mu_deploy": dose_profile(condition)[1].tolist(),
            "repetitions": repetitions, "B": B}


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for key in records[0]:
        values = [row[key] for row in records if row[key] is not None]
        if not values:
            result[key] = {"n": 0, "mean": None}
            continue
        array = np.asarray(values, dtype=float)
        if all(isinstance(v, (bool, np.bool_)) for v in values):
            successes = int(array.sum()); total = len(array)
            result[key] = {"rate": float(array.mean()), "successes": successes, "n": total,
                           "wilson95": wilson_interval(successes, total),
                           "mcse": math.sqrt(array.mean()*(1-array.mean())/total)}
        else:
            result[key] = {"mean": float(array.mean()), "n": len(array),
                           "mcse": float(array.std(ddof=1)/math.sqrt(len(array))) if len(array)>1 else 0.}
    return result


def assessment(condition_report: dict[str, Any]) -> dict[str, Any]:
    
    condition = condition_report["condition"]
    main = condition_report["methods"]["CDR-CMB"]
    checks = {}
    valid_fwer = {"independent_safe", "independent_unsafe", "null_boundary",
                  "mixed_safe_unsafe", "low_safe_high_unsafe", "AR_0.3_safe",
                  "AR_0.6_safe", "heavy_tail_safe"}
    if condition in valid_fwer:
        for key, threshold in (("safe_false", .08), ("harm_false", .08), ("joint_false", .15)):
            checks[key+"_upper"] = bool(main[key]["wilson95"][1] <= threshold)
    if condition == "independent_safe":
        checks["strong_safe_power"] = bool(main["nonvacuous_success"]["wilson95"][0] >= .8)
    if condition == "independent_unsafe":
        checks["strong_harm_power"] = bool(main["stop_exact_all"]["wilson95"][0] >= .8)
    if condition in {"zero_effect", "constant_nonzero", "near_zero_variance"}:
        checks["degenerate_no_harm"] = bool(main["any_harm"]["rate"] == 0.)
        checks["degenerate_no_active"] = bool(abs(main["active_coverage"]["mean"]) < 1e-12)
    return {"checks": checks, "pass": all(checks.values()) if checks else None}


def parse_conditions(values: Iterable[str] | str) -> list[str]:
    if isinstance(values, str): values = [values]
    items = []
    for value in values:
        items.extend(x for x in value.split(",") if x)
    if items == ["all"]: return list(CONDITIONS)
    if not items or set(items)-set(CONDITIONS): raise ValueError("unknown condition list")
    return items


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conditions", nargs="+", default=["all"])
    p.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    p.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output", default="cdr_asymptotic_simulation.json")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repetitions < 1 or args.bootstrap < 19: raise ValueError("invalid repetitions/B")
    conditions = parse_conditions(args.conditions)
    reports = {}
    for i, condition in enumerate(conditions):
        print(f"Running {condition} ({i+1}/{len(conditions)})", flush=True)
        reports[condition] = run_condition(condition, args.repetitions, args.bootstrap,
                                           args.seed + 100000*i)
    assessments = {condition: assessment(report) for condition, report in reports.items()}
    required = [v["pass"] for v in assessments.values() if v["pass"] is not None]
    full_screening = set(CONDITIONS).issubset(reports)
    screening_pass = bool(full_screening and required and all(required)
                          and args.repetitions >= 1000 and args.bootstrap >= DEFAULT_BOOTSTRAP)
    metadata = {"repetitions": args.repetitions, "bootstrap": args.bootstrap,
                "seed": args.seed, "conditions": conditions, "n_days": N_DAYS,
                "positive_cells": 48, "asymptotic": True, "distribution_free": False,
                "screening_complete": full_screening, "screening_pass": screening_pass,
                "real_replay_unlocked": False,
                "unlock_requires_reviewed_key_boundary_10000_receipt": True,
                "smoke_only": bool(args.repetitions < 1000),
                "core_sha256": hashlib.sha256(Path(cmb.__file__).read_bytes()).hexdigest(),
                "simulation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = {"metadata": metadata, "assessments": assessments, "conditions": reports}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(f"Wrote {path}; screening_pass={metadata['screening_pass']}; real_replay_unlocked=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
