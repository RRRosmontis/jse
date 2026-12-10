#!/usr/bin/env python3

from __future__ import annotations

import copy
from datetime import date, timedelta
import math
from typing import Any, Iterable

from cdr_v2 import fixed_sequence_decisions

try:
    import numpy as np
except ModuleNotFoundError:  # Protocol/stability tests remain standard-library only.
    np = None

COUNTRIES = ("BEL", "DEU", "FRA")
LAYERS = tuple(f"{country}|{bin_id}" for country in COUNTRIES for bin_id in range(4))
DOSE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
ROWS_PER_COMPLETE_DATE = 198
ROW_WEIGHT = 1.0 / ROWS_PER_COMPLETE_DATE
N_POSITIVE_CELLS = 48
DEFAULT_B = 9999
SEED_PRIMARY = 20261125
SEED_SECONDARY = 20261126
DEFAULT_ELL = 14
DEFAULT_CHUNK = 128
QUANTILE_LEVEL = 0.95
HAC_LAG = 14
HAC_ABS_TOL = 1e-12
HAC_REL_TOL = 1e-8
MIN_ROWS = 100
MIN_OCCUPIED_BLOCKS = 5
LAMBDA_MIN = 0.25
BOUND_TOL = 1e-12
STUDENTIZED_IMPLEMENTED = False


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("NumPy is required for the CMB synthetic numerical core")


def _normalize_dates(values: Iterable[Any]) -> list[str]:
    dates = sorted({str(value)[:10] for value in values})
    if not dates:
        raise ValueError("no dates")
    try:
        parsed = [date.fromisoformat(value) for value in dates]
    except ValueError as exc:
        raise ValueError("invalid ISO target_date") from exc
    if any(b - a != timedelta(days=1) for a, b in zip(parsed, parsed[1:])):
        raise ValueError("dates must be unique and consecutive")
    return dates


def validate_daily_arrays(dates: Iterable[Any], X: Any, R: Any,
                          row_count: Any, active_weight: Any,
                          date_weight_sums: Any | None = None) -> dict[str, Any]:
    
    _require_numpy()
    normalized_dates = _normalize_dates(dates)
    n = len(normalized_dates)
    X = np.asarray(X, dtype=float)
    R = np.asarray(R, dtype=float)
    row_count = np.asarray(row_count)
    active_weight = np.asarray(active_weight, dtype=float)
    if X.shape != (n, 12, 5) or R.shape != (n, 12, 5):
        raise ValueError("X/R must have axes [date,12,5]")
    if row_count.shape != (n, 12) or active_weight.shape != (n, 12):
        raise ValueError("row_count/active_weight must have axes [date,12]")
    if not all(np.isfinite(a).all() for a in (X, R, row_count, active_weight)):
        raise ValueError("NaN/nonfinite daily arrays are not structural zeros")
    if np.any(R < 0.0) or np.any(np.abs(X) > R + BOUND_TOL):
        raise ValueError("abs(X) exceeds R or R is negative")
    if np.any(X[:, :, 0] != 0.0) or np.any(R[:, :, 0] != 0.0):
        raise ValueError("dose zero must be structurally zero")
    if np.any(row_count < 0) or np.any(row_count != np.floor(row_count)):
        raise ValueError("row_count must be nonnegative integer support")
    if np.any(row_count.sum(axis=1) != ROWS_PER_COMPLETE_DATE):
        raise ValueError("every date must contain exactly 198 rows")
    if np.any(active_weight < 0.0) or np.any(active_weight > 1.0 + BOUND_TOL) \
            or np.any(active_weight.sum(axis=1) > 1.0 + BOUND_TOL):
        raise ValueError("invalid active design weights")
    if np.any(active_weight > row_count * ROW_WEIGHT + BOUND_TOL):
        raise ValueError("active weight exceeds the occupied row design weight")
    absent = row_count == 0
    if np.any(np.abs(X[absent]) > 0.0) or np.any(R[absent] > 0.0) \
            or np.any(active_weight[absent] > 0.0):
        raise ValueError("zero-occupancy cells must be structurally zero")
    if date_weight_sums is not None:
        sums = np.asarray(date_weight_sums, dtype=float)
        if sums.shape != (n,) or not np.isfinite(sums).all() \
                or not np.allclose(sums, 1.0, atol=1e-12, rtol=0.0):
            raise ValueError("complete-date weights must sum to one")
    return {
        "dates": normalized_dates,
        "X": X.copy(),
        "R": R.copy(),
        "row_count": row_count.astype(int, copy=True),
        "active_weight": active_weight.copy(),
    }


def build_daily_arrays(frame: Any) -> dict[str, Any]:
    
    _require_numpy()
    import pandas as pd  # lazy optional DataFrame dependency
    from cdr_replay import SCENARIOS, SEEDS  # also verifies the frozen 22x3 design

    required = [
        "target_date", "country", "scenario", "seed", "layer", "weight",
        "y_true", "y_pred_local", "direction", "q", "cap",
    ]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if frame[required].isna().any().any():
        raise ValueError("NA is never a structural zero")
    work = frame.copy()
    work["target_date"] = work.target_date.astype(str).str[:10]
    dates = _normalize_dates(work.target_date.unique())
    if set(work.country) != set(COUNTRIES) or set(work.scenario) != set(SCENARIOS) \
            or set(work.seed) != set(SEEDS):
        raise ValueError("complete 3-country x 22-scenario x 3-seed design required")
    key = ["target_date", "country", "scenario", "seed"]
    if work.duplicated(key).any():
        raise ValueError("duplicate country/scenario/seed row within a date")
    counts = work.groupby("target_date").size()
    if len(counts) != len(dates) or not (counts == ROWS_PER_COMPLETE_DATE).all():
        raise ValueError("missing rows/scenarios/seeds: 198 rows per date required")
    if len(work) != len(dates) * ROWS_PER_COMPLETE_DATE:
        raise ValueError("incomplete date design")
    if not set(work.layer).issubset(set(LAYERS)):
        raise ValueError("unregistered reliability layer")

    numeric = ["weight", "y_true", "y_pred_local", "direction", "q", "cap"]
    arrays = {name: work[name].to_numpy(dtype=float) for name in numeric}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("nonfinite row input")
    weight = arrays["weight"]
    if not np.allclose(weight, ROW_WEIGHT, atol=1e-12, rtol=0.0):
        raise ValueError("every original row weight must equal 1/198")
    q, cap, direction = arrays["q"], arrays["cap"], arrays["direction"]
    if np.any(q < 0.0) or np.any(q > 1.0) or np.any(cap < 0.0):
        raise ValueError("invalid q/cap")
    if np.any(np.abs(direction) > q * cap + 1e-9):
        raise ValueError("direction exceeds q/cap envelope")
    date_weight_sums = work.groupby("target_date").weight.sum().reindex(dates).to_numpy(dtype=float)

    n = len(dates)
    X = np.zeros((n, 12, 5), dtype=float)
    R = np.zeros_like(X)
    row_count = np.zeros((n, 12), dtype=int)
    active_weight = np.zeros((n, 12), dtype=float)
    date_lookup = {value: i for i, value in enumerate(dates)}
    date_index = work.target_date.map(date_lookup).to_numpy(dtype=int)
    layer_values = work.layer.to_numpy(dtype=str)
    y, local = arrays["y_true"], arrays["y_pred_local"]
    baseline = np.abs(y - local)
    active_row = (q > 0.0) & (np.abs(direction) > 1e-12)
    for i, layer in enumerate(LAYERS):
        mask = layer_values == layer
        row_count[:, i] = np.bincount(date_index[mask], minlength=n)
        active_weight[:, i] = np.bincount(
            date_index, weights=weight * mask * active_row, minlength=n
        )
        for j, dose in enumerate(DOSE_GRID):
            if dose == 0.0:
                continue
            paired = np.abs(y - local - dose * direction) - baseline
            X[:, i, j] = np.bincount(
                date_index, weights=weight * paired * mask, minlength=n
            )
            R[:, i, j] = np.bincount(
                date_index, weights=weight * dose * cap * q * mask, minlength=n
            )
    return validate_daily_arrays(
        dates, X, R, row_count, active_weight, date_weight_sums
    )


def signed_max_rank(B: int, level: float = QUANTILE_LEVEL) -> int:
    
    if B < 1 or not 0.0 < level < 1.0:
        raise ValueError("invalid bootstrap size/level")
    rank = math.ceil((B + 1) * level)
    if rank > B:
        raise ValueError("bootstrap B is too small for the requested order statistic")
    return rank


def cmb_indices(n_days: int, B: int, seed: int = SEED_PRIMARY,
                ell: int = DEFAULT_ELL) -> Any:
    
    _require_numpy()
    if n_days < 1 or B < 1 or ell < 1:
        raise ValueError("n_days/B/ell must be positive")
    rng = np.random.default_rng(seed)
    n_starts = (n_days + ell - 1) // ell
    starts = rng.integers(0, n_days, size=(B, n_starts))
    offsets = np.arange(ell)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_days
    return indices.reshape(B, n_starts * ell)[:, :n_days]


def signed_max_from_indices(X: Any, indices: Any,
                            chunk_size: int = DEFAULT_CHUNK) -> tuple[Any, Any]:
    
    _require_numpy()
    X = np.asarray(X, dtype=float)
    indices = np.asarray(indices, dtype=int)
    if X.ndim != 3 or X.shape[1:] != (12, 5):
        raise ValueError("X must have axes [date,12,5]")
    if indices.ndim != 2 or indices.shape[1] != X.shape[0]:
        raise ValueError("indices must have shape (B,n_days)")
    if chunk_size < 1 or np.any(indices < 0) or np.any(indices >= X.shape[0]):
        raise ValueError("invalid chunk or date index")
    if not np.isfinite(X).all():
        raise ValueError("nonfinite X")
    n = X.shape[0]
    positive = X[:, :, 1:].reshape(n, N_POSITIVE_CELLS)
    observed_mean = positive.mean(axis=0)
    B = indices.shape[0]
    M_S = np.empty(B, dtype=float)
    M_H = np.empty(B, dtype=float)
    for start in range(0, B, chunk_size):
        stop = min(B, start + chunk_size)
        # One date draw carries all 48 coordinates; chunking changes no RNG draws.
        mean_star = positive[indices[start:stop]].mean(axis=1)
        M_S[start:stop] = np.max(observed_mean[None, :] - mean_star, axis=1)
        M_H[start:stop] = np.max(mean_star - observed_mean[None, :], axis=1)
    return M_S, M_H


def summarize_signed_max(X: Any, M_S: Any, M_H: Any,
                         level: float = QUANTILE_LEVEL) -> dict[str, Any]:
    _require_numpy()
    X = np.asarray(X, dtype=float)
    M_S, M_H = np.asarray(M_S, dtype=float), np.asarray(M_H, dtype=float)
    if M_S.ndim != 1 or M_H.shape != M_S.shape:
        raise ValueError("signed-max arrays must both have shape (B,)")
    B = len(M_S)
    if not np.isfinite(M_S).all() or not np.isfinite(M_H).all():
        raise FloatingPointError("nonfinite bootstrap signed max")
    rank = signed_max_rank(B, level)
    q_safe = float(np.sort(M_S)[rank - 1])
    q_harm = float(np.sort(M_H)[rank - 1])
    if not math.isfinite(q_safe) or not math.isfinite(q_harm):
        raise FloatingPointError("nonfinite signed-max quantile")
    mean = X.mean(axis=0)
    U = mean + q_safe
    L = mean - q_harm
    U[:, 0] = L[:, 0] = 0.0
    return {
        "M_S": M_S.copy(), "M_H": M_H.copy(),
        "q_safe": q_safe, "q_harm": q_harm, "rank": rank,
        "mean": mean, "U": U, "L": L, "B": B, "level": level,
    }


def raw_signed_max_cmb(X: Any, B: int = DEFAULT_B,
                       seed: int = SEED_PRIMARY, ell: int = DEFAULT_ELL,
                       chunk_size: int = DEFAULT_CHUNK) -> dict[str, Any]:
    
    _require_numpy()
    X = np.asarray(X, dtype=float)
    indices = cmb_indices(X.shape[0], B, seed=seed, ell=ell)
    M_S, M_H = signed_max_from_indices(X, indices, chunk_size=chunk_size)
    result = summarize_signed_max(X, M_S, M_H)
    result.update({"seed": seed, "ell": ell, "chunk_size": chunk_size,
                   "method": "raw_signed_max_cmb", "dose_zero_in_max": False,
                   "n_days": int(X.shape[0])})
    return result


def newey_west_lrv(values: Any, lag: int = HAC_LAG) -> tuple[float, float]:
    
    _require_numpy()
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("HAC input must be a finite vector")
    n = len(values)
    centered = values - values.mean()
    gamma0 = float(centered @ centered / n)
    lrv = gamma0
    for ell in range(1, min(lag, n - 1) + 1):
        gamma = float(centered[ell:] @ centered[:-ell] / n)
        weight = 1.0 - ell / (lag + 1.0)
        lrv += 2.0 * weight * gamma
    return gamma0, float(lrv)


def hac_degeneracy(X: Any, lag: int = HAC_LAG) -> dict[str, Any]:
    
    _require_numpy()
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or X.shape[1:] != (12, 5) or not np.isfinite(X).all():
        raise ValueError("invalid X for HAC")
    gamma0 = np.zeros((12, 5), dtype=float)
    lrv = np.zeros_like(gamma0)
    degenerate = np.ones((12, 5), dtype=bool)  # dose zero is deterministic
    for h in range(12):
        for j in range(1, 5):
            g0, long_run = newey_west_lrv(X[:, h, j], lag=lag)
            gamma0[h, j], lrv[h, j] = g0, long_run
            tolerance = max(HAC_ABS_TOL, HAC_REL_TOL * max(g0, 1e-12))
            # Negative/near-zero LRV and constant nonzero series are no-reject.
            degenerate[h, j] = not math.isfinite(long_run) or long_run <= tolerance
    return {
        "gamma0": gamma0, "lrv": lrv, "degenerate": degenerate,
        "lag": lag, "absolute_tolerance": HAC_ABS_TOL,
        "relative_tolerance": HAC_REL_TOL,
        "all_positive_degenerate": bool(degenerate[:, 1:].all()),
        "diagnostic_only": True, "removed_from_raw_max": False,
    }


def fixed_sequence_with_degeneracy(ucb: dict[float, float], lcb: dict[float, float],
                                   degenerate: Iterable[bool],
                                   dose_grid: tuple[float, ...] = DOSE_GRID) -> dict[str, Any]:
    
    flags = list(degenerate)
    if len(flags) != len(dose_grid):
        raise ValueError("degeneracy mask must match dose grid")
    adjusted_u, adjusted_l = {0.0: 0.0}, {0.0: 0.0}
    for j, dose in enumerate(dose_grid[1:], start=1):
        if flags[j]:
            adjusted_u[dose], adjusted_l[dose] = math.inf, -math.inf
        else:
            adjusted_u[dose], adjusted_l[dose] = float(ucb[dose]), float(lcb[dose])
    return fixed_sequence_decisions(list(dose_grid), adjusted_u, adjusted_l, LAMBDA_MIN)


def _local_layers(reason: str) -> dict[str, dict[str, Any]]:
    return {
        layer: {
            "state": "no_decision", "reason_code": reason,
            "certified_dose": 0.0, "audit_failure": False,
            "safe_prefix": [], "harm_suffix": [],
            "max_safe_prefix": 0.0, "min_harm_suffix": None,
        }
        for layer in LAYERS
    }


def _occupied_blocks(row_count: Any, ell: int = DEFAULT_ELL) -> Any:
    n = row_count.shape[0]
    complete = n // ell
    if complete == 0:
        return np.zeros(12, dtype=int)
    used = row_count[:complete * ell]
    return (used.reshape(complete, ell, 12) > 0).any(axis=1).sum(axis=0)


def certify_cmb(daily: dict[str, Any], bootstrap: dict[str, Any] | None = None,
                B: int = DEFAULT_B, seed: int = SEED_PRIMARY,
                ell: int = DEFAULT_ELL, chunk_size: int = DEFAULT_CHUNK) -> dict[str, Any]:
    
    daily = validate_daily_arrays(**daily)
    try:
        if bootstrap is None:
            bootstrap = raw_signed_max_cmb(
                daily["X"], B=B, seed=seed, ell=ell, chunk_size=chunk_size
            )
        observed_mean = daily["X"].mean(axis=0)
        if bootstrap.get("method") != "raw_signed_max_cmb" \
                or int(bootstrap.get("n_days", -1)) != len(daily["dates"]) \
                or int(bootstrap.get("ell", -1)) != int(ell):
            raise ValueError("stale or incompatible bootstrap artifact")
        if np.asarray(bootstrap["mean"]).shape != (12, 5) \
                or not np.allclose(bootstrap["mean"], observed_mean, atol=1e-12, rtol=0.0):
            raise ValueError("bootstrap mean does not match daily arrays")
        q_safe, q_harm = float(bootstrap["q_safe"]), float(bootstrap["q_harm"])
        if not math.isfinite(q_safe) or not math.isfinite(q_harm) \
                or not np.isfinite(bootstrap["U"]).all() or not np.isfinite(bootstrap["L"]).all():
            raise FloatingPointError("nonfinite bootstrap bound")
        if not np.allclose(bootstrap["U"][:, 1:], observed_mean[:, 1:] + q_safe, atol=1e-12, rtol=0.0) \
                or not np.allclose(bootstrap["L"][:, 1:], observed_mean[:, 1:] - q_harm, atol=1e-12, rtol=0.0) \
                or not np.all(bootstrap["U"][:, 0] == 0.0) or not np.all(bootstrap["L"][:, 0] == 0.0):
            raise ValueError("bootstrap U/L identity mismatch")
    except (FloatingPointError, ValueError, KeyError, TypeError) as exc:
        return {
            "asymptotic": True, "distribution_free": False,
            "finite_sample": False, "anytime": False,
            "state": "numerically_unstable", "reason_code": "numerically_unstable",
            "layers": _local_layers("numerically_unstable"),
            "error": str(exc), "unit_local": True, "active_coverage": 0.0,
        }
    hac = hac_degeneracy(daily["X"], lag=HAC_LAG)
    base = {
        "asymptotic": True, "distribution_free": False,
        "finite_sample": False, "anytime": False,
        "method": "raw_signed_max_cmb", "ell": ell,
        "B": bootstrap["B"], "seed": bootstrap.get("seed", seed),
        "chunk_size": bootstrap.get("chunk_size", chunk_size),
        "rank": bootstrap["rank"], "q_safe": q_safe, "q_harm": q_harm,
        "dose_grid": list(DOSE_GRID), "layers": list(LAYERS),
        "max_coordinates": N_POSITIVE_CELLS,
        "n_days": len(daily["dates"]),
        "date_min": daily["dates"][0], "date_max": daily["dates"][-1],
        "degeneracy_removed_from_max": False,
        "support_removed_from_max": False,
        "hac_diagnostic_only": True,
    }
    if hac["all_positive_degenerate"]:
        return {
            **base, "state": "no_decision", "reason_code": "all_coordinates_degenerate",
            "layers": _local_layers("all_coordinates_degenerate"),
            "unit_local": True, "hac": hac, "active_coverage": 0.0,
            "U": bootstrap["U"], "L": bootstrap["L"],
        }

    rows = daily["row_count"].sum(axis=0)
    occupied_blocks = _occupied_blocks(daily["row_count"], ell=ell)
    output = {}
    for i, layer in enumerate(LAYERS):
        qualified = bool(rows[i] >= MIN_ROWS and occupied_blocks[i] >= MIN_OCCUPIED_BLOCKS)
        if not qualified:
            result = {
                "state": "insufficient", "reason_code": "insufficient_support",
                "certified_dose": 0.0, "audit_failure": False,
                "safe_prefix": [], "harm_suffix": [],
                "max_safe_prefix": 0.0, "min_harm_suffix": None,
            }
        else:
            ucb = {dose: float(bootstrap["U"][i, j]) for j, dose in enumerate(DOSE_GRID)}
            lcb = {dose: float(bootstrap["L"][i, j]) for j, dose in enumerate(DOSE_GRID)}
            result = fixed_sequence_with_degeneracy(
                ucb, lcb, hac["degenerate"][i], DOSE_GRID
            )
        result.update({
            "qualified_support": qualified, "occupied_rows": int(rows[i]),
            "occupied_blocks": int(occupied_blocks[i]),
            "degenerate_doses": [DOSE_GRID[j] for j in range(1, 5) if hac["degenerate"][i, j]],
            "active_weight": float(daily["active_weight"][:, i].mean()),
        })
        output[layer] = result
    active_coverage = float(sum(
        info["active_weight"] for info in output.values() if info["certified_dose"] > 0.0
    ))
    unit_local = all(info["certified_dose"] == 0.0 for info in output.values())
    return {
        **base, "state": "complete", "reason_code": None,
        "layers": output, "unit_local": unit_local, "hac": hac,
        "active_coverage": active_coverage,
        "any_safe": any(info["certified_dose"] > 0.0 for info in output.values()),
        "U": bootstrap["U"], "L": bootstrap["L"],
    }


def certificate_signature(certificate: dict[str, Any]) -> list[tuple[float, str]]:
    return [
        (float(certificate["layers"][layer]["certified_dose"]),
         str(certificate["layers"][layer]["reason_code"]))
        for layer in LAYERS
    ]


def two_seed_stability(primary: dict[str, Any], secondary: dict[str, Any],
                       tolerance: float = 0.02) -> dict[str, Any]:
    
    q_values = []
    for certificate, key in ((primary, "q_safe"), (primary, "q_harm"),
                             (secondary, "q_safe"), (secondary, "q_harm")):
        try:
            q_values.append(float(certificate[key]))
        except (KeyError, TypeError, ValueError):
            q_values.append(math.nan)
    q_safe_primary, q_harm_primary, q_safe_secondary, q_harm_secondary = q_values
    denominator_safe = max(1e-6, abs(q_safe_primary))
    denominator_harm = max(1e-6, abs(q_harm_primary))
    safe_difference = abs(q_safe_secondary - q_safe_primary) / denominator_safe
    harm_difference = abs(q_harm_secondary - q_harm_primary) / denominator_harm
    primary_signature = certificate_signature(primary)
    secondary_signature = certificate_signature(secondary)
    decisions_match = primary_signature == secondary_signature
    finite = all(math.isfinite(x) for x in (
        q_safe_primary, q_harm_primary, q_safe_secondary, q_harm_secondary,
        safe_difference, harm_difference,
    ))
    stable = bool(finite and safe_difference <= tolerance and harm_difference <= tolerance
                  and decisions_match)
    return {
        "stable": stable, "tolerance": tolerance,
        "q_safe_relative_difference": safe_difference,
        "q_harm_relative_difference": harm_difference,
        "decisions_match": decisions_match,
        "primary_signature": primary_signature,
        "secondary_signature": secondary_signature,
    }


def stabilize_two_seed_certificates(primary: dict[str, Any], secondary: dict[str, Any],
                                    tolerance: float = 0.02) -> dict[str, Any]:
    
    stability = two_seed_stability(primary, secondary, tolerance=tolerance)
    output = copy.deepcopy(primary)
    output["numerical_stability"] = stability
    if stability["stable"]:
        output["numerically_stable"] = True
        return output
    output["layers"] = _local_layers("numerically_unstable")
    output["state"] = output["reason_code"] = "numerically_unstable"
    output["active_coverage"] = 0.0
    output["any_safe"] = False
    output["unit_local"] = output["numerically_stable"] = True
    output["numerically_stable"] = False
    return output


def certify_two_seeds(daily: dict[str, Any], B: int = DEFAULT_B,
                      ell: int = DEFAULT_ELL, chunk_size: int = DEFAULT_CHUNK) -> dict[str, Any]:
    primary = certify_cmb(
        daily, B=B, seed=SEED_PRIMARY, ell=ell, chunk_size=chunk_size
    )
    secondary = certify_cmb(
        daily, B=B, seed=SEED_SECONDARY, ell=ell, chunk_size=chunk_size
    )
    return stabilize_two_seed_certificates(primary, secondary)


def studentized_cmb_ablation(*args: Any, **kwargs: Any) -> None:
    
    raise NotImplementedError(
        "studentized CMB ablation not implemented; raw signed-max is the main method"
    )
