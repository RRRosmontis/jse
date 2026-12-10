
from __future__ import annotations

from math import comb, exp, floor, isfinite, log, sqrt
from statistics import fmean

try:
    from scipy.special import bdtr as _scipy_bdtr
except ModuleNotFoundError:
    _scipy_bdtr = None

EPS = 1e-12


def binomial_cdf(k: int, n: int, p: float) -> float:
    if n < 1 or not 0 <= k < n or not 0 <= p <= 1:
        raise ValueError("binomial domain")
    if _scipy_bdtr is not None:
        return float(_scipy_bdtr(k, n, p))
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    term = (1.0 - p) ** n
    total = term
    for j in range(k):
        term *= (n - j) / (j + 1) * p / (1.0 - p)
        total += term
    return min(1.0, max(0.0, total))


def bentkus_normalized_ucb(sum_y: float, k: int, alpha: float) -> float:
    if k < 1 or not 0.0 < alpha < 1.0 or not isfinite(sum_y):
        raise ValueError("invalid Bentkus inputs")
    if sum_y < -1e-9 or sum_y > k + 1e-9:
        raise ValueError("normalized sum outside [0,K]")
    sum_y = min(float(k), max(0.0, sum_y))
    k_floor = min(k, max(0, floor(sum_y + 1e-12)))
    if k_floor >= k:
        return 1.0
    target = alpha / exp(1.0)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if binomial_cdf(k_floor, k, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _validate_bounded(values, lower, upper, alpha):
    if not values or len(values) != len(lower) or len(values) != len(upper):
        raise ValueError("bounded arrays need equal nonzero lengths")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha outside (0,1)")
    if not all(isfinite(float(x)) for x in (*values, *lower, *upper)):
        raise ValueError("nonfinite bounds")
    if any(a > b or x < a - 1e-9 or x > b + 1e-9 for x, a, b in zip(values, lower, upper)):
        raise ValueError("value outside frozen bounds")


def bentkus_ucb(values: list[float], lower: list[float], upper: list[float], alpha: float) -> dict:
    
    _validate_bounded(values, lower, upper, alpha)
    k = len(values)
    ranges = [b - a for a, b in zip(lower, upper)]
    common = max(ranges)
    mean = fmean(values)
    if common <= EPS:
        ucb = mean
        normalized_u = None
        sum_y = 0.0
        k_floor = 0
    else:
        sum_y = sum((x - a) / common for x, a in zip(values, lower))
        normalized_u = bentkus_normalized_ucb(sum_y, k, alpha)
        ucb = common * normalized_u + fmean(lower)
        k_floor = min(k, max(0, floor(sum_y + 1e-12)))
    return {"mean": mean, "ucb": ucb, "width": ucb - mean, "alpha": alpha,
            "k": k, "common_range": common, "sum_y": sum_y,
            "floor_sum_y": k_floor, "normalized_ucb": normalized_u,
            "ucb_type": "bentkus"}


def bentkus_lcb(values: list[float], lower: list[float], upper: list[float], alpha: float) -> dict:
    
    _validate_bounded(values, lower, upper, alpha)
    reflected = bentkus_ucb([-x for x in values], [-b for b in upper], [-a for a in lower], alpha)
    lcb = -reflected["ucb"]
    return {"mean": fmean(values), "lcb": lcb, "width": fmean(values) - lcb,
            "alpha": alpha, "k": len(values), "common_range": reflected["common_range"],
            "reflected_ucb": reflected["ucb"], "lcb_type": "bentkus_reflected"}


def fixed_sequence_decisions(dose_grid: list[float], ucb: dict[float, float],
                             lcb: dict[float, float], lambda_min: float = .25) -> dict:
    positive = sorted(x for x in dose_grid if x > 0)
    safe_prefix, safe_reached = [], []
    for dose in positive:
        safe_reached.append(dose)
        if ucb[dose] <= 0.0:
            safe_prefix.append(dose)
        else:
            break
    harm_suffix, harm_reached = [], []
    for dose in reversed(positive):
        harm_reached.append(dose)
        if lcb[dose] > 0.0:
            harm_suffix.append(dose)
        else:
            break
    harm_suffix.sort()
    max_safe = max(safe_prefix) if safe_prefix else 0.0
    min_harm = min(harm_suffix) if harm_suffix else None
    conflict = bool(safe_prefix and harm_suffix and max_safe >= min_harm)
    if conflict:
        state, reason, deployed = "audit_failure", "audit_failure", 0.0
    elif max_safe >= lambda_min:
        state, reason, deployed = "safe", "now_fuse", max_safe
    elif not safe_prefix and min_harm is not None and min_harm <= lambda_min + EPS:
        state, reason, deployed = "harmful", "stop_exact_fusion", 0.0
    elif harm_suffix:
        state, reason, deployed = "insufficient", "high_dose_harm_only", 0.0
    else:
        state, reason, deployed = "insufficient", "insufficient_evidence", 0.0
    return {"safe_prefix": safe_prefix, "harm_suffix": harm_suffix,
            "safe_sequence_reached": safe_reached, "harm_sequence_reached": harm_reached,
            "max_safe_prefix": max_safe, "min_harm_suffix": min_harm,
            "state": state, "reason_code": reason, "certified_dose": deployed,
            "audit_failure": conflict}


def _selection_weights(layers, selection_design, delta):
    eligible = [h for h in layers
                if selection_design[h]["occupied_days"] >= 30 and selection_design[h]["rows"] >= 100]
    denominator = sum(sqrt(selection_design[h]["occupied_days"]) for h in eligible)
    weights = {h: (delta * sqrt(selection_design[h]["occupied_days"]) / denominator if h in eligible else 0.0)
               for h in layers}
    return eligible, weights


def certify_tri_state(block_data: dict, layers: list[str], dose_grid: list[float],
                      selection_design: dict[str, dict], delta_safe: float = .05,
                      delta_harm: float = .05, lambda_min: float = .25,
                      min_rows: int = 100, min_occupied_blocks: int = 5) -> dict:
    if dose_grid[0] != 0 or any(b <= a for a, b in zip(dose_grid, dose_grid[1:])):
        raise ValueError("grid must start at zero and be increasing")
    if lambda_min not in dose_grid or lambda_min <= 0:
        raise ValueError("lambda_min must be a positive grid point")
    if set(selection_design) != set(layers):
        raise ValueError("selection design must exactly match layers")
    eligible_safe, alpha_safe = _selection_weights(layers, selection_design, delta_safe)
    eligible_harm, alpha_harm = _selection_weights(layers, selection_design, delta_harm)
    if eligible_safe != eligible_harm:
        raise AssertionError("safe/harm frozen family mismatch")
    output, diagnostics = {}, []
    for h in layers:
        occ = block_data["occupancy"][h]
        in_family = h in eligible_safe
        qualified = in_family and occ["rows"] >= min_rows and occ["occupied_blocks"] >= min_occupied_blocks
        if not in_family:
            result = {"state": "insufficient", "reason_code": "out_of_frozen_family",
                      "certified_dose": 0.0, "audit_failure": False, "safe_prefix": [],
                      "harm_suffix": [], "max_safe_prefix": 0.0, "min_harm_suffix": None}
        elif not qualified:
            result = {"state": "insufficient", "reason_code": "insufficient_new_period_support",
                      "certified_dose": 0.0, "audit_failure": False, "safe_prefix": [],
                      "harm_suffix": [], "max_safe_prefix": 0.0, "min_harm_suffix": None}
        else:
            ucb, lcb, raw_by_dose = {}, {}, {}
            for dose in dose_grid:
                if dose == 0:
                    ucb[dose], lcb[dose] = 0.0, 0.0
                    continue
                raw = block_data["cells"][(h, dose)]
                values = [x["value"] for x in raw]
                radii = [x["half_radius"] for x in raw]
                lower, upper = [-r for r in radii], radii
                ub = bentkus_ucb(values, lower, upper, alpha_safe[h])
                lb = bentkus_lcb(values, lower, upper, alpha_harm[h])
                ucb[dose], lcb[dose] = ub["ucb"], lb["lcb"]
                raw_by_dose[dose] = (ub, lb)
            result = fixed_sequence_decisions(dose_grid, ucb, lcb, lambda_min)
            for dose in dose_grid[1:]:
                ub, lb = raw_by_dose[dose]
                diagnostics.append({"layer": h, "dose": dose, "mean": ub["mean"],
                                    "ucb": ub["ucb"], "lcb": lb["lcb"],
                                    "alpha_safe": alpha_safe[h], "alpha_harm": alpha_harm[h],
                                    "safe_sequence_reached": dose in result["safe_sequence_reached"],
                                    "harm_sequence_reached": dose in result["harm_sequence_reached"],
                                    "gate_certified_safe": dose in result["safe_prefix"],
                                    "gate_certified_harm": dose in result["harm_suffix"],
                                    "pointwise_only": True, "simultaneous_curve": False,
                                    "affects_deployment": False})
        result.update({"eligible_frozen_family": in_family, "qualified_new_period": qualified,
                       "occupied_rows": occ["rows"], "occupied_blocks": occ["occupied_blocks"],
                       "selection_occupied_days": selection_design[h]["occupied_days"],
                       "alpha_safe": alpha_safe[h], "alpha_harm": alpha_harm[h],
                       "safe_min": lambda_min, "harm_min": lambda_min})
        output[h] = result
    return {"layers": output, "diagnostics": diagnostics, "dose_grid": list(dose_grid),
            "lambda_min": lambda_min, "frozen_eligible_layers": eligible_safe,
            "delta_safe": delta_safe, "delta_harm": delta_harm,
            "delta_safe_allocated": sum(alpha_safe.values()),
            "delta_harm_allocated": sum(alpha_harm.values()),
            "alpha_safe_by_layer": alpha_safe, "alpha_harm_by_layer": alpha_harm,
            "joint_guarantee": "P(no safe mis-certification and no harm mis-certification)>=0.90; each branch separately>=0.95",
            "diagnostic_status": "nominal pointwise only; not simultaneous; never changes deployment",
            "time_protocol": "one frozen final K and one calibration look; no anytime or repeated-K claim"}


def deploy_v2_row(row: dict, certificate: dict, revoked_layers: set[str] | None = None) -> dict:
    h = row["layer"]
    revoked_layers = revoked_layers or set()
    info = certificate["layers"].get(h)
    dose = 0.0 if info is None else info["certified_dose"]
    if h in revoked_layers:
        dose, reason = 0.0, "revoked"
    elif info is None:
        reason = "unseen_layer"
    elif row["q"] <= 0:
        reason = "no_cross_border_observation"
    else:
        reason = info["reason_code"]
    effective = dose if row["q"] > 0 else 0.0
    return {"prediction": row["local"] + effective * row["direction"],
            "certified_dose": dose, "effective_dose": effective,
            "reason_code": reason,
            "fusion_mode": "local" if effective == 0 else ("partial" if effective < 1 else "full")}
