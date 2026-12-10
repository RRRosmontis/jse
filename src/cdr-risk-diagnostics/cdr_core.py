
from __future__ import annotations

from datetime import date
from math import exp, isfinite, log, sqrt
from statistics import fmean

EPS = 1e-12


def _finite(*values: float) -> None:
    if not all(isfinite(float(x)) for x in values):
        raise ValueError("non-finite numeric input")


def reliability_bin(missing_ratio: float, recency: float) -> int:
    _finite(missing_ratio, recency)
    if not 0.0 <= missing_ratio <= 1.0 or not 0.0 <= recency <= 28.0:
        raise ValueError("reliability coordinates outside frozen ranges")
    return 2 * int(missing_ratio > 0.1) + int(recency > 0.0)


def reliability_q(missing_ratio: float, recency: float, beta_missing: float,
                  beta_recency: float, component: str = "full") -> float:
    
    _finite(missing_ratio, recency, beta_missing, beta_recency)
    if min(beta_missing, beta_recency) < 0.0:
        raise ValueError("negative reliability coefficient")
    reliability_bin(missing_ratio, recency)
    if missing_ratio >= 1.0 or recency >= 28.0:
        return 0.0
    if component == "full":
        bm, br = beta_missing, beta_recency
    elif component == "missing_only":
        bm, br = beta_missing, 0.0
    elif component == "recency_only":
        bm, br = 0.0, beta_recency
    elif component == "none":
        bm, br = 0.0, 0.0
    else:
        raise ValueError(f"unknown q component: {component}")
    return exp(-bm * missing_ratio - br * recency / 28.0)


def freeze_direction(local: float, cross: float, alpha_base: float,
                     q: float, cap: float) -> float:
    _finite(local, cross, alpha_base, q, cap)
    if not 0.0 <= alpha_base <= 1.0 or not 0.0 <= q <= 1.0 or cap <= 0.0:
        raise ValueError("invalid alpha, q, or cap")
    raw = alpha_base * (cross - local)
    return q * max(-cap, min(cap, raw))


def paired_loss(y: float, local: float, direction: float, dose: float) -> float:
    _finite(y, local, direction, dose)
    if not 0.0 <= dose <= 1.0:
        raise ValueError("dose outside [0,1]")
    return abs(y - local - dose * direction) - abs(y - local)


def hoeffding_ucb(values: list[float], half_radii: list[float], epsilon: float) -> dict:
    
    if len(values) != len(half_radii) or not values:
        raise ValueError("values/radii must have equal nonzero length")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon outside (0,1)")
    _finite(*values, *half_radii, epsilon)
    if any(r < 0.0 for r in half_radii):
        raise ValueError("negative radius")
    if any(abs(v) > r + EPS for v, r in zip(values, half_radii)):
        raise ValueError("observed block value exceeds its frozen bound")
    k = len(values)
    mean = fmean(values)
    width = sqrt(2.0 * log(1.0 / epsilon) * sum(r * r for r in half_radii)) / k
    return {"mean": mean, "width": width, "ucb": mean + width,
            "epsilon": epsilon, "k": k, "ucb_type": "hoeffding"}


def empirical_bernstein_ucb(values: list[float], common_half_range: float,
                            epsilon: float) -> dict:
    
    if len(values) < 2:
        raise ValueError("empirical Bernstein requires K>=2")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon outside (0,1)")
    _finite(*values, common_half_range, epsilon)
    if common_half_range < 0.0:
        raise ValueError("negative common range")
    if any(abs(v) > common_half_range + EPS for v in values):
        raise ValueError("observed block value exceeds common bound")
    k = len(values)
    mean = fmean(values)
    variance = sum((v - mean) ** 2 for v in values) / (k - 1)
    radius = 2.0 * common_half_range
    log_term = log(2.0 / epsilon)
    first = sqrt(2.0 * variance * log_term / k)
    second = 7.0 * radius * log_term / (3.0 * (k - 1))
    return {"mean": mean, "width": first + second, "ucb": mean + first + second,
            "variance": variance, "common_half_range": common_half_range,
            "epsilon": epsilon, "k": k, "ucb_type": "empirical_bernstein"}


def _parse_date(value: str) -> date:
    return date.fromisoformat(str(value)[:10])


def _validate_grid(dose_grid: list[float]) -> None:
    if not dose_grid or dose_grid[0] != 0.0:
        raise ValueError("dose grid must start at zero")
    if any(not isfinite(x) or not 0.0 <= x <= 1.0 for x in dose_grid):
        raise ValueError("dose grid outside [0,1]")
    if any(b <= a for a, b in zip(dose_grid, dose_grid[1:])):
        raise ValueError("dose grid must be strictly increasing")


def build_layer_blocks(rows: list[dict], layers: list[str], dose_grid: list[float],
                       caps: dict[str, float], block_days: int = 14) -> dict:
    
    if block_days < 1 or not layers or len(set(layers)) != len(layers):
        raise ValueError("invalid block/layer design")
    _validate_grid(dose_grid)
    if set(caps) != set(layers) or any(not isfinite(caps[h]) or caps[h] <= 0 for h in layers):
        raise ValueError("caps must be finite, positive, and exactly match layers")
    if not rows:
        raise ValueError("no calibration rows")
    dates = sorted({_parse_date(row["date"]) for row in rows})
    for previous, current in zip(dates, dates[1:]):
        if (current - previous).days != 1:
            raise ValueError("calibration calendar has missing dates")
    by_date = {day: [] for day in dates}
    for original in rows:
        row = dict(original)
        day = _parse_date(row["date"])
        if row["layer"] not in layers:
            raise ValueError(f"unregistered layer: {row['layer']}")
        _finite(row["y"], row["local"], row["direction"], row["q"], row["weight"])
        if not 0.0 <= row["q"] <= 1.0 or row["weight"] <= 0.0:
            raise ValueError("invalid q or design weight")
        if abs(row["direction"]) > caps[row["layer"]] * row["q"] + 1e-9:
            raise ValueError("direction violates layer cap*q bound")
        row["_date"] = day
        by_date[day].append(row)
    for day, group in by_date.items():
        if abs(sum(row["weight"] for row in group) - 1.0) > 1e-8:
            raise ValueError(f"design weights do not sum to one on {day}")
    k = len(dates) // block_days
    if k < 1:
        raise ValueError("no complete macroblock")
    used_dates = dates[:k * block_days]
    tail = dates[k * block_days:]
    blocks = [used_dates[i * block_days:(i + 1) * block_days] for i in range(k)]
    cells = {(h, dose): [] for h in layers for dose in dose_grid}
    occupancy = {h: {"rows": 0, "occupied_blocks": 0} for h in layers}
    for h in layers:
        cap = caps[h]
        for block in blocks:
            block_rows = [row for day in block for row in by_date[day]]
            layer_rows = [row for row in block_rows if row["layer"] == h]
            occupancy[h]["rows"] += len(layer_rows)
            occupancy[h]["occupied_blocks"] += int(bool(layer_rows))
            weighted_q = sum(row["weight"] * row["q"] for row in layer_rows) / block_days
            for dose in dose_grid:
                if dose == 0.0:
                    value, half_radius = 0.0, 0.0
                else:
                    value = sum(row["weight"] * paired_loss(
                        row["y"], row["local"], row["direction"], dose)
                        for row in layer_rows) / block_days
                    half_radius = dose * cap * weighted_q
                if abs(value) > half_radius + 1e-8:
                    raise AssertionError("constructed loss exceeds frozen radius")
                cells[(h, dose)].append({"value": value, "half_radius": half_radius})
    return {"cells": cells, "occupancy": occupancy, "blocks": blocks,
            "used_dates": used_dates, "excluded_tail": tail, "block_days": block_days}


def certify_doses(block_data: dict, layers: list[str], dose_grid: list[float],
                  delta: float = 0.05, ucb_type: str = "hoeffding",
                  min_rows: int = 100, min_occupied_blocks: int = 5) -> dict:
    
    _validate_grid(dose_grid)
    if not 0.0 < delta < 1.0 or min_rows < 1 or min_occupied_blocks < 0:
        raise ValueError("invalid delta/support settings")
    if ucb_type not in ("hoeffding", "empirical_bernstein"):
        raise ValueError("unknown UCB")
    positive = [x for x in dose_grid if x > 0.0]
    epsilon = delta / (len(layers) * len(positive)) if positive else delta
    output_layers = {}
    all_cells = []
    for h in layers:
        occ = block_data["occupancy"][h]
        eligible = occ["rows"] >= min_rows and occ["occupied_blocks"] >= min_occupied_blocks
        dose_results = [{"dose": 0.0, "mean": 0.0, "width": 0.0, "ucb": 0.0,
                         "epsilon": None, "k": len(block_data["blocks"]),
                         "ucb_type": "deterministic_zero", "passed": True}]
        if eligible:
            for dose in positive:
                raw = block_data["cells"][(h, dose)]
                values = [x["value"] for x in raw]
                radii = [x["half_radius"] for x in raw]
                if ucb_type == "hoeffding":
                    result = hoeffding_ucb(values, radii, epsilon)
                else:
                    result = empirical_bernstein_ucb(values, max(radii), epsilon)
                result.update({"dose": dose, "passed": result["ucb"] <= 0.0})
                dose_results.append(result)
        passed = [x["dose"] for x in dose_results if x["passed"]]
        selected = max(passed) if eligible and passed else 0.0
        reason = "certified" if selected > 0 else ("local_no_positive_certificate" if eligible else "local_insufficient_support")
        if not eligible:
            reason = "local_unseen" if occ["rows"] == 0 else "local_insufficient_support"
        output_layers[h] = {
            "eligible": eligible, "occupied_rows": occ["rows"],
            "occupied_blocks": occ["occupied_blocks"], "certified_dose": selected,
            "fallback_reason": None if selected > 0 else reason,
            "dose_results": dose_results,
        }
        for result in dose_results:
            all_cells.append({"layer": h, "eligible": eligible, **result})
    return {"layers": output_layers, "cells": all_cells, "dose_grid": list(dose_grid),
            "delta": delta, "epsilon_per_cell": epsilon, "delta_allocated": epsilon * len(layers) * len(positive),
            "ucb_type": ucb_type, "block_days": block_data["block_days"],
            "k_blocks": len(block_data["blocks"]),
            "excluded_tail": [x.isoformat() for x in block_data["excluded_tail"]],
            "guarantee": "expected paired excess MAE under stable layer-conditional risks and valid independent-block UCB"}


def deploy_row(row: dict, certificate: dict, revoked_layers: set[str] | None = None) -> dict:
    
    revoked_layers = revoked_layers or set()
    h = row["layer"]
    layer = certificate["layers"].get(h)
    certified = 0.0 if layer is None else float(layer["certified_dose"])
    if h in revoked_layers:
        certified, reason = 0.0, "revoked"
    elif layer is None:
        reason = "unseen_layer"
    elif row["q"] <= 0.0:
        reason = "no_cross_border_observation"
    elif certified <= 0.0:
        reason = layer["fallback_reason"] or "local_no_positive_certificate"
    else:
        reason = None
    effective = certified if row["q"] > 0.0 else 0.0
    prediction = row["local"] + effective * row["direction"]
    return {"prediction": prediction, "certified_dose": certified,
            "effective_dose": effective, "fallback_reason": reason,
            "fusion_mode": "local" if effective == 0.0 else ("partial" if effective < 1.0 else "full")}


class RevocableDoseMap:
    

    def __init__(self, certificate: dict):
        self.certificate = certificate
        self.revoked: dict[str, str] = {}

    def revoke(self, layer: str, reason: str) -> None:
        self.revoked[layer] = str(reason)

    def predict(self, row: dict) -> dict:
        return deploy_row(row, self.certificate, set(self.revoked))
