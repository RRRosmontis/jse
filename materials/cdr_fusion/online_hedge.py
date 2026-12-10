
from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

EXPERTS = ("local", "direct_C", "fixed_R_02", "pressure_fixed_alpha", "mono")
COUNTRIES = ("BEL", "DEU", "FRA")
SEEDS = (11, 22, 33)
EXPECTED_DAILY_ROWS = 198


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False).encode()).hexdigest()


def expert_predictions(local: float, cross: float, missing: float, recency: float,
                       gates: dict) -> dict[str, float]:
    values = [local, cross, missing, recency]
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError("nonfinite expert input")
    base = float(gates["alpha_base_02"])
    fixed = float(gates["pressure_fixed_alpha"])
    bm, br = float(gates["beta_missing"]), float(gates["beta_recency"])
    if not 0 <= base <= 1 or not 0 <= fixed <= 1 or min(bm, br) < 0:
        raise ValueError("invalid frozen gates")
    diff = cross-local
    mono_alpha = base*math.exp(-bm*missing-br*recency/28.0)
    return {"local": local, "direct_C": cross,
            "fixed_R_02": local+base*diff,
            "pressure_fixed_alpha": local+fixed*diff,
            "mono": local+mono_alpha*diff}


def daily_expert_losses(rows: list[dict]) -> dict[str, float]:
    
    if len(rows) != EXPECTED_DAILY_ROWS:
        raise ValueError("each date requires exactly 198 rows")
    keys = set()
    sums = {expert: 0.0 for expert in EXPERTS}
    for row in rows:
        key = (row["country"], str(row["scenario"]), int(row["seed"]))
        if key in keys:
            raise ValueError("duplicate country/scenario/seed row")
        keys.add(key)
        if key[0] not in COUNTRIES or key[2] not in SEEDS:
            raise ValueError("unexpected country or training seed")
        y = float(row["y_true"])
        if not math.isfinite(y):
            raise ValueError("nonfinite label")
        for expert in EXPERTS:
            prediction = float(row[f"pred__{expert}"])
            if not math.isfinite(prediction):
                raise ValueError("nonfinite expert prediction")
            sums[expert] += abs(prediction-y)
    if len(keys) != EXPECTED_DAILY_ROWS or len({k[1] for k in keys}) != 22:
        raise ValueError("incomplete 3x22x3 design")
    return {expert: total/EXPECTED_DAILY_ROWS for expert, total in sums.items()}


def combine_rows(rows: list[dict], weights: dict[str, float],
                 require_label_free: bool = True) -> list[dict]:
    _validate_weights(weights)
    output = []
    for row in rows:
        if require_label_free and "y_true" in row:
            raise ValueError("frozen test prediction must be label-free")
        value = sum(weights[e]*float(row[f"pred__{e}"]) for e in EXPERTS)
        output.append({k: v for k, v in row.items() if k != "y_true"} |
                      {"pred__online_hedge": value})
    return output


def _validate_weights(weights: dict[str, float]) -> None:
    if set(weights) != set(EXPERTS) or any(not math.isfinite(weights[e]) or weights[e] < 0 for e in EXPERTS):
        raise ValueError("invalid expert weights")
    if abs(sum(weights.values())-1.0) > 1e-10:
        raise ValueError("weights do not sum to one")


def _validate_day_order(days: list[dict]) -> None:
    dates = [str(day["date"]) for day in days]
    if not dates or len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError("calibration days must be unique and chronologically sorted")


class HedgeLearner:
    def __init__(self, horizon: int, loss_scale: float, experts: tuple[str, ...] = EXPERTS):
        if experts != EXPERTS:
            raise ValueError("the comparator expert roster is frozen")
        if horizon < 1 or not math.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError("invalid horizon/loss scale")
        self.horizon, self.loss_scale = int(horizon), float(loss_scale)
        self.eta = math.sqrt(8*math.log(len(experts))/horizon)
        self.weights = {expert: 1/len(experts) for expert in experts}
        self.access_log = []

    def predict_value(self, predictions: dict[str, float]) -> float:
        if set(predictions) != set(EXPERTS):
            raise ValueError("expert prediction roster mismatch")
        return sum(self.weights[e]*float(predictions[e]) for e in EXPERTS)

    def update(self, losses: dict[str, float], label_date: str, read_at: str) -> None:
        if set(losses) != set(EXPERTS):
            raise ValueError("expert loss roster mismatch")
        multipliers = {}
        for expert in EXPERTS:
            loss = float(losses[expert])
            if not math.isfinite(loss) or loss < 0:
                raise ValueError("invalid expert loss")
            normalized = min(1.0, max(0.0, loss/self.loss_scale))
            multipliers[expert] = math.exp(-self.eta*normalized)
        denominator = sum(self.weights[e]*multipliers[e] for e in EXPERTS)
        self.weights = {e: self.weights[e]*multipliers[e]/denominator for e in EXPERTS}
        self.access_log.append({"label_date": str(label_date), "read_at": str(read_at)})

    def run_calibration(self, days: list[dict]) -> dict:
        
        _validate_day_order(days)
        history = []
        for i, day in enumerate(days):
            date = str(day["date"])
            weights_before = dict(self.weights)
            losses = daily_expert_losses(day["rows"])
            history.append({"date": date, "weights_before_label": weights_before,
                            "losses_after_prediction": losses})
            self.update(losses, date, date)
        return {"weights_history": history, "frozen_weights": dict(self.weights),
                "eta": self.eta, "loss_scale": self.loss_scale,
                "labels_access_log": list(self.access_log),
                "test_labels_used": False, "prelabel_eligible": True,
                "weights_sha256": sha256_json(self.weights)}

    def run_prequential(self, days: list[dict], audit_lag: int = 1) -> dict:
        
        if audit_lag < 1:
            raise ValueError("prequential audit lag must be at least one day")
        _validate_day_order(days)
        pending, history = {}, []
        self.access_log = []
        for i, day in enumerate(days):
            date = str(day["date"])
            if i in pending:
                old_date, old_losses = pending.pop(i)
                self.update(old_losses, old_date, date)
            weights_before = dict(self.weights)
            predictions = combine_rows(day["rows"], weights_before, require_label_free=False)
            losses = daily_expert_losses(day["rows"])
            pending[i+audit_lag] = (date, losses)
            history.append({"date": date, "weights_before_prediction": weights_before,
                            "predictions": predictions,
                            "losses_computed_after_prediction": losses})
        return {"history": history, "final_weights": dict(self.weights),
                "audit_lag": audit_lag, "labels_access_log": list(self.access_log),
                "pending_labels_not_read": [v[0] for v in pending.values()],
                "prelabel_eligible": False, "test_labels_used": bool(self.access_log),
                "weights_sha256": sha256_json(self.weights)}


def loss_scale_from_selection(values: Iterable[float], quantile: float = .9) -> float:
    values = sorted(float(x) for x in values)
    if not values or not 0 < quantile < 1 or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("invalid selection losses")
    position = quantile*(len(values)-1)
    lower = int(math.floor(position)); upper = int(math.ceil(position))
    result = values[lower] + (position-lower)*(values[upper]-values[lower])
    if result <= 0:
        raise ValueError("zero selection loss scale")
    return result
