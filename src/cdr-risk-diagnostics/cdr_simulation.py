#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
except ModuleNotFoundError:  # Defaults and pure-standard-library tests remain usable.
    np = None

DEFAULT_REPETITIONS = 1000
DEFAULT_SEED = 20261122
DEFAULT_OUTPUT = "cdr_simulation_results.json"
DEFAULT_BATCH_SIZE = 100
DELTA = 0.05
DOSE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
BINARY_GRID = (0.0, 1.0)
ALPHA_GRID = tuple(i / 10.0 for i in range(11))
Q = (1.0, 0.8, 0.5, 0.25, 0.7)  # Fifth state is used only by unseen_state.
GAMMA = (0.9, 0.6, 0.25, -0.6, 0.8)
SCALE = 1.0
N_BASE_STATES = 4
N_SCENARIOS = 4
BLOCK_DAYS = 14
CALIBRATION_DAYS = 364
N_CALIBRATION_BLOCKS = 26
MIN_ROWS = 20
MIN_BLOCKS = 3
SELECTION_DAYS = 364
TEST_DAYS = 364
REPEATED_CALIBRATION_LOOKS = 5
RISK_TOL = 1e-12

CONDITIONS = (
    "independent_stationary",
    "state_occupancy_drift",
    "unseen_state",
    "heavy_tail",
    "weak_serial_dependence",
    "mnar_stable",
    "mnar_conditional_shift",
    "conditional_sign_flip_no_revocation",
    "conditional_sign_flip_delayed_revocation",
    "multiple_selection_candidates",
    "repeated_recalibration_invalid",
)
METHODS = (
    "CDR-H",
    "CDR-EB",
    "binary-H",
    "no_UCB",
    "no_multiplicity_invalid",
    "global_certificate",
    "day_level_invalid",
    "fixed_R",
    "mono",
    "direct_C",
    "local",
    "no_cap_empirical_bound_invalid",
)
CERTIFICATE_METHODS = frozenset({
    "CDR-H", "CDR-EB", "binary-H", "no_UCB",
    "no_multiplicity_invalid", "global_certificate", "day_level_invalid",
    "no_cap_empirical_bound_invalid",
})
NOMINALLY_VALID_METHODS = frozenset({"CDR-H", "CDR-EB", "binary-H"})
CAPPED_METHODS = frozenset(set(METHODS) - {"direct_C", "no_cap_empirical_bound_invalid", "local"})

BASE_STATE_PROBS = (0.4, 0.3, 0.2, 0.1)
DRIFT_STATE_PROBS = (0.1, 0.2, 0.3, 0.4)
UNSEEN_STATE_PROBS = (0.34, 0.255, 0.17, 0.085, 0.15)
BASE_E = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
BASE_E_PROBS = (0.05, 0.15, 0.20, 0.20, 0.20, 0.15, 0.05)
BASE_NOISE = (-2.0, -0.5, 0.0, 0.5, 2.0)
BASE_NOISE_PROBS = (0.05, 0.20, 0.50, 0.20, 0.05)
HEAVY_E = (-30.0, -8.0, -2.0, 0.0, 2.0, 8.0, 30.0)
HEAVY_E_PROBS = (0.005, 0.05, 0.25, 0.39, 0.25, 0.05, 0.005)
HEAVY_NOISE = (-12.0, -3.0, 0.0, 3.0, 12.0)
HEAVY_NOISE_PROBS = (0.01, 0.09, 0.80, 0.09, 0.01)

CONDITION_ASSUMPTIONS = {
    "independent_stationary": "Independent macroblocks; stable state-conditional joint law.",
    "state_occupancy_drift": "Only state probabilities change; every conditional law is stable.",
    "unseen_state": "Deployment adds h=4; every policy falls back locally on that state.",
    "heavy_tail": "Rare large finite error/noise atoms; capped paired loss remains bounded.",
    "weak_serial_dependence": "A stationary finite Markov chain induces dependence across macroblocks.",
    "mnar_stable": "Outcome-dependent retention is identical in selection, calibration, and deployment.",
    "mnar_conditional_shift": "Deployment MNAR retention changes the within-state conditional risk.",
    "conditional_sign_flip_no_revocation": "gamma_0 reverses at deployment and the old dose is not revoked.",
    "conditional_sign_flip_delayed_revocation": "One exposed flipped macroblock precedes h=0 revocation; exposure is retained.",
    "multiple_selection_candidates": "44 selection-only alpha x cap-quantile candidates; calibration delta is unchanged.",
    "repeated_recalibration_invalid": "Five calibration looks; the largest-total-dose certificate is chosen without anytime correction.",
}


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError(
            "NumPy is required for numerical simulation. Run remotely with Python+numpy; "
            "local py_compile and standard-library-only tests do not require it."
        )


def is_expected_violation(expected_excess: float, tolerance: float = RISK_TOL) -> bool:
    
    return bool(expected_excess > tolerance)


def delayed_revocation_excess(first_block_excess: Any, post_revocation_excess: Any,
                              n_blocks: int = N_CALIBRATION_BLOCKS) -> Any:
    
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")
    return (first_block_excess + (n_blocks - 1) * post_revocation_excess) / n_blocks


def assumption_status(condition: str, method: str) -> str:
    
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if method not in CERTIFICATE_METHODS:
        return "reference"
    if method not in NOMINALLY_VALID_METHODS:
        return "noncompliant"
    if condition in {
        "weak_serial_dependence",
        "mnar_conditional_shift",
        "conditional_sign_flip_no_revocation",
        "conditional_sign_flip_delayed_revocation",
        "repeated_recalibration_invalid",
    }:
        return "noncompliant"
    return "compliant"


def _mnar_acceptance(e: Any, gamma: Any, mode: str) -> Any:
    
    magnitude = np.abs(e) / np.max(np.abs(e))
    if mode == "stable":
        return 0.10 + 0.90 * magnitude
    if mode == "shift":
        # Favour large errors opposite in sign to gamma, changing conditional risk.
        opposite = (e * gamma < 0).astype(float)
        return 0.03 + 0.97 * magnitude * opposite
    raise ValueError(mode)


def make_support(condition: str, phase: str = "deployment") -> dict[str, Any]:
    
    _require_numpy()
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if phase not in {"selection", "calibration", "deployment", "flipped"}:
        raise ValueError(f"unknown phase: {phase}")
    deployment = phase in {"deployment", "flipped"}
    heavy = condition == "heavy_tail"
    e_values = np.asarray(HEAVY_E if heavy else BASE_E, dtype=float)
    e_base_probs = np.asarray(HEAVY_E_PROBS if heavy else BASE_E_PROBS, dtype=float)
    noise_values = np.asarray(HEAVY_NOISE if heavy else BASE_NOISE, dtype=float)
    noise_probs = np.asarray(HEAVY_NOISE_PROBS if heavy else BASE_NOISE_PROBS, dtype=float)

    if condition == "unseen_state" and deployment:
        state_probs = np.asarray(UNSEEN_STATE_PROBS, dtype=float)
    elif condition == "state_occupancy_drift" and deployment:
        state_probs = np.asarray(DRIFT_STATE_PROBS, dtype=float)
    else:
        state_probs = np.asarray(BASE_STATE_PROBS, dtype=float)
    n_states = len(state_probs)
    gamma = np.asarray(GAMMA[:n_states], dtype=float).copy()
    flip = (
        condition == "conditional_sign_flip_no_revocation" and phase == "deployment"
    ) or (
        condition == "conditional_sign_flip_delayed_revocation" and phase == "flipped"
    )
    if flip:
        gamma[0] *= -1.0

    e_probs = np.repeat(e_base_probs[None, :], n_states, axis=0)
    if condition in {"mnar_stable", "mnar_conditional_shift"}:
        mode = "stable"
        if condition == "mnar_conditional_shift" and deployment:
            mode = "shift"
        for h in range(n_states):
            acceptance = _mnar_acceptance(e_values, gamma[h], mode)
            tilted = e_probs[h] * acceptance
            e_probs[h] = tilted / tilted.sum()
    noise_cond = np.repeat(noise_probs[None, :], n_states, axis=0)

    h_grid, e_grid, n_grid = np.meshgrid(
        np.arange(n_states), e_values, noise_values, indexing="ij"
    )
    joint = (
        state_probs[:, None, None]
        * e_probs[:, :, None]
        * noise_cond[:, None, :]
    )
    h_flat = h_grid.ravel()
    joint_flat = joint.ravel()
    conditional_prob = joint_flat / state_probs[h_flat]
    return {
        "condition": condition,
        "phase": phase,
        "n_states": n_states,
        "state_probs": state_probs,
        "h": h_flat.astype(int),
        "e": e_grid.ravel(),
        "noise": n_grid.ravel(),
        "prob": joint_flat,
        "conditional_prob": conditional_prob,
        "q_by_state": np.asarray(Q[:n_states], dtype=float),
        "gamma_by_state": gamma,
        "atoms_per_state": len(e_values) * len(noise_values),
    }


def _sample_support(rng: Any, support: dict[str, Any], repetitions: int, days: int,
                    scenarios: int = N_SCENARIOS) -> dict[str, Any]:
    
    probs = support["prob"]
    n_joint = len(probs)
    shape = (repetitions, days, scenarios)
    rho = 0.85 if support["condition"] == "weak_serial_dependence" else 0.0
    if rho == 0.0:
        indices = rng.choice(n_joint, size=shape, p=probs)
    else:
        indices = np.empty(shape, dtype=int)
        indices[:, 0, :] = rng.choice(n_joint, size=(repetitions, scenarios), p=probs)
        # pi_j = sum_i pi_i [(1-rho) pi_j + rho I_ij], hence stationarity.
        transition = (1.0 - rho) * np.repeat(probs[None, :], n_joint, axis=0)
        transition += rho * np.eye(n_joint)
        cumulative = np.cumsum(transition, axis=1)
        for day in range(1, days):
            uniforms = rng.random((repetitions, scenarios, 1))
            previous = indices[:, day - 1, :]
            indices[:, day, :] = np.sum(
                uniforms > cumulative[previous], axis=-1
            )
    return {
        "h": support["h"][indices],
        "e": support["e"][indices],
        "noise": support["noise"][indices],
    }


def _raw_cross(data: dict[str, Any], support: dict[str, Any]) -> Any:
    return SCALE * support["gamma_by_state"][data["h"]] * data["e"] + data["noise"]


def select_hyperparameters(rng: Any, support: dict[str, Any], repetitions: int,
                           condition: str, days: int = SELECTION_DAYS) -> dict[str, Any]:
    
    data = _sample_support(rng, support, repetitions, days)
    e, h = data["e"], data["h"]
    raw = _raw_cross(data, support)
    absolute_e = np.abs(e)
    n_states = support["n_states"]
    quantiles = (0.25, 0.5, 0.75, 0.9) if condition == "multiple_selection_candidates" else (0.5,)
    row_index = np.arange(repetitions)[:, None, None]
    cap_candidates = []
    for quantile in quantiles:
        global_cap = np.quantile(absolute_e, quantile, axis=(1, 2))
        caps = np.empty((repetitions, n_states), dtype=float)
        for state in range(n_states):
            counts = np.sum(h == state, axis=(1, 2))
            masked = np.where(h == state, absolute_e, np.nan)
            layer_cap = np.nanquantile(masked, quantile, axis=(1, 2))
            caps[:, state] = np.where(counts >= MIN_ROWS, layer_cap, global_cap)
        cap_candidates.append(caps)
    cap_candidates_array = np.stack(cap_candidates, axis=1)  # R x n_quantiles x H

    scores = []
    # Alpha is the outer candidate dimension, so exact/near ties choose smaller
    # alpha first and then smaller cap quantile.
    for alpha in ALPHA_GRID:
        for cap in cap_candidates:
            selected_cap = cap[row_index, h]
            direction = support["q_by_state"][h] * np.clip(
                alpha * raw, -selected_cap, selected_cap
            )
            mae = np.mean(np.abs(e - direction), axis=(1, 2))
            scores.append(mae)
    scores_array = np.stack(scores, axis=1)
    best = np.min(scores_array, axis=1)
    choice = np.argmax(scores_array <= best[:, None] + 1e-12, axis=1)
    n_quantiles = len(quantiles)
    alpha_index, quantile_index = np.divmod(choice, n_quantiles)
    rep = np.arange(repetitions)
    caps = cap_candidates_array[rep, quantile_index].copy()
    global_selected = np.asarray([
        np.quantile(absolute_e[r], quantiles[quantile_index[r]])
        for r in range(repetitions)
    ])
    if n_states == N_BASE_STATES:
        # A selection-frozen global fallback cap makes the deployment DGP
        # well-defined on h=4, although every policy has dose zero there.
        caps = np.concatenate([caps, global_selected[:, None]], axis=1)
    return {
        "alpha": np.asarray(ALPHA_GRID)[alpha_index],
        "caps": caps,
        "selection_mae": scores_array[rep, choice],
        "n_candidates": len(ALPHA_GRID) * n_quantiles,
        "quantiles": quantiles,
    }


def _daily_layer_arrays(data: dict[str, Any], support: dict[str, Any], alpha: Any,
                        caps: Any, capped: bool = True) -> dict[str, Any]:
    repetitions, days, scenarios = data["e"].shape
    n_states = support["n_states"]
    h, e = data["h"], data["e"]
    raw = _raw_cross(data, support)
    row_index = np.arange(repetitions)[:, None, None]
    cap = caps[row_index, h]
    if capped:
        direction = support["q_by_state"][h] * np.clip(
            alpha[:, None, None] * raw, -cap, cap
        )
    else:
        direction = support["q_by_state"][h] * alpha[:, None, None] * raw
    one_hot = np.eye(n_states)[h]
    daily_values = np.empty((repetitions, days, n_states, len(DOSE_GRID)))
    for grid_index, dose in enumerate(DOSE_GRID):
        loss = np.abs(e - dose * direction) - np.abs(e)
        daily_values[:, :, :, grid_index] = (
            np.einsum("rdsh,rds->rdh", one_hot, loss, optimize=True) / scenarios
        )
    q_daily = np.einsum(
        "rdsh,rds->rdh", one_hot, support["q_by_state"][h], optimize=True
    ) / scenarios
    q_radius = q_daily * caps[:, None, :n_states]
    daily_radii = q_radius[:, :, :, None] * np.asarray(DOSE_GRID)[None, None, None, :]
    row_counts = one_hot.sum(axis=(1, 2))
    occupied_days = one_hot.sum(axis=2) > 0
    if days % BLOCK_DAYS:
        raise ValueError("simulation calendars must contain complete 14-day blocks")
    blocks = days // BLOCK_DAYS
    occupied_blocks = occupied_days.reshape(
        repetitions, blocks, BLOCK_DAYS, n_states
    ).any(axis=2).sum(axis=1)
    eligible = (row_counts >= MIN_ROWS) & (occupied_blocks >= MIN_BLOCKS)
    return {
        "daily_values": daily_values,
        "daily_radii": daily_radii,
        "eligible": eligible,
        "row_counts": row_counts,
        "occupied_blocks": occupied_blocks,
    }


def _macroblocks(daily: dict[str, Any], empirical_radius: bool = False) -> dict[str, Any]:
    values_daily = daily["daily_values"]
    repetitions, days, n_states, n_grid = values_daily.shape
    blocks = days // BLOCK_DAYS
    values = values_daily.reshape(
        repetitions, blocks, BLOCK_DAYS, n_states, n_grid
    ).mean(axis=2)
    if empirical_radius:
        # Deliberately invalid: data-dependent, same-sample empirical bounds.
        maxima = np.max(np.abs(values_daily), axis=1, keepdims=True)
        radii = np.repeat(maxima, blocks, axis=1)
    else:
        radii = daily["daily_radii"].reshape(
            repetitions, blocks, BLOCK_DAYS, n_states, n_grid
        ).mean(axis=2)
    return {
        "values": values,
        "radii": radii,
        "eligible": daily["eligible"],
        "k": blocks,
        "row_counts": daily["row_counts"],
        "occupied_blocks": daily["occupied_blocks"],
    }


def build_calibrations(data: dict[str, Any], support: dict[str, Any], alpha: Any,
                       caps: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    
    standard_daily = _daily_layer_arrays(data, support, alpha, caps, capped=True)
    standard = _macroblocks(standard_daily)
    no_cap_daily = _daily_layer_arrays(data, support, alpha, caps, capped=False)
    no_cap = _macroblocks(no_cap_daily, empirical_radius=True)
    daily = dict(standard_daily)
    daily["values"] = daily.pop("daily_values")
    daily["radii"] = daily.pop("daily_radii")
    daily["k"] = data["e"].shape[1]
    return standard, daily, no_cap


def _choose_doses(ucb: Any, eligible: Any, grid: tuple[float, ...]) -> Any:
    passed = ucb <= 0.0
    passed[:, :, 0] = True
    if passed.shape[2] > 1:
        passed[:, :, 1:] &= eligible[:, :, None]
    else:
        passed[:, :, 0] &= eligible
    indices = passed.shape[2] - 1 - np.argmax(passed[:, :, ::-1], axis=2)
    return np.asarray(grid)[indices]


def certify_hoeffding(data: dict[str, Any], epsilon: float | None = None,
                      grid: tuple[float, ...] = DOSE_GRID) -> dict[str, Any]:
    values, radii = data["values"], data["radii"]
    if tuple(grid) == BINARY_GRID and values.shape[-1] == len(DOSE_GRID):
        values, radii = values[..., [0, 4]], radii[..., [0, 4]]
    n_states = values.shape[2]
    positive = len(grid) - 1
    if epsilon is None:
        epsilon = DELTA / (n_states * positive)
    k = data["k"]
    mean = values.mean(axis=1)
    width = np.sqrt(2.0 * math.log(1.0 / epsilon) * np.sum(radii ** 2, axis=1)) / k
    ucb = mean + width
    eligible = data["eligible"]
    doses = _choose_doses(ucb, eligible, grid)
    return {
        "doses": doses, "width": width, "ucb": ucb, "eligible": eligible,
        "grid": tuple(grid), "epsilon": epsilon,
        "delta_allocated": epsilon * n_states * positive, "k": k,
        "ucb_type": "hoeffding",
    }


def certify_empirical_bernstein(data: dict[str, Any]) -> dict[str, Any]:
    values, radii = data["values"], data["radii"]
    n_states = values.shape[2]
    positive = len(DOSE_GRID) - 1
    epsilon = DELTA / (n_states * positive)
    k = data["k"]
    mean = values.mean(axis=1)
    variance = values.var(axis=1, ddof=1)  # unbiased sample variance
    common_half_range = radii.max(axis=1)
    log_term = math.log(2.0 / epsilon)
    full_range = 2.0 * common_half_range
    width = (
        np.sqrt(2.0 * variance * log_term / k)
        + 7.0 * full_range * log_term / (3.0 * (k - 1))
    )
    ucb = mean + width
    eligible = data["eligible"]
    return {
        "doses": _choose_doses(ucb, eligible, DOSE_GRID),
        "width": width, "ucb": ucb, "eligible": eligible,
        "grid": DOSE_GRID, "epsilon": epsilon,
        "delta_allocated": epsilon * n_states * positive, "k": k,
        "ucb_type": "empirical_bernstein",
    }


def certify_no_ucb(data: dict[str, Any]) -> dict[str, Any]:
    mean = data["values"].mean(axis=1)
    return {
        "doses": _choose_doses(mean, data["eligible"], DOSE_GRID),
        "width": np.zeros_like(mean), "ucb": mean,
        "eligible": data["eligible"], "grid": DOSE_GRID,
        "epsilon": None, "delta_allocated": 0.0, "k": data["k"],
        "ucb_type": "none_invalid",
    }


def certify_global(data: dict[str, Any]) -> dict[str, Any]:
    values = data["values"].sum(axis=2, keepdims=True)
    radii = data["radii"].sum(axis=2, keepdims=True)
    eligible = np.ones((values.shape[0], 1), dtype=bool)
    global_data = {**data, "values": values, "radii": radii, "eligible": eligible}
    return certify_hoeffding(global_data, grid=DOSE_GRID)


def certificates_for_look(standard: dict[str, Any], daily: dict[str, Any],
                          no_cap: dict[str, Any]) -> dict[str, dict[str, Any]]:
    no_multiplicity_epsilon = DELTA  # Invalid: no division by H x four doses.
    return {
        "CDR-H": certify_hoeffding(standard),
        "CDR-EB": certify_empirical_bernstein(standard),
        "binary-H": certify_hoeffding(standard, grid=BINARY_GRID),
        "no_UCB": certify_no_ucb(standard),
        "no_multiplicity_invalid": certify_hoeffding(
            standard, epsilon=no_multiplicity_epsilon
        ),
        "global_certificate": certify_global(standard),
        "day_level_invalid": certify_hoeffding(daily),
        "no_cap_empirical_bound_invalid": certify_hoeffding(no_cap),
    }


def choose_favorable_look(certificates: list[dict[str, Any]]) -> dict[str, Any]:
    
    if len(certificates) == 1:
        return {
            **certificates[0],
            "selected_look": np.zeros_like(certificates[0]["doses"][:, 0], dtype=int),
        }
    dose_stack = np.stack([certificate["doses"] for certificate in certificates], axis=0)
    totals = dose_stack.sum(axis=2)
    selected = np.argmax(totals, axis=0)  # earliest look wins a tie
    result = dict(certificates[0])
    for field in ("doses", "width", "ucb", "eligible"):
        stacked = np.stack([certificate[field] for certificate in certificates], axis=0)
        index_shape = (1, selected.shape[0]) + (1,) * (stacked.ndim - 2)
        result[field] = np.take_along_axis(
            stacked, selected.reshape(index_shape), axis=0
        )[0]
    result["selected_look"] = selected
    return result


def _deployment_doses(certificate: dict[str, Any] | None, method: str,
                      repetitions: int, n_states: int) -> Any:
    doses = np.zeros((repetitions, n_states))
    if certificate is not None:
        certified = certificate["doses"]
        if method == "global_certificate":
            doses[:, :N_BASE_STATES] = np.repeat(
                certified[:, :1], N_BASE_STATES, axis=1
            )
        else:
            doses[:, :certified.shape[1]] = certified
    elif method in {"fixed_R", "mono", "direct_C"}:
        doses[:, :min(N_BASE_STATES, n_states)] = 1.0
    elif method == "local":
        pass
    else:
        raise ValueError(method)
    # This also enforces zero risk contribution from deployment-only h=4.
    if n_states > N_BASE_STATES:
        doses[:, N_BASE_STATES:] = 0.0
    return doses


def _direction(raw: Any, h: Any, support: dict[str, Any], alpha: Any,
               caps: Any, mode: str, row_index: Any) -> Any:
    if mode == "raw":
        return raw
    cap = caps[row_index, h]
    if mode == "uncapped":
        return support["q_by_state"][h] * alpha * raw
    clipped = np.clip(alpha * raw, -cap, cap)
    if mode == "fixed":
        return clipped  # fixed_R: q=1 capped residual
    if mode == "standard":
        return support["q_by_state"][h] * clipped
    raise ValueError(mode)


def _direction_mode(method: str) -> str:
    if method == "direct_C":
        return "raw"
    if method == "no_cap_empirical_bound_invalid":
        return "uncapped"
    if method == "fixed_R":
        return "fixed"
    return "standard"


def exact_conditional_risk(support: dict[str, Any], alpha: Any, caps: Any,
                           doses: Any, mode: str = "standard") -> Any:
    
    alpha = np.asarray(alpha, dtype=float).reshape(-1, 1)
    repetitions = alpha.shape[0]
    h = support["h"]
    raw = SCALE * support["gamma_by_state"][h] * support["e"] + support["noise"]
    row_index = np.arange(repetitions)[:, None]
    direction = _direction(raw, h, support, alpha, caps, "raw" if mode == "raw" else mode, row_index)
    dose = doses[:, h]
    loss = np.abs(support["e"][None, :] - dose * direction) - np.abs(support["e"])[None, :]
    weighted = loss * support["conditional_prob"][None, :]
    one_hot = np.eye(support["n_states"])[h]
    return weighted @ one_hot


def exact_cap_binding(support: dict[str, Any], alpha: Any, caps: Any) -> Any:
    alpha = np.asarray(alpha, dtype=float).reshape(-1, 1)
    repetitions = alpha.shape[0]
    h = support["h"]
    raw = SCALE * support["gamma_by_state"][h] * support["e"] + support["noise"]
    cap = caps[np.arange(repetitions)[:, None], h]
    binding = np.abs(alpha * raw) >= cap - 1e-12
    return np.sum(binding * support["prob"][None, :], axis=1)


def realized_test_excess(data: dict[str, Any], support: dict[str, Any], alpha: Any,
                         caps: Any, doses: Any, mode: str) -> Any:
    repetitions = data["e"].shape[0]
    h = data["h"]
    raw = _raw_cross(data, support)
    row_index = np.arange(repetitions)[:, None, None]
    direction = _direction(
        raw, h, support, alpha[:, None, None], caps, mode, row_index
    )
    dose = doses[row_index, h]
    loss = np.abs(data["e"] - dose * direction) - np.abs(data["e"])
    return loss.mean(axis=(1, 2))


def _mean_family_width(certificate: dict[str, Any] | None) -> Any | None:
    if certificate is None:
        return None
    widths = certificate["width"][..., 1:]
    eligible = certificate["eligible"]
    if widths.shape[1] == 1 and eligible.shape[1] == 1:
        mask = np.ones_like(widths, dtype=bool)
    else:
        mask = np.repeat(eligible[..., None], widths.shape[2], axis=2)
    total = np.sum(np.where(mask, widths, 0.0), axis=(1, 2))
    count = mask.sum(axis=(1, 2))
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def _protocol_metadata(selection: dict[str, Any], looks: int) -> dict[str, Any]:
    return {
        "selection_candidates": selection["n_candidates"],
        "selection_cap_quantiles": list(selection["quantiles"]),
        "calibration_looks": looks,
        "calibration_days": CALIBRATION_DAYS,
        "complete_macroblocks": N_CALIBRATION_BLOCKS,
        "macroblock_days": BLOCK_DAYS,
        "synthetic_scenarios_within_day": N_SCENARIOS,
        "min_rows": MIN_ROWS,
        "min_blocks": MIN_BLOCKS,
        "delta": DELTA,
        "dose_grid": list(DOSE_GRID),
        "alpha_grid": list(ALPHA_GRID),
        "test_days": TEST_DAYS,
        "violation_definition": "exact deployment expected excess > 1e-12",
    }


def simulate_condition_batch(condition: str, repetitions: int, seed_sequence: Any) -> dict[str, Any]:
    
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    looks = REPEATED_CALIBRATION_LOOKS if condition == "repeated_recalibration_invalid" else 1
    children = seed_sequence.spawn(3 + looks)
    selection_rng = np.random.default_rng(children[0])
    test_rng = np.random.default_rng(children[1])
    post_test_rng = np.random.default_rng(children[2])
    calibration_rngs = [np.random.default_rng(child) for child in children[3:]]

    selection_support = make_support(condition, "selection")
    calibration_support = make_support(condition, "calibration")
    deployment_support = make_support(condition, "deployment")
    selection = select_hyperparameters(
        selection_rng, selection_support, repetitions, condition
    )
    alpha, caps = selection["alpha"], selection["caps"]

    certificates_by_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in CERTIFICATE_METHODS
    }
    for look in range(looks):
        calibration_data = _sample_support(
            calibration_rngs[look], calibration_support, repetitions, CALIBRATION_DAYS
        )
        standard, daily, no_cap = build_calibrations(
            calibration_data, calibration_support, alpha, caps
        )
        look_certificates = certificates_for_look(standard, daily, no_cap)
        for method, certificate in look_certificates.items():
            certificates_by_method[method].append(certificate)
    certificates = {
        method: choose_favorable_look(look_certificates)
        for method, look_certificates in certificates_by_method.items()
    }

    post_test_data = None
    post_support = None
    if condition == "conditional_sign_flip_delayed_revocation":
        first_support = make_support(condition, "flipped")
        test_data = _sample_support(test_rng, first_support, repetitions, BLOCK_DAYS)
        post_support = deployment_support
        post_test_data = _sample_support(
            post_test_rng, post_support, repetitions, TEST_DAYS - BLOCK_DAYS
        )
    else:
        first_support = deployment_support
        test_data = _sample_support(test_rng, deployment_support, repetitions, TEST_DAYS)

    n_states = deployment_support["n_states"]
    records: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        certificate = certificates.get(method)
        doses = _deployment_doses(certificate, method, repetitions, n_states)
        mode = _direction_mode(method)
        first_risk = exact_conditional_risk(first_support, alpha, caps, doses, mode)
        first_exposed_block_excess = None
        post_revocation_expected_excess = None
        if condition == "conditional_sign_flip_delayed_revocation":
            post_doses = doses.copy()
            post_doses[:, 0] = 0.0  # h=0 revoked after exactly one exposed block
            post_risk = exact_conditional_risk(post_support, alpha, caps, post_doses, mode)
            state_probs = deployment_support["state_probs"]
            first_excess = first_risk @ state_probs
            post_excess = post_risk @ state_probs
            first_exposed_block_excess = first_excess
            post_revocation_expected_excess = post_excess
            expected = delayed_revocation_excess(first_excess, post_excess)
            conditional = delayed_revocation_excess(first_risk, post_risk)
            realized_first = realized_test_excess(
                test_data, first_support, alpha, caps, doses, mode
            )
            realized_post = realized_test_excess(
                post_test_data, post_support, alpha, caps, post_doses, mode
            )
            realized = (
                BLOCK_DAYS * realized_first + (TEST_DAYS - BLOCK_DAYS) * realized_post
            ) / TEST_DAYS
        else:
            expected = first_risk @ deployment_support["state_probs"]
            conditional = first_risk
            realized = realized_test_excess(test_data, deployment_support, alpha, caps, doses, mode)
        active = doses > 0.0
        false_certificate = active & (first_risk > RISK_TOL)
        if condition == "conditional_sign_flip_delayed_revocation":
            horizon_active = (
                active.astype(float) + (N_CALIBRATION_BLOCKS - 1) * (post_doses > 0.0)
            ) / N_CALIBRATION_BLOCKS
            horizon_doses = (
                doses + (N_CALIBRATION_BLOCKS - 1) * post_doses
            ) / N_CALIBRATION_BLOCKS
        else:
            horizon_active = active.astype(float)
            horizon_doses = doses
        if method in CAPPED_METHODS:
            cap_binding = exact_cap_binding(first_support, alpha, caps)
            if condition == "conditional_sign_flip_delayed_revocation":
                post_binding = exact_cap_binding(post_support, alpha, caps)
                cap_binding = delayed_revocation_excess(cap_binding, post_binding)
        else:
            cap_binding = None
        records[method] = {
            "expected_excess": expected,
            "first_exposed_block_excess": first_exposed_block_excess,
            "post_revocation_expected_excess": post_revocation_expected_excess,
            "expected_violation": np.asarray([is_expected_violation(x) for x in expected]),
            "conditional_excess": conditional,
            "false_certificate": false_certificate,
            "active_dose_coverage": horizon_active @ deployment_support["state_probs"],
            "mean_dose": horizon_doses @ deployment_support["state_probs"],
            "mean_ucb_width": _mean_family_width(certificate),
            "realized_test_excess": realized,
            "realized_test_positive": realized > 0.0,
            "cap_binding": cap_binding,
            "selected_look": None if certificate is None else certificate["selected_look"],
            "epsilon_per_cell": None if certificate is None else certificate["epsilon"],
            "delta_allocated": None if certificate is None else certificate["delta_allocated"],
        }
    fixed = records["fixed_R"]["expected_excess"]
    fixed_gain = -fixed
    for record in records.values():
        retention = np.full(repetitions, np.nan)
        valid = fixed_gain > 0.0
        retention[valid] = (-record["expected_excess"][valid]) / fixed_gain[valid]
        record["fixed_gain_retention"] = retention
    return {
        "condition": condition,
        "records": records,
        "protocol": _protocol_metadata(selection, looks),
    }


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    
    if total < 1:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _finite_values(values: Any) -> Any:
    if values is None:
        return np.asarray([], dtype=float)
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def _mean_summary(values: Any) -> dict[str, Any]:
    array = _finite_values(values)
    if array.size == 0:
        return {"mean": None, "monte_carlo_error": None, "n": 0}
    error = float(array.std(ddof=1) / math.sqrt(array.size)) if array.size > 1 else 0.0
    return {"mean": float(array.mean()), "monte_carlo_error": error, "n": int(array.size)}


def _rate_summary(indicator: Any) -> dict[str, Any]:
    array = np.asarray(indicator, dtype=bool)
    successes = int(array.sum())
    total = int(array.size)
    p = successes / total
    return {
        "rate": p,
        "wilson95": wilson_interval(successes, total),
        "monte_carlo_error": math.sqrt(p * (1.0 - p) / total),
        "successes": successes,
        "n": total,
    }


def aggregate_records(records: dict[str, dict[str, Any]], condition: str,
                      repetitions: int) -> dict[str, Any]:
    methods = {}
    groups = {"compliant": [], "noncompliant": [], "reference": []}
    for method in METHODS:
        record = records[method]
        status = assumption_status(condition, method)
        groups[status].append(method)
        n_states = record["false_certificate"].shape[1]
        layer_false = {
            str(h): _rate_summary(record["false_certificate"][:, h])
            for h in range(n_states)
        }
        layer_risk = {
            str(h): _mean_summary(record["conditional_excess"][:, h])
            for h in range(n_states)
        }
        methods[method] = {
            "compliance": status,
            "expected_violation": _rate_summary(record["expected_violation"]),
            "expected_excess": _mean_summary(record["expected_excess"]),
            "first_exposed_block_excess": _mean_summary(record["first_exposed_block_excess"]),
            "post_revocation_expected_excess": _mean_summary(record["post_revocation_expected_excess"]),
            "false_certificate_by_layer": layer_false,
            "conditional_excess_by_layer": layer_risk,
            "active_dose_coverage": _mean_summary(record["active_dose_coverage"]),
            "mean_dose": _mean_summary(record["mean_dose"]),
            "ucb_width": _mean_summary(record["mean_ucb_width"]),
            "fixed_gain_retention": _mean_summary(record["fixed_gain_retention"]),
            "fixed_gain_denominator": "-expected_excess(fixed_R); retention is NA when <= 0",
            "cap_binding": _mean_summary(record["cap_binding"]),
            "realized_test_excess": _mean_summary(record["realized_test_excess"]),
            "realized_test_positive": _rate_summary(record["realized_test_positive"]),
            "selected_recalibration_look": _mean_summary(record["selected_look"]),
            "epsilon_per_cell": record["epsilon_per_cell"],
            "delta_allocated": record["delta_allocated"],
            "repetitions": repetitions,
        }
    return {
        "assumption": CONDITION_ASSUMPTIONS[condition],
        "assumption_groups": groups,
        "methods": methods,
    }


def _merge_batches(batches: list[dict[str, Any]]) -> dict[str, Any]:
    first = batches[0]
    merged = {}
    for method in METHODS:
        method_record = {}
        for field, value in batches[0]["records"][method].items():
            if field in {"epsilon_per_cell", "delta_allocated"}:
                method_record[field] = value
            elif value is None:
                method_record[field] = None
            else:
                method_record[field] = np.concatenate([batch["records"][method][field] for batch in batches])
        merged[method] = method_record
    return {"condition": first["condition"], "records": merged, "protocol": first["protocol"]}


def normalize_conditions(values: Iterable[str] | None) -> list[str]:
    if values is None:
        return list(CONDITIONS)
    requested = []
    for value in values:
        requested.extend(part.strip() for part in value.split(",") if part.strip())
    if requested == ["all"]:
        return list(CONDITIONS)
    unknown = sorted(set(requested) - set(CONDITIONS))
    if unknown:
        raise ValueError(f"unknown conditions: {unknown}; choose from {', '.join(CONDITIONS)}")
    if not requested:
        raise ValueError("at least one condition is required")
    requested_set = set(requested)
    return [condition for condition in CONDITIONS if condition in requested_set]


def run_simulation(repetitions: int = DEFAULT_REPETITIONS, seed: int = DEFAULT_SEED,
                   conditions: Iterable[str] | None = None,
                   batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    
    _require_numpy()
    if repetitions < 1 or batch_size < 1 or seed < 0:
        raise ValueError("repetitions/batch_size must be positive and seed nonnegative")
    selected_conditions = normalize_conditions(conditions)
    root = np.random.SeedSequence(seed)
    condition_sequences = root.spawn(len(selected_conditions))
    condition_reports = {}
    for condition, condition_sequence in zip(selected_conditions, condition_sequences):
        batches = []
        starts = list(range(0, repetitions, batch_size))
        batch_sequences = condition_sequence.spawn(len(starts))
        for start, batch_sequence in zip(starts, batch_sequences):
            size = min(batch_size, repetitions - start)
            batches.append(simulate_condition_batch(condition, size, batch_sequence))
        merged = _merge_batches(batches)
        condition_reports[condition] = aggregate_records(
            merged["records"], condition, repetitions
        )
        condition_reports[condition]["protocol"] = merged["protocol"]
    return {
        "metadata": {
            "repetitions": repetitions,
            "seed": seed,
            "batch_size": batch_size,
            "numpy_version": np.__version__,
            "conditions": selected_conditions,
            "methods": list(METHODS),
            "nominal_1000_repetitions": repetitions == DEFAULT_REPETITIONS,
            "all_conditions": set(selected_conditions) == set(CONDITIONS),
            "interpretation": "Monte Carlo estimates only; exact within-repetition deployment risks.",
        },
        "conditions": condition_reports,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--conditions", nargs="+", default=None,
        help="Condition names (space- or comma-separated), or 'all'. Default: all.",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    conditions = normalize_conditions(args.conditions)
    report = run_simulation(args.repetitions, args.seed, conditions, args.batch_size)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output == "-":
        print(text, end="")
    else:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Direct write is intentional: some local filesystems reject atomic rename.
        output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.repetitions} repetitions to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
