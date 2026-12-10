#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
except ModuleNotFoundError:  # Standard-library protocol tests remain usable.
    np = None

try:
    from scipy.special import bdtr as _scipy_bdtr
except ModuleNotFoundError:
    _scipy_bdtr = None

from cdr_v2 import fixed_sequence_decisions

DEFAULT_REPETITIONS = 1000
DEFAULT_SEED = 20261124
DEFAULT_OUTPUT = "cdr_v2_simulation_results.json"
DEFAULT_BATCH_SIZE = 50
SELECTION_DAYS = 364
CALIBRATION_DAYS = 364
BLOCK_DAYS = 14
N_CALIBRATION_BLOCKS = 26
N_SCENARIOS = 4
N_STATES = 4
DOSE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
BINARY_GRID = (0.0, 1.0)
LAMBDA_MIN = 0.25
DELTA_SAFE = 0.05
DELTA_HARM = 0.05
JOINT_TARGET = 0.90
SELECTION_MIN_OCCUPIED_DAYS = 30
SELECTION_MIN_ROWS = 100
MIN_ROWS = 100
MIN_BLOCKS = 5
REPEATED_CALIBRATION_LOOKS = 5
RISK_TOL = 1e-12
EPS = 1e-12

CONDITIONS = (
    "beneficial_independent",
    "null_boundary",
    "all_unsafe",
    "mixed_safe_unsafe",
    "unsafe_serial_dependence",
    "unsafe_repeated_look",
    "conditional_drift_safe_to_harm",
    "low_dose_safe_high_dose_harm",
    "zero_effect",
    "heavy_tail_unsafe",
)

METHODS = (
    "CDR-Tri",
    "equal-delta ablation",
    "Hoeffding-fixed-seq",
    "v1-H_simultaneous_argmax",
    "binary-Bentkus",
    "safe-only",
    "harm-only",
    "no_UCB_invalid",
    "repeated_look_invalid",
)

NOMINALLY_VALID_METHODS = frozenset({
    "CDR-Tri", "equal-delta ablation", "Hoeffding-fixed-seq",
    "v1-H_simultaneous_argmax", "binary-Bentkus", "safe-only", "harm-only",
})
FULL_JOINT_METHODS = frozenset({
    "CDR-Tri", "equal-delta ablation", "Hoeffding-fixed-seq", "binary-Bentkus",
})
CLAIM_SCOPE = {
    "CDR-Tri": "joint_safe_and_harm",
    "equal-delta ablation": "joint_safe_and_harm",
    "Hoeffding-fixed-seq": "joint_safe_and_harm",
    "v1-H_simultaneous_argmax": "safe_only_simultaneous_family",
    "binary-Bentkus": "joint_safe_and_harm_at_dose_1_only",
    "safe-only": "safe_only",
    "harm-only": "harm_only",
    "no_UCB_invalid": "invalid_no_confidence_statement",
    "repeated_look_invalid": "invalid_five_look_favorable_selection",
}
METHOD_GUARANTEES = {
    "CDR-Tri": "P(no safe false and no harm false)>=0.90 under stated assumptions; each branch>=0.95",
    "equal-delta ablation": "Equal layer budgets; joint target>=0.90 under stated assumptions",
    "Hoeffding-fixed-seq": "Hoeffding fixed-sequence joint target>=0.90 under stated assumptions",
    "v1-H_simultaneous_argmax": "Safe simultaneous family>=0.95 only; no harm or tri-state joint claim",
    "binary-Bentkus": "Binary {0,1} joint target>=0.90; .25 is absent so stop_exact is unavailable",
    "safe-only": "Safe branch>=0.95 only; no harm claim and no joint 90% claim",
    "harm-only": "Harm branch>=0.95 only; no safe claim and no joint 90% claim",
    "no_UCB_invalid": "No distribution-free coverage guarantee",
    "repeated_look_invalid": "No single-look guarantee and no anytime guarantee; five looks and favorable selection are noncompliant",
}

REASON_NAMES = {
    0: "inconclusive",
    1: "now_fuse",
    2: "stop_exact_fusion",
    3: "high_dose_harm_only",
    4: "audit_failure",
    5: "out_of_frozen_family",
    6: "insufficient_new_period_support",
}
ACTIONABLE_REASONS = (1, 2, 3)

BASE_STATE_PROBS = (0.4, 0.3, 0.2, 0.1)
BASE_E = (-1.0, 1.0)
BASE_E_PROBS = (0.5, 0.5)
BASE_NOISE = (-0.25, 0.25)
BASE_NOISE_PROBS = (0.5, 0.5)
NULL_NOISE = (-2.0, 2.0)
NULL_NOISE_PROBS = (0.5, 0.5)
HEAVY_E = (-30.0, -8.0, -2.0, 0.0, 2.0, 8.0, 30.0)
HEAVY_E_PROBS = (0.005, 0.05, 0.25, 0.39, 0.25, 0.05, 0.005)
SERIAL_RHO = 0.85

CONDITION_ASSUMPTIONS = {
    "beneficial_independent": "Independent macroblocks; every positive dose is exactly beneficial.",
    "null_boundary": "Exact mu_h(.25)=0 (also mu_h(.5)=0); higher doses are harmful. Harm false includes equality.",
    "all_unsafe": "Every positive dose and every layer has exact mu_h(lambda)>0.",
    "mixed_safe_unsafe": "Layers 0/1 are beneficial and layers 2/3 are unsafe at every positive dose.",
    "unsafe_serial_dependence": "The all-unsafe marginal is sampled by a stationary finite joint-atom Markov chain; macroblocks are dependent.",
    "unsafe_repeated_look": "Independent all-unsafe data; only the repeated arm uses five looks and chooses maximal total safe dose.",
    "conditional_drift_safe_to_harm": "Calibration is beneficial, deployment flips to harmful; all layers are revoked after one exposed 14-day block.",
    "low_dose_safe_high_dose_harm": "Doses .25/.5 are beneficial and .75/1 are harmful for every layer.",
    "zero_effect": "The frozen direction and cap are exactly zero; every dose risk is exactly zero.",
    "heavy_tail_unsafe": "Rare large finite error atoms with an anti-aligned bounded direction; every positive dose is unsafe.",
}


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError(
            "NumPy is required for numerical simulation. Run remotely with Python+numpy; "
            "local py_compile and standard-library-only tests do not require it."
        )


def protocol_metadata() -> dict[str, Any]:
    
    return {
        "selection_days": SELECTION_DAYS,
        "calibration_days": CALIBRATION_DAYS,
        "block_days": BLOCK_DAYS,
        "complete_macroblocks": N_CALIBRATION_BLOCKS,
        "independent_K": N_CALIBRATION_BLOCKS,
        "synthetic_scenarios_within_day": N_SCENARIOS,
        "scenarios_increase_independent_K": False,
        "dose_grid": list(DOSE_GRID),
        "lambda_min": LAMBDA_MIN,
        "selection_min_occupied_days": SELECTION_MIN_OCCUPIED_DAYS,
        "selection_min_rows": SELECTION_MIN_ROWS,
        "new_period_min_rows": MIN_ROWS,
        "new_period_min_occupied_blocks": MIN_BLOCKS,
        "selection_weight": "delta_branch * sqrt(selection occupied dates) / sum over frozen E",
        "selection_weight_uses_rows_as_independent_K": False,
        "delta_safe": DELTA_SAFE,
        "delta_harm": DELTA_HARM,
        "joint_target": JOINT_TARGET,
        "joint_guarantee": "P(no safe false and no harm false)>=0.90 by union bound; not conditional on conflict audit",
        "safe_order": "ascending positive doses; stop at first UCB>0",
        "harm_order": "descending positive doses; stop at first LCB<=0",
        "stop_exact_rule": "Only inclusion of lambda_min=.25 in the certified harm suffix can yield stop_exact_fusion",
        "high_dose_harm_rule": "A harm suffix not reaching .25, with .25 not safe, is high_dose_harm_only",
        "conflict_rule": "Safe/harm overlap is a local audit failure and certified dose is zero",
        "aggregation": "All 364 dates zero-filled; 14-date complete blocks; scenario mean before block mean",
        "radius": "Prediction-time known half-radius, zero-filled for absent layer/dates; no empirical post-hoc radius",
        "main_calibration_looks": 1,
        "repeated_calibration_looks": REPEATED_CALIBRATION_LOOKS,
        "repeated_look_rule": "Choose largest post-conflict total certified safe dose; earliest look wins ties",
        "repeated_look_time_status": "NONCOMPLIANT: five calibration views, no alpha spending, no anytime certificate",
        "post_hoc_min_bound": False,
        "risk_definition": "Exact finite-atom deployment conditional expectation; no finite test proxy",
        "safe_false_definition": "Any claimed safe-prefix/family dose with true mu>0, or any deployed dose with true mu>0",
        "harm_false_definition": "Any claimed harm-suffix dose with true mu<=0 (the null boundary is a false harm claim)",
        "joint_false_definition": "safe false OR harm false",
        "revocation_rule": "conditional_drift_safe_to_harm revokes every layer after one exposed block; exposure is not retroactively erased",
    }


def assumption_status(condition: str, method: str) -> str:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if method not in NOMINALLY_VALID_METHODS:
        return "noncompliant"
    if condition in {"unsafe_serial_dependence", "conditional_drift_safe_to_harm"}:
        return "noncompliant"
    return "compliant"


def is_expected_violation(expected_excess: float, tolerance: float = RISK_TOL) -> bool:
    
    return bool(expected_excess > tolerance)


def delayed_revocation_excess(first_block_excess: Any, post_revocation_excess: Any,
                              n_blocks: int = N_CALIBRATION_BLOCKS) -> Any:
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")
    return (first_block_excess + (n_blocks - 1) * post_revocation_excess) / n_blocks


def make_support(condition: str, phase: str = "deployment") -> dict[str, Any]:
    
    _require_numpy()
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if phase not in {"selection", "calibration", "deployment"}:
        raise ValueError(f"unknown phase: {phase}")

    e_values, e_probs = BASE_E, BASE_E_PROBS
    noise_values, noise_probs = BASE_NOISE, BASE_NOISE_PROBS
    cap = 4.0
    gamma = [1.0] * N_STATES
    if condition == "null_boundary":
        gamma = [0.0] * N_STATES
        noise_values, noise_probs = NULL_NOISE, NULL_NOISE_PROBS
    elif condition in {"all_unsafe", "unsafe_serial_dependence", "unsafe_repeated_look"}:
        gamma = [-1.0] * N_STATES
    elif condition == "mixed_safe_unsafe":
        gamma = [1.0, 1.0, -1.0, -1.0]
    elif condition == "conditional_drift_safe_to_harm":
        gamma = [1.0] * N_STATES if phase != "deployment" else [-1.0] * N_STATES
    elif condition == "low_dose_safe_high_dose_harm":
        gamma = [3.0] * N_STATES
    elif condition == "zero_effect":
        gamma = [0.0] * N_STATES
        noise_values, noise_probs = (0.0,), (1.0,)
        cap = 0.0
    elif condition == "heavy_tail_unsafe":
        gamma = [-1.0] * N_STATES
        e_values, e_probs = HEAVY_E, HEAVY_E_PROBS
        cap = 40.0

    state_probs = np.asarray(BASE_STATE_PROBS, dtype=float)
    e_grid, noise_grid, h_grid = np.meshgrid(
        e_values, noise_values, np.arange(N_STATES), indexing="ij"
    )
    joint = (
        np.asarray(e_probs, dtype=float)[:, None, None]
        * np.asarray(noise_probs, dtype=float)[None, :, None]
        * state_probs[None, None, :]
    )
    h = h_grid.ravel().astype(int)
    joint_flat = joint.ravel()
    return {
        "condition": condition,
        "phase": phase,
        "n_states": N_STATES,
        "state_probs": state_probs,
        "h": h,
        "e": e_grid.ravel().astype(float),
        "noise": noise_grid.ravel().astype(float),
        "prob": joint_flat,
        "conditional_prob": joint_flat / state_probs[h],
        "q_by_state": np.ones(N_STATES, dtype=float),
        "gamma_by_state": np.asarray(gamma, dtype=float),
        "cap_by_state": np.full(N_STATES, cap, dtype=float),
        "rho": SERIAL_RHO if condition == "unsafe_serial_dependence" else 0.0,
        "atoms_per_state": len(e_values) * len(noise_values),
    }


def _sample_support(rng: Any, support: dict[str, Any], repetitions: int,
                    days: int) -> dict[str, Any]:
    
    probs = support["prob"]
    n_joint = len(probs)
    shape = (repetitions, days, N_SCENARIOS)
    rho = support["rho"]
    if rho == 0.0:
        indices = rng.choice(n_joint, size=shape, p=probs)
    else:
        indices = np.empty(shape, dtype=int)
        indices[:, 0, :] = rng.choice(n_joint, size=(repetitions, N_SCENARIOS), p=probs)
        # pi_j = sum_i pi_i [(1-rho)pi_j + rho I_ij], so the marginal is stationary.
        transition = (1.0 - rho) * np.repeat(probs[None, :], n_joint, axis=0)
        transition += rho * np.eye(n_joint)
        cumulative = np.cumsum(transition, axis=1)
        cumulative[:, -1] = 1.0
        for day in range(1, days):
            uniforms = rng.random((repetitions, N_SCENARIOS, 1))
            previous = indices[:, day - 1, :]
            indices[:, day, :] = np.sum(uniforms > cumulative[previous], axis=-1)
    return {
        "h": support["h"][indices],
        "e": support["e"][indices],
        "noise": support["noise"][indices],
    }


def build_selection_design(data: dict[str, Any]) -> dict[str, Any]:
    
    h = data["h"]
    repetitions, days, _ = h.shape
    one_hot = np.eye(N_STATES, dtype=float)[h]
    rows = one_hot.sum(axis=(1, 2)).astype(int)
    occupied_days = (one_hot.sum(axis=2) > 0).sum(axis=1).astype(int)
    eligible = ((occupied_days >= SELECTION_MIN_OCCUPIED_DAYS)
                & (rows >= SELECTION_MIN_ROWS))
    sqrt_days = np.sqrt(occupied_days.astype(float))
    denominator = (sqrt_days * eligible).sum(axis=1, keepdims=True)
    weights = np.divide(
        sqrt_days * eligible, denominator,
        out=np.zeros_like(sqrt_days), where=denominator > 0,
    )
    return {
        "rows": rows,
        "occupied_days": occupied_days,
        "eligible": eligible,
        "safe_weights": DELTA_SAFE * weights,
        "harm_weights": DELTA_HARM * weights,
        "repetitions": repetitions,
        "days": days,
    }


def _daily_layer_arrays(data: dict[str, Any], support: dict[str, Any]) -> dict[str, Any]:
    
    h, e, noise = data["h"], data["e"], data["noise"]
    repetitions, days, scenarios = h.shape
    if days != CALIBRATION_DAYS or scenarios != N_SCENARIOS:
        raise ValueError("calibration must have 364 dates and four within-date scenarios")
    gamma = support["gamma_by_state"]
    q = support["q_by_state"]
    caps = support["cap_by_state"]
    raw = gamma[h] * e + noise
    direction = q[h] * np.clip(raw, -caps[h], caps[h])
    one_hot = np.eye(N_STATES, dtype=float)[h]
    daily_values = np.empty((repetitions, days, N_STATES, len(DOSE_GRID)), dtype=float)
    for grid_index, dose in enumerate(DOSE_GRID):
        loss = np.abs(e - dose * direction) - np.abs(e)
        daily_values[..., grid_index] = (
            np.einsum("rdsh,rds->rdh", one_hot, loss, optimize=True) / scenarios
        )
    q_daily = np.einsum("rdsh,rds->rdh", one_hot, q[h], optimize=True) / scenarios
    daily_radii = (
        q_daily[..., None]
        * caps[None, None, :, None]
        * np.asarray(DOSE_GRID, dtype=float)[None, None, None, :]
    )
    rows = one_hot.sum(axis=(1, 2)).astype(int)
    occupied_days = one_hot.sum(axis=2) > 0
    occupied_blocks = occupied_days.reshape(
        repetitions, N_CALIBRATION_BLOCKS, BLOCK_DAYS, N_STATES
    ).any(axis=2).sum(axis=1)
    values = daily_values.reshape(
        repetitions, N_CALIBRATION_BLOCKS, BLOCK_DAYS, N_STATES, len(DOSE_GRID)
    ).mean(axis=2).transpose(0, 2, 3, 1)  # R,H,G,K; K remains 26.
    radii = daily_radii.reshape(
        repetitions, N_CALIBRATION_BLOCKS, BLOCK_DAYS, N_STATES, len(DOSE_GRID)
    ).mean(axis=2).transpose(0, 2, 3, 1)
    return {
        "values": values,
        "radii": radii,
        "rows": rows,
        "occupied_blocks": occupied_blocks,
        "new_support": (rows >= MIN_ROWS) & (occupied_blocks >= MIN_BLOCKS),
        "k": N_CALIBRATION_BLOCKS,
    }


def binomial_cdf_array(k: Any, n: int, p: Any) -> Any:
    
    _require_numpy()
    k_array = np.asarray(k, dtype=int)
    p_array = np.asarray(p, dtype=float)
    k_array, p_array = np.broadcast_arrays(k_array, p_array)
    if _scipy_bdtr is not None:
        return np.asarray(_scipy_bdtr(k_array, n, p_array), dtype=float)
    p_clipped = np.clip(p_array, 0.0, 1.0)
    denominator = np.maximum(1.0 - p_clipped, 1e-300)
    term = (1.0 - p_clipped) ** n
    total = term.copy()
    for j in range(n):
        ratio = (n - j) / (j + 1) * p_clipped / denominator
        term = np.where(p_clipped >= 1.0, 0.0, term * ratio)
        total = total + np.where(j + 1 <= k_array, term, 0.0)
    total = np.where(p_clipped <= 0.0, 1.0, total)
    total = np.where(p_clipped >= 1.0, 0.0, total)
    return np.clip(total, 0.0, 1.0)


def bentkus_normalized_ucb_array(sum_y: Any, n: int, alpha: Any) -> Any:
    
    _require_numpy()
    sum_array = np.asarray(sum_y, dtype=float)
    alpha_array = np.asarray(alpha, dtype=float)
    sum_array, alpha_array = np.broadcast_arrays(sum_array, alpha_array)
    if np.any(alpha_array <= 0.0) or np.any(alpha_array >= 1.0):
        raise ValueError("Bentkus alpha outside (0,1)")
    floors = np.clip(np.floor(sum_array + 1e-12), 0, n).astype(int)
    lo = np.zeros_like(sum_array)
    hi = np.ones_like(sum_array)
    target = alpha_array / math.e
    for _ in range(55):
        mid = (lo + hi) / 2.0
        cdf = binomial_cdf_array(floors, n, mid)
        lo = np.where(cdf > target, mid, lo)
        hi = np.where(cdf > target, hi, mid)
    root = (lo + hi) / 2.0
    return np.where(floors >= n, 1.0, root)


def bentkus_bounds(values: Any, radii: Any, alpha: Any,
                   alpha_harm: Any | None = None) -> tuple[Any, Any, Any]:
    
    values, radii = np.asarray(values, dtype=float), np.asarray(radii, dtype=float)
    if values.shape != radii.shape or values.shape[-1] != N_CALIBRATION_BLOCKS:
        raise ValueError("values/radii must share shape (...,26)")
    mean = values.mean(axis=-1)
    mean_radius = radii.mean(axis=-1)
    common = 2.0 * radii.max(axis=-1)
    safe_common = np.where(common > EPS, common, 1.0)
    sum_y = ((values + radii) / safe_common[..., None]).sum(axis=-1)
    sum_reflected = ((radii - values) / safe_common[..., None]).sum(axis=-1)
    alpha_array = np.broadcast_to(alpha, mean.shape)
    harm_alpha_array = alpha_array if alpha_harm is None else np.broadcast_to(alpha_harm, mean.shape)
    sanitized_alpha = np.where(alpha_array > 0.0, alpha_array, 0.5)
    sanitized_harm_alpha = np.where(harm_alpha_array > 0.0, harm_alpha_array, 0.5)
    normalized = bentkus_normalized_ucb_array(sum_y, values.shape[-1], sanitized_alpha)
    reflected = bentkus_normalized_ucb_array(sum_reflected, values.shape[-1], sanitized_harm_alpha)
    ucb = common * normalized - mean_radius
    lcb = mean_radius - common * reflected
    degenerate = common <= EPS
    ucb = np.where(degenerate, mean, ucb)
    lcb = np.where(degenerate, mean, lcb)
    return ucb, lcb, mean


def hoeffding_bounds(values: Any, radii: Any, alpha: Any) -> tuple[Any, Any, Any]:
    values, radii = np.asarray(values, dtype=float), np.asarray(radii, dtype=float)
    mean = values.mean(axis=-1)
    alpha_array = np.broadcast_to(alpha, mean.shape)
    sanitized_alpha = np.where(alpha_array > 0.0, alpha_array, 0.5)
    width = (
        np.sqrt(2.0 * np.log(1.0 / sanitized_alpha) * (radii ** 2).sum(axis=-1))
        / values.shape[-1]
    )
    width = np.where(alpha_array > 0.0, width, 0.0)
    return mean + width, mean - width, mean


def _alpha_for_values(weights: Any, values: Any) -> Any:
    
    mean_shape = values.shape[:-1]
    if len(mean_shape) == 3:  # R,H,G
        return np.broadcast_to(weights[:, :, None], mean_shape)
    if len(mean_shape) == 4:  # L,R,H,G
        return np.broadcast_to(weights[None, :, :, None], mean_shape)
    raise ValueError("unexpected certificate array shape")


def fixed_sequence_certificate(
    ucb: Any, lcb: Any, mean: Any, selection_eligible: Any, new_support: Any,
    alpha_safe: Any, alpha_harm: Any, grid: tuple[float, ...] = DOSE_GRID,
    use_safe: bool = True, use_harm: bool = True,
) -> dict[str, Any]:
    
    ucb, lcb, mean = np.asarray(ucb), np.asarray(lcb), np.asarray(mean)
    positive = np.asarray(grid[1:], dtype=float)
    selection_array = np.asarray(selection_eligible, dtype=bool)
    support_array = np.asarray(new_support, dtype=bool)
    if ucb.ndim not in (3, 4):
        raise ValueError("unexpected UCB shape")
    # R,H support broadcasts to all five looks; L,R,H gives each repeated look
    # its own rows/occupied-blocks qualification. Selection E remains frozen.
    target_shape = ucb.shape[:-1]
    try:
        selection_b = np.broadcast_to(selection_array, target_shape)
        support_b = np.broadcast_to(support_array, target_shape)
    except ValueError as error:
        raise ValueError("selection/support must broadcast to R,H or L,R,H") from error
    qualified_b = selection_b & support_b
    safe_pass = ((ucb[..., 1:] <= 0.0) & qualified_b[..., None] & use_safe)
    harm_pass = ((lcb[..., 1:] > 0.0) & qualified_b[..., None] & use_harm)
    safe_positive = np.cumprod(safe_pass, axis=-1).astype(bool)
    harm_positive = np.cumprod(harm_pass[..., ::-1], axis=-1).astype(bool)[..., ::-1]
    n_positive = len(positive)
    safe_count = safe_positive.sum(axis=-1)
    harm_count = harm_positive.sum(axis=-1)
    max_safe = np.where(
        safe_count > 0, positive[np.maximum(safe_count - 1, 0)], 0.0
    )
    min_harm = np.where(
        harm_count > 0, positive[np.clip(n_positive - harm_count, 0, n_positive - 1)], np.nan
    )
    conflict = bool(use_safe and use_harm) & (safe_positive & harm_positive).any(axis=-1)
    safe_claims = np.concatenate([np.zeros_like(safe_positive[..., :1]), safe_positive], axis=-1)
    harm_claims = np.concatenate([np.zeros_like(harm_positive[..., :1]), harm_positive], axis=-1)
    reason = np.zeros(ucb.shape[:-1], dtype=np.int8)
    reason = np.where(harm_count > 0, 3, reason)
    if LAMBDA_MIN in positive:
        lambda_index = int(np.flatnonzero(positive == LAMBDA_MIN)[0])
        stop_exact = ((safe_count == 0) & harm_positive[..., lambda_index])
        reason = np.where(stop_exact, 2, reason)
    now_fuse = (max_safe >= LAMBDA_MIN) & ~conflict & use_safe
    reason = np.where(now_fuse, 1, reason)
    reason = np.where(conflict, 4, reason)
    doses = np.where(reason == 1, max_safe, 0.0)
    reason = np.where(~selection_b, 5, reason)
    reason = np.where(selection_b & ~support_b, 6, reason)
    doses = np.where(qualified_b, doses, 0.0)
    return {
        "doses": doses,
        "safe_claims": safe_claims,
        "harm_claims": harm_claims,
        "reason": reason,
        "audit_failure": conflict,
        "max_safe_prefix": max_safe,
        "min_harm_suffix": min_harm,
        "ucb": ucb,
        "lcb": lcb,
        "mean": mean,
        "alpha_safe": np.asarray(alpha_safe),
        "alpha_harm": np.asarray(alpha_harm),
        "delta_safe_allocated": np.asarray(alpha_safe).sum(axis=-1),
        "delta_harm_allocated": np.asarray(alpha_harm).sum(axis=-1),
        "grid": tuple(grid),
        "k": N_CALIBRATION_BLOCKS,
    }


def _select_certificate_look(certificate: dict[str, Any], selected: Any) -> dict[str, Any]:
    
    selected = np.asarray(selected, dtype=int)
    repetitions = selected.shape[0]
    result = dict(certificate)
    for field in (
        "doses", "safe_claims", "harm_claims", "reason", "audit_failure",
        "max_safe_prefix", "min_harm_suffix", "ucb", "lcb", "mean",
    ):
        value = certificate[field]
        if value.ndim >= 2 and value.shape[0] == REPEATED_CALIBRATION_LOOKS:
            index_shape = (1, repetitions) + (1,) * (value.ndim - 2)
            index = selected.reshape(index_shape)
            result[field] = np.take_along_axis(value, index, axis=0)[0]
    result["selected_look"] = selected
    return result


def _v1_h_certificate(values: Any, radii: Any, selection_eligible: Any,
                      new_support: Any) -> dict[str, Any]:
    
    repetitions = values.shape[0]
    epsilon = DELTA_SAFE / (N_STATES * (len(DOSE_GRID) - 1))
    alpha = np.full((repetitions, N_STATES), epsilon, dtype=float)
    alpha_b = _alpha_for_values(alpha, values)
    ucb, _, mean = hoeffding_bounds(values, radii, alpha_b)
    qualified = selection_eligible & new_support
    safe_positive = (ucb[..., 1:] <= 0.0) & qualified[..., None]
    safe_claims = np.concatenate([np.zeros_like(safe_positive[..., :1]), safe_positive], axis=-1)
    any_safe = safe_positive.any(axis=-1)
    last = safe_positive.shape[-1] - 1 - np.argmax(safe_positive[..., ::-1], axis=-1)
    positive = np.asarray(DOSE_GRID[1:])
    doses = np.where(any_safe, positive[last], 0.0)
    reason = np.where(doses >= LAMBDA_MIN, 1, 0).astype(np.int8)
    reason = np.where(~selection_eligible, 5, reason)
    reason = np.where(selection_eligible & ~new_support, 6, reason)
    doses = np.where(qualified, doses, 0.0)
    zeros = np.zeros_like(safe_claims)
    return {
        "doses": doses, "safe_claims": safe_claims, "harm_claims": zeros,
        "reason": reason, "audit_failure": np.zeros_like(reason, dtype=bool),
        "max_safe_prefix": doses, "min_harm_suffix": np.full_like(doses, np.nan),
        "ucb": ucb, "lcb": mean, "mean": mean,
        "alpha_safe": alpha, "alpha_harm": np.zeros_like(alpha),
        "delta_safe_allocated": np.full(repetitions, DELTA_SAFE),
        "delta_harm_allocated": np.zeros(repetitions), "grid": DOSE_GRID,
        "k": N_CALIBRATION_BLOCKS, "selected_look": np.zeros(repetitions, dtype=int),
    }


def _binary_from_main(main: dict[str, Any], selection_eligible: Any,
                      new_support: Any) -> dict[str, Any]:
    binary = fixed_sequence_certificate(
        main["ucb"][..., [0, 4]], main["lcb"][..., [0, 4]], main["mean"][..., [0, 4]],
        selection_eligible, new_support, main["alpha_safe"], main["alpha_harm"],
        grid=BINARY_GRID,
    )
    shape = binary["doses"].shape + (len(DOSE_GRID),)
    safe = np.zeros(shape, dtype=bool)
    harm = np.zeros(shape, dtype=bool)
    safe[..., 4] = binary["safe_claims"][..., 1]
    harm[..., 4] = binary["harm_claims"][..., 1]
    binary["safe_claims"], binary["harm_claims"] = safe, harm
    binary["grid"] = DOSE_GRID
    binary["selected_look"] = np.zeros(binary["doses"].shape[0], dtype=int)
    return binary


def build_certificates(looks: list[dict[str, Any]], selection: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if len(looks) != REPEATED_CALIBRATION_LOOKS:
        raise ValueError("exactly five stored calibration looks are required")
    eligible, new_support = selection["eligible"], looks[0]["new_support"]
    all_new_support = np.stack([look["new_support"] for look in looks], axis=0)
    values = np.stack([look["values"] for look in looks], axis=0)
    radii = np.stack([look["radii"] for look in looks], axis=0)
    alpha_safe = _alpha_for_values(selection["safe_weights"], values)
    alpha_harm = _alpha_for_values(selection["harm_weights"], values)
    ucb, lcb, mean = bentkus_bounds(values, radii, alpha_safe, alpha_harm=alpha_harm)
    # Safe and harm budgets are explicit; no post-hoc minimum is taken.
    all_looks = fixed_sequence_certificate(
        ucb, lcb, mean, eligible, all_new_support,
        selection["safe_weights"], selection["harm_weights"],
    )
    zeros = np.zeros(all_looks["doses"].shape[1], dtype=int)
    main = _select_certificate_look(all_looks, zeros)
    total_safe_dose = all_looks["doses"].sum(axis=2)  # L,R; conflict-local doses excluded.
    selected = np.argmax(total_safe_dose, axis=0)  # earliest look wins a tie
    repeated = _select_certificate_look(all_looks, selected)

    one_values, one_radii = values[0], radii[0]
    repetitions = one_values.shape[0]
    equal = np.full((repetitions, N_STATES), DELTA_SAFE / N_STATES)
    equal_harm = np.full((repetitions, N_STATES), DELTA_HARM / N_STATES)
    equal_ucb, equal_lcb, equal_mean = bentkus_bounds(
        one_values, one_radii, _alpha_for_values(equal, one_values),
        alpha_harm=_alpha_for_values(equal_harm, one_values),
    )
    equal_cert = fixed_sequence_certificate(
        equal_ucb, equal_lcb, equal_mean, eligible, new_support, equal, equal_harm,
    )
    equal_cert["selected_look"] = np.zeros(repetitions, dtype=int)

    h_ucb, h_lcb, h_mean = hoeffding_bounds(
        one_values, one_radii, _alpha_for_values(selection["safe_weights"], one_values)
    )
    if DELTA_SAFE != DELTA_HARM:
        _, h_lcb, _ = hoeffding_bounds(
            one_values, one_radii, _alpha_for_values(selection["harm_weights"], one_values)
        )
    h_cert = fixed_sequence_certificate(
        h_ucb, h_lcb, h_mean, eligible, new_support,
        selection["safe_weights"], selection["harm_weights"],
    )
    h_cert["selected_look"] = np.zeros(repetitions, dtype=int)

    safe_cert = fixed_sequence_certificate(
        main["ucb"], main["lcb"], main["mean"], eligible, new_support,
        main["alpha_safe"], np.zeros_like(main["alpha_harm"]),
        use_safe=True, use_harm=False,
    )
    safe_cert["selected_look"] = np.zeros(repetitions, dtype=int)
    harm_cert = fixed_sequence_certificate(
        main["ucb"], main["lcb"], main["mean"], eligible, new_support,
        np.zeros_like(main["alpha_safe"]), main["alpha_harm"],
        use_safe=False, use_harm=True,
    )
    harm_cert["selected_look"] = np.zeros(repetitions, dtype=int)
    no_ucb = fixed_sequence_certificate(
        main["mean"], main["mean"], main["mean"], eligible, new_support,
        np.zeros_like(main["alpha_safe"]), np.zeros_like(main["alpha_harm"]),
    )
    no_ucb["selected_look"] = np.zeros(repetitions, dtype=int)
    v1 = _v1_h_certificate(one_values, one_radii, eligible, new_support)
    binary = _binary_from_main(main, eligible, new_support)
    return {
        "CDR-Tri": main,
        "equal-delta ablation": equal_cert,
        "Hoeffding-fixed-seq": h_cert,
        "v1-H_simultaneous_argmax": v1,
        "binary-Bentkus": binary,
        "safe-only": safe_cert,
        "harm-only": harm_cert,
        "no_UCB_invalid": no_ucb,
        "repeated_look_invalid": repeated,
    }


def exact_dose_risk(support: dict[str, Any]) -> Any:
    
    _require_numpy()
    result = np.zeros((N_STATES, len(DOSE_GRID)), dtype=float)
    doses = np.asarray(DOSE_GRID, dtype=float)
    for h in range(N_STATES):
        mask = support["h"] == h
        e, noise = support["e"][mask], support["noise"][mask]
        raw = support["gamma_by_state"][h] * e + noise
        cap = support["cap_by_state"][h]
        direction = support["q_by_state"][h] * np.clip(raw, -cap, cap)
        loss = (
            np.abs(e[:, None] - direction[:, None] * doses[None, :])
            - np.abs(e[:, None])
        )
        result[h] = (loss * support["conditional_prob"][mask, None]).sum(axis=0)
    return result


def exact_conditional_risk(support: dict[str, Any], caps: Any, doses: Any) -> Any:
    
    _require_numpy()
    caps, doses = np.asarray(caps, dtype=float), np.asarray(doses, dtype=float)
    repetitions = doses.shape[0]
    if caps.shape != doses.shape or doses.shape[1] != N_STATES:
        raise ValueError("caps and doses must both have shape (R,4)")
    result = np.zeros((repetitions, N_STATES), dtype=float)
    for h in range(N_STATES):
        mask = support["h"] == h
        e, noise = support["e"][mask], support["noise"][mask]
        raw = support["gamma_by_state"][h] * e + noise
        cap = caps[:, h][:, None]
        direction = support["q_by_state"][h] * np.clip(raw[None, :], -cap, cap)
        dose = doses[:, h][:, None]
        loss = np.abs(e[None, :] - dose * direction) - np.abs(e[None, :])
        result[:, h] = (loss * support["conditional_prob"][mask][None, :]).sum(axis=1)
    return result


def exact_active_probability(support: dict[str, Any]) -> Any:
    
    result = np.zeros(N_STATES, dtype=float)
    for h in range(N_STATES):
        mask = support["h"] == h
        raw = support["gamma_by_state"][h] * support["e"][mask] + support["noise"][mask]
        cap = support["cap_by_state"][h]
        direction = support["q_by_state"][h] * np.clip(raw, -cap, cap)
        active = (support["q_by_state"][h] > 0) & (np.abs(direction) > EPS)
        result[h] = np.sum(support["conditional_prob"][mask] * active)
    return result


def false_certificate_indicators(safe_claims: Any, harm_claims: Any, doses: Any,
                                 true_mu: Any) -> tuple[Any, Any, Any]:
    
    safe_claims = np.asarray(safe_claims, dtype=bool)
    harm_claims = np.asarray(harm_claims, dtype=bool)
    doses = np.asarray(doses, dtype=float)
    mu = np.asarray(true_mu, dtype=float)
    if mu.ndim == 2:
        mu = mu[None, :, :]
    safe_bad_cells = safe_claims & (mu > RISK_TOL)
    dose_indices = np.rint(doses * 4).astype(int)
    deployed_mu = np.take_along_axis(
        np.broadcast_to(mu, safe_claims.shape), dose_indices[..., None], axis=-1
    )[..., 0]
    deployed_bad = (doses > 0.0) & (deployed_mu > RISK_TOL)
    safe_false = safe_bad_cells.any(axis=-1) | deployed_bad
    harm_false = (harm_claims & (mu <= RISK_TOL)).any(axis=-1)
    return safe_false, harm_false, safe_false | harm_false


def records_from_certificates(certificates: dict[str, dict[str, Any]],
                              deployment_support: dict[str, Any],
                              condition: str) -> dict[str, dict[str, Any]]:
    true_mu = exact_dose_risk(deployment_support)
    active_probability = exact_active_probability(deployment_support)
    state_probs = deployment_support["state_probs"]
    drift = condition == "conditional_drift_safe_to_harm"
    records = {}
    for method, certificate in certificates.items():
        doses = certificate["doses"]
        safe_false, harm_false, joint_false = false_certificate_indicators(
            certificate["safe_claims"], certificate["harm_claims"], doses, true_mu
        )
        dose_indices = np.rint(doses * 4).astype(int)
        conditional = true_mu[np.arange(N_STATES)[None, :], dose_indices]
        first_excess = conditional @ state_probs
        first_exposure = ((doses > 0.0) * active_probability[None, :]) @ state_probs
        first_mean_dose = doses @ state_probs
        if drift:
            post_doses = np.zeros_like(doses)
            post_conditional = np.zeros_like(conditional)
            post_excess = post_conditional @ state_probs
            expected = delayed_revocation_excess(first_excess, post_excess)
            conditional_horizon = delayed_revocation_excess(conditional, post_conditional)
            active_coverage = first_exposure / N_CALIBRATION_BLOCKS
            mean_dose = first_mean_dose / N_CALIBRATION_BLOCKS
            first_block_report = first_excess
            post_report = post_excess
        else:
            expected = first_excess
            conditional_horizon = conditional
            active_coverage = first_exposure
            mean_dose = first_mean_dose
            first_block_report = None
            post_report = None
        reason = certificate["reason"]
        actionable = np.isin(reason, ACTIONABLE_REASONS).any(axis=1)
        records[method] = {
            "safe_false": safe_false.any(axis=1),
            "harm_false": harm_false.any(axis=1),
            "joint_false": joint_false.any(axis=1),
            "safe_false_by_layer": safe_false,
            "harm_false_by_layer": harm_false,
            "expected_excess": expected,
            "expected_violation": np.asarray([is_expected_violation(x) for x in expected]),
            "conditional_excess_by_layer": conditional_horizon,
            "active_coverage": active_coverage,
            "mean_dose": mean_dose,
            "first_exposure": first_exposure,
            "first_exposed_block_excess": first_block_report,
            "post_revocation_expected_excess": post_report,
            "now_fuse": (reason == 1).any(axis=1),
            "stop_exact": (reason == 2).any(axis=1),
            "high_dose_harm_only": (reason == 3).any(axis=1),
            "inconclusive": ~actionable,
            "audit_failure": certificate["audit_failure"].any(axis=1),
            "reason_by_layer": reason,
            "selected_look": certificate["selected_look"],
            "delta_safe_allocated": certificate["delta_safe_allocated"],
            "delta_harm_allocated": certificate["delta_harm_allocated"],
        }
    return records


def simulate_condition_batch(condition: str, repetitions: int, seed_sequence: Any) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    children = seed_sequence.spawn(1 + REPEATED_CALIBRATION_LOOKS)
    selection_rng = np.random.default_rng(children[0])
    calibration_rngs = [np.random.default_rng(child) for child in children[1:]]
    selection_support = make_support(condition, "selection")
    calibration_support = make_support(condition, "calibration")
    deployment_support = make_support(condition, "deployment")
    selection_data = _sample_support(selection_rng, selection_support, repetitions, SELECTION_DAYS)
    selection = build_selection_design(selection_data)
    looks = []
    for rng in calibration_rngs:
        calibration_data = _sample_support(
            rng, calibration_support, repetitions, CALIBRATION_DAYS
        )
        looks.append(_daily_layer_arrays(calibration_data, calibration_support))
    certificates = build_certificates(looks, selection)
    records = records_from_certificates(certificates, deployment_support, condition)
    return {"condition": condition, "records": records}


def wilson_interval(successes: int, total: int,
                    z: float = 1.959963984540054) -> list[float]:
    if total < 1:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _mean_summary(values: Any) -> dict[str, Any]:
    if values is None:
        return {"mean": None, "monte_carlo_error": None, "n": 0}
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": None, "monte_carlo_error": None, "n": 0}
    error = float(array.std(ddof=1) / math.sqrt(array.size)) if array.size > 1 else 0.0
    return {"mean": float(array.mean()), "monte_carlo_error": error, "n": int(array.size)}


def _rate_summary(indicator: Any) -> dict[str, Any]:
    array = np.asarray(indicator, dtype=bool)
    successes, total = int(array.sum()), int(array.size)
    p = successes / total
    return {
        "rate": p,
        "wilson95": wilson_interval(successes, total),
        "monte_carlo_error": math.sqrt(p * (1.0 - p) / total),
        "successes": successes,
        "n": total,
    }


def _merge_batches(batches: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged = {}
    for method in METHODS:
        method_record = {}
        for field, value in batches[0]["records"][method].items():
            if value is None:
                method_record[field] = None
            else:
                method_record[field] = np.concatenate([
                    batch["records"][method][field] for batch in batches
                ])
        merged[method] = method_record
    return merged


def aggregate_records(records: dict[str, dict[str, Any]], condition: str,
                      repetitions: int) -> dict[str, Any]:
    methods = {}
    groups = {"compliant": [], "noncompliant": []}
    for method in METHODS:
        record = records[method]
        status = assumption_status(condition, method)
        groups[status].append(method)
        reason_by_layer = {}
        for h in range(N_STATES):
            reason_by_layer[str(h)] = {
                name: _rate_summary(record["reason_by_layer"][:, h] == code)
                for code, name in REASON_NAMES.items()
            }
        methods[method] = {
            "compliance": status,
            "claim_scope": CLAIM_SCOPE[method],
            "joint_guarantee": METHOD_GUARANTEES[method],
            "time_protocol": (
                "NONCOMPLIANT five complete calibration looks; favorable total-safe-dose selection; not anytime"
                if method == "repeated_look_invalid" else "one frozen final calibration look"
            ),
            "safe_false": _rate_summary(record["safe_false"]),
            "harm_false": _rate_summary(record["harm_false"]),
            "joint_false": _rate_summary(record["joint_false"]),
            "safe_false_by_layer": {
                str(h): _rate_summary(record["safe_false_by_layer"][:, h])
                for h in range(N_STATES)
            },
            "harm_false_by_layer": {
                str(h): _rate_summary(record["harm_false_by_layer"][:, h])
                for h in range(N_STATES)
            },
            "expected_violation": _rate_summary(record["expected_violation"]),
            "expected_excess": _mean_summary(record["expected_excess"]),
            "conditional_excess_by_layer": {
                str(h): _mean_summary(record["conditional_excess_by_layer"][:, h])
                for h in range(N_STATES)
            },
            "active_coverage": _mean_summary(record["active_coverage"]),
            "mean_dose": _mean_summary(record["mean_dose"]),
            "first_exposure": _mean_summary(record["first_exposure"]),
            "first_exposed_block_excess": _mean_summary(record["first_exposed_block_excess"]),
            "post_revocation_expected_excess": _mean_summary(record["post_revocation_expected_excess"]),
            "revocation_after_blocks": 1 if condition == "conditional_drift_safe_to_harm" else None,
            "now_fuse": _rate_summary(record["now_fuse"]),
            "stop_exact": _rate_summary(record["stop_exact"]),
            "high_dose_harm_only": _rate_summary(record["high_dose_harm_only"]),
            "inconclusive": _rate_summary(record["inconclusive"]),
            "audit_failure": _rate_summary(record["audit_failure"]),
            "reason_by_layer": reason_by_layer,
            "selected_look": _mean_summary(record["selected_look"]),
            "delta_safe_allocated": _mean_summary(record["delta_safe_allocated"]),
            "delta_harm_allocated": _mean_summary(record["delta_harm_allocated"]),
            "repetitions": repetitions,
        }
    return {
        "assumption": CONDITION_ASSUMPTIONS[condition],
        "assumption_groups": groups,
        "methods": methods,
    }


def exact_dgp_truth(condition: str) -> dict[str, Any]:
    calibration = exact_dose_risk(make_support(condition, "calibration"))
    deployment = exact_dose_risk(make_support(condition, "deployment"))
    return {
        "calibration_mu_by_layer_dose": calibration.tolist(),
        "deployment_mu_by_layer_dose": deployment.tolist(),
        "all_positive_doses_unsafe": bool(np.all(deployment[:, 1:] > RISK_TOL)),
        "null_at_lambda_min": bool(np.all(np.abs(deployment[:, 1]) <= RISK_TOL)),
        "all_positive_doses_beneficial": bool(np.all(deployment[:, 1:] < -RISK_TOL)),
        "note": "These are exact finite-atom sums, not Monte Carlo or finite-test estimates.",
    }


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
        records = _merge_batches(batches)
        condition_reports[condition] = aggregate_records(records, condition, repetitions)
        condition_reports[condition]["protocol"] = protocol_metadata()
        condition_reports[condition]["exact_dgp_truth"] = exact_dgp_truth(condition)
    special_reports = {}
    if "all_unsafe" in condition_reports:
        special_reports["all_unsafe"] = {
            "conditioning": "All repetitions are drawn from the exact all-positive-mu DGP; no estimated event is used for conditioning.",
            "harm_power_note": "For CDR-Tri, stop_exact at .25 requires four consecutive descending LCB>0 passes at 1,.75,.5,.25; power may be low.",
            "methods": {
                method: {
                    "P_stop_exact_given_all_unsafe": condition_reports["all_unsafe"]["methods"][method]["stop_exact"],
                    "inconclusive": condition_reports["all_unsafe"]["methods"][method]["inconclusive"],
                    "high_dose_harm_only": condition_reports["all_unsafe"]["methods"][method]["high_dose_harm_only"],
                    "harm_false": condition_reports["all_unsafe"]["methods"][method]["harm_false"],
                }
                for method in METHODS
            },
        }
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
            "interpretation": "Monte Carlo rates only; every within-repetition deployment risk is exact.",
            "finite_test_sample_used": False,
            "post_hoc_min_bound": False,
        },
        "protocol": protocol_metadata(),
        "conditions": condition_reports,
        "special_reports": special_reports,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="Condition names (space- or comma-separated), or 'all'. Default: all.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
        output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.repetitions} repetitions to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
