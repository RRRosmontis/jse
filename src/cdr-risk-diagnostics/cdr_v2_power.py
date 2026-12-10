#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

from cdr_v2 import bentkus_normalized_ucb

try:
    import numpy as np
except ModuleNotFoundError:  # Keep protocol tests and --help standard-library only.
    np = None

K_CANDIDATES = (25, 50, 100, 130, 200, 400)
DEFAULT_REPETITIONS = 2000
POWER_SEED = 20261123
DEFAULT_OUTPUT = "cdr_v2_power.json"
DELTA_SAFE = 0.05
DELTA_HARM = 0.05
SELECTION_MIN_OCCUPIED_DAYS = 30
SELECTION_MIN_ROWS = 100
NEW_PERIOD_MIN_ROWS = 100
NEW_PERIOD_MIN_BLOCKS = 5
LAMBDA_MIN = 0.25
ACTIVE_COVERAGE_TARGET = 0.10
POWER_TARGET = 0.80
BLOCK_DAYS = 14
EPS = 1e-12


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("NumPy/SciPy are required for numerical power planning")


def allocate_alphas(selection_design: dict[str, dict[str, int]],
                    layers: Iterable[str]) -> tuple[list[str], dict[str, float], dict[str, float]]:
    
    layers = list(layers)
    if set(selection_design) != set(layers):
        raise ValueError("selection design must exactly match layers")
    eligible = [
        h for h in layers
        if selection_design[h]["occupied_days"] >= SELECTION_MIN_OCCUPIED_DAYS
        and selection_design[h]["rows"] >= SELECTION_MIN_ROWS
    ]
    denominator = sum(math.sqrt(selection_design[h]["occupied_days"]) for h in eligible)
    if denominator <= 0.0:
        raise ValueError("no layer belongs to the frozen selection family")
    alpha_safe, alpha_harm = {}, {}
    for h in layers:
        if h in eligible:
            numerator = math.sqrt(selection_design[h]["occupied_days"])
            alpha_safe[h] = DELTA_SAFE * numerator / denominator
            alpha_harm[h] = DELTA_HARM * numerator / denominator
        else:
            alpha_safe[h] = alpha_harm[h] = 0.0
    return eligible, alpha_safe, alpha_harm


def wilson_interval(successes: int, total: int,
                    z: float = 1.959963984540054) -> list[float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("invalid binomial counts")
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)
    ) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _rate_from_count(successes: int, total: int) -> dict[str, Any]:
    probability = successes / total
    return {
        "probability": probability,
        "wilson95": wilson_interval(successes, total),
        "mcse": math.sqrt(probability * (1.0 - probability) / total),
        "successes": successes,
        "repetitions": total,
    }


def _report_at_k(report: dict[str, Any], k: int) -> dict[str, Any]:
    return report[str(k)] if str(k) in report else report[k]


def power_decision(power_by_k: dict[str, Any]) -> dict[str, Any]:
    
    passing_now = [
        k for k in K_CANDIDATES if k <= 130
        and _report_at_k(power_by_k, k)["success"]["wilson95"][0] >= POWER_TARGET
    ]
    if passing_now:
        frozen = min(passing_now)
        return {
            "decision": "now_fuse",
            "frozen_K": frozen,
            "planning_K": None,
            "rule": "minimum K<=130 with success Wilson lower bound>=0.80",
            "stop_exact_used": False,
        }
    passing_later = [
        k for k in (200, 400)
        if _report_at_k(power_by_k, k)["success"]["wilson95"][0] >= POWER_TARGET
    ]
    if passing_later:
        return {
            "decision": "continue_collection",
            "frozen_K": None,
            "planning_K": min(passing_later),
            "rule": "K=200 or 400 meets the same Wilson-lower-bound rule; planning only",
            "stop_exact_used": False,
            "warning": "K>25 reuses selection blocks and supplies no new empirical information",
        }
    return {
        "decision": "stop_for_infeasibility",
        "frozen_K": None,
        "planning_K": None,
        "rule": "no candidate K has success Wilson lower bound>=0.80",
        "stop_exact_used": False,
        "not_a_harm_claim": True,
    }


def bentkus_table(k_blocks: int, alpha: float) -> Any:
    
    _require_numpy()
    if k_blocks < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("invalid Bentkus table inputs")
    return np.asarray([
        bentkus_normalized_ucb(k, k_blocks, alpha)
        for k in range(k_blocks + 1)
    ], dtype=float)


def precompute_tables(design: dict[str, Any], k_blocks: int) -> dict[str, Any]:
    return {
        h: bentkus_table(k_blocks, design["alpha_safe"][h])
        for h in design["layers"] if h in design["eligible_frozen"]
    }


def _floor_indices(sum_y: Any, k_blocks: int) -> Any:
    indices = np.floor(sum_y + 1e-12).astype(int)
    return np.clip(indices, 0, k_blocks)


def bentkus_bounds_vectorized(values: Any, radii: Any, table: Any) -> tuple[Any, Any]:
    
    _require_numpy()
    values = np.asarray(values, dtype=float)
    radii = np.asarray(radii, dtype=float)
    table = np.asarray(table, dtype=float)
    if values.shape != radii.shape or values.ndim < 1:
        raise ValueError("values/radii must have equal (...,K) shapes")
    k_blocks = values.shape[-1]
    if table.shape != (k_blocks + 1,) or k_blocks < 1:
        raise ValueError("invalid Bentkus table shape")
    if np.any(radii < 0.0) or np.any(np.abs(values) > radii + 1e-9):
        raise ValueError("invalid heterogeneous radii")
    common = np.max(2.0 * radii, axis=-1)
    positive = common > EPS
    safe_common = np.where(positive, common, 1.0)
    sum_u = np.sum((values + radii) / safe_common[..., None], axis=-1)
    sum_l = np.sum((radii - values) / safe_common[..., None], axis=-1)
    normalized_u = table[_floor_indices(sum_u, k_blocks)]
    normalized_l = table[_floor_indices(sum_l, k_blocks)]
    mean_values = values.mean(axis=-1)
    mean_radii = radii.mean(axis=-1)
    ucb = common * normalized_u - mean_radii
    lcb = mean_radii - common * normalized_l
    # cdr_v2 returns the sample mean when the common range is zero.
    ucb = np.where(positive, ucb, mean_values)
    lcb = np.where(positive, lcb, mean_values)
    return ucb, lcb


def sequence_decisions_vectorized(ucb: Any, lcb: Any, qualified: Any,
                                  positive_grid: tuple[float, ...],
                                  lambda_min: float = LAMBDA_MIN) -> dict[str, Any]:
    
    _require_numpy()
    ucb, lcb = np.asarray(ucb), np.asarray(lcb)
    qualified = np.asarray(qualified, dtype=bool)
    if ucb.shape != lcb.shape or ucb.ndim != 2 or ucb.shape[1] != len(positive_grid):
        raise ValueError("invalid vectorized sequence inputs")
    if qualified.shape != (ucb.shape[0],):
        raise ValueError("invalid qualification shape")
    grid = np.asarray(positive_grid, dtype=float)
    n_grid = len(grid)
    safe_pass = (ucb <= 0.0) & qualified[:, None]
    harm_pass = (lcb > 0.0) & qualified[:, None]

    safe_failure = ~safe_pass
    safe_has_failure = safe_failure.any(axis=1)
    safe_count = np.where(
        safe_has_failure, safe_failure.argmax(axis=1), n_grid
    )
    reversed_harm_failure = ~harm_pass[:, ::-1]
    harm_has_failure = reversed_harm_failure.any(axis=1)
    harm_count = np.where(
        harm_has_failure, reversed_harm_failure.argmax(axis=1), n_grid
    )
    max_safe = np.where(
        safe_count > 0, grid[np.maximum(safe_count - 1, 0)], 0.0
    )
    min_harm = np.where(
        harm_count > 0, grid[n_grid - np.maximum(harm_count, 1)], np.nan
    )
    conflict = (
        (safe_count > 0) & (harm_count > 0) & (max_safe >= min_harm)
    )
    stop_exact = (
        (safe_count == 0) & (harm_count > 0)
        & (min_harm <= lambda_min + EPS)
    )
    # A conflict is a local audit failure, never an active/successful safe dose.
    final_safe_dose = np.where(conflict, 0.0, max_safe)
    return {
        "final_safe_dose": final_safe_dose,
        "conflict": conflict,
        "stop_exact": stop_exact,
        "safe_count": safe_count,
        "harm_count": harm_count,
        "max_safe_before_conflict": max_safe,
        "min_harm": min_harm,
    }


def block_support_arrays(weight: Any, layer_values: Any, q: Any, direction: Any,
                         block_id: Any, layers: list[str], n_blocks: int,
                         block_days: int = BLOCK_DAYS) -> tuple[Any, Any]:
    
    _require_numpy()
    weight = np.asarray(weight, dtype=float)
    layer_values = np.asarray(layer_values, dtype=str)
    q = np.asarray(q, dtype=float)
    direction = np.asarray(direction, dtype=float)
    block_id = np.asarray(block_id, dtype=int)
    if not (len(weight) == len(layer_values) == len(q) == len(direction) == len(block_id)):
        raise ValueError("row input lengths differ")
    if np.any(block_id < 0) or np.any(block_id >= n_blocks):
        raise ValueError("block index outside design")
    active_row = (q > 0.0) & (np.abs(direction) > 1e-12)
    row_counts = np.empty((len(layers), n_blocks), dtype=int)
    active_weight = np.empty((len(layers), n_blocks), dtype=float)
    for i, h in enumerate(layers):
        mask = layer_values == h
        row_counts[i] = np.bincount(block_id[mask], minlength=n_blocks)
        active_weight[i] = np.bincount(
            block_id, weights=weight * mask * active_row, minlength=n_blocks
        ) / block_days
    return row_counts, active_weight


def evaluate_k(design: dict[str, Any], indices: Any,
               tables: dict[str, Any] | None = None) -> dict[str, Any]:
    
    _require_numpy()
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 2:
        raise ValueError("indices must have shape (B,K)")
    repetitions, k_blocks = indices.shape
    n_original = design["values"].shape[-1]
    if np.any(indices < 0) or np.any(indices >= n_original):
        raise ValueError("bootstrap block index outside original blocks")
    if tables is None:
        tables = precompute_tables(design, k_blocks)
    layers = design["layers"]
    positive_grid = tuple(float(x) for x in design["grid"] if x > 0.0)

    # Advanced indexing retains whole blocks; every layer/dose below uses `indices`.
    sampled_counts = design["row_counts"][:, indices]  # H x B x K
    resampled_rows = sampled_counts.sum(axis=2).T
    resampled_occupied_blocks = (sampled_counts > 0).sum(axis=2).T
    active_mean = design["active_weight"][:, indices].mean(axis=2).T

    final_safe = np.zeros((repetitions, len(layers)), dtype=float)
    conflicts = np.zeros_like(final_safe, dtype=bool)
    stop_exact = np.zeros_like(final_safe, dtype=bool)
    qualified = np.zeros_like(final_safe, dtype=bool)
    for i, h in enumerate(layers):
        if h not in design["eligible_frozen"]:
            continue
        qualified[:, i] = (
            (resampled_rows[:, i] >= NEW_PERIOD_MIN_ROWS)
            & (resampled_occupied_blocks[:, i] >= NEW_PERIOD_MIN_BLOCKS)
        )
        ucb = np.empty((repetitions, len(positive_grid)), dtype=float)
        lcb = np.empty_like(ucb)
        for j, dose in enumerate(positive_grid):
            dose_index = design["grid"].index(dose)
            values = design["values"][i, dose_index, indices]
            radii = design["radii"][i, dose_index, indices]
            ucb[:, j], lcb[:, j] = bentkus_bounds_vectorized(
                values, radii, tables[h]
            )
        result = sequence_decisions_vectorized(
            ucb, lcb, qualified[:, i], positive_grid
        )
        final_safe[:, i] = result["final_safe_dose"]
        conflicts[:, i] = result["conflict"]
        stop_exact[:, i] = result["stop_exact"]

    any_conflict = conflicts.any(axis=1)
    layer_safe = final_safe > 0.0
    active_coverage = np.sum(active_mean * layer_safe, axis=1)
    success = (active_coverage >= ACTIVE_COVERAGE_TARGET) & ~any_conflict
    return {
        "success": success,
        "active_coverage": active_coverage,
        "any_safe": layer_safe.any(axis=1),
        "any_conflict": any_conflict,
        "stop_exact": stop_exact.any(axis=1),
        "layer_safe": layer_safe,
        "layer_stop_exact": stop_exact,
        "final_safe_dose": final_safe,
        "qualified_new_period": qualified,
        "resampled_rows": resampled_rows,
        "resampled_occupied_blocks": resampled_occupied_blocks,
        "active_weight_mean": active_mean,
        "shared_block_indices": True,
    }


def _mean_and_mcse(values: Any) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    n = values.size
    mcse = float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": float(values.mean()), "mcse": mcse, "repetitions": n}


def summarize_k(raw: dict[str, Any], layers: list[str]) -> dict[str, Any]:
    repetitions = len(raw["success"])
    layer_output = {}
    for i, h in enumerate(layers):
        layer_output[h] = {
            "safe": _rate_from_count(int(raw["layer_safe"][:, i].sum()), repetitions),
            "stop_exact": _rate_from_count(int(raw["layer_stop_exact"][:, i].sum()), repetitions),
            "qualified_new_period": _rate_from_count(
                int(raw["qualified_new_period"][:, i].sum()), repetitions
            ),
        }
    return {
        "success": _rate_from_count(int(raw["success"].sum()), repetitions),
        "mean_active": _mean_and_mcse(raw["active_coverage"]),
        "any_safe": _rate_from_count(int(raw["any_safe"].sum()), repetitions),
        "conflict": _rate_from_count(int(raw["any_conflict"].sum()), repetitions),
        "stop_exact": _rate_from_count(int(raw["stop_exact"].sum()), repetitions),
        "layers": layer_output,
        "shared_block_indices": raw["shared_block_indices"],
    }


def plan_power(design: dict[str, Any], repetitions: int = DEFAULT_REPETITIONS,
               seed: int = POWER_SEED) -> dict[str, Any]:
    _require_numpy()
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    rng = np.random.default_rng(seed)
    n_original = design["values"].shape[-1]
    output = {}
    for k_blocks in K_CANDIDATES:
        indices = rng.integers(0, n_original, size=(repetitions, k_blocks))
        tables = precompute_tables(design, k_blocks)
        raw = evaluate_k(design, indices, tables)
        output[str(k_blocks)] = summarize_k(raw, design["layers"])
    return {
        "power_by_K": output,
        "decision": power_decision(output),
        "repetitions": repetitions,
        "seed": seed,
    }


def prepare_power_design(run_root: Path | str, unit: str) -> dict[str, Any]:
    
    _require_numpy()
    # Lazy import: pandas/NumPy are not needed for standard-library protocol tests.
    from cdr_replay import (
        GRID, LAYERS, add_direction, add_reliability, build_fast,
        load_prepared, read_json, sha256_file,
    )

    root = Path(run_root)
    selection_path = root / "selection" / unit / "selection.json"
    selection = read_json(selection_path)
    if selection["unit"] != unit or selection["calibration_labels_used"] is not False \
            or selection["test_labels_used"] is not False:
        raise RuntimeError("invalid or contaminated selection receipt")
    if list(selection["layers"]) != list(LAYERS) or tuple(selection["dose_grid"]) != tuple(GRID):
        raise RuntimeError("selection layers/grid differ from frozen replay design")
    frame = load_prepared(root, unit, "validation")
    directed = add_direction(
        add_reliability(frame, selection["gates"]),
        selection["gates"], selection["caps"],
    )
    if directed.scenario.nunique() != 22 or directed.seed.nunique() != 3:
        raise RuntimeError("all 22 scenarios and 3 seeds must be retained")
    blocks = build_fast(directed, LAYERS, selection["caps"], GRID)
    if len(blocks["blocks"]) != 25 or len(blocks["used_dates"]) != 350:
        raise RuntimeError("validation2022 must produce exactly 25 complete blocks")

    selection_design = {}
    layer_column = directed.layer.to_numpy(dtype=str)
    for h in LAYERS:
        mask = layer_column == h
        selection_design[h] = {
            "rows": int(mask.sum()),
            "occupied_days": int(directed.loc[mask, "target_date"].nunique()),
        }
    eligible, alpha_safe, alpha_harm = allocate_alphas(selection_design, LAYERS)

    values = np.empty((len(LAYERS), len(GRID), 25), dtype=float)
    radii = np.empty_like(values)
    for i, h in enumerate(LAYERS):
        for j, dose in enumerate(GRID):
            cells = blocks["cells"][(h, dose)]
            values[i, j] = [cell["value"] for cell in cells]
            radii[i, j] = [cell["half_radius"] for cell in cells]

    block_lookup = {
        day.strftime("%Y-%m-%d"): i // BLOCK_DAYS
        for i, day in enumerate(blocks["used_dates"])
    }
    used = directed.target_date.isin(list(block_lookup))
    part = directed.loc[used]
    block_id = part.target_date.map(block_lookup).to_numpy(dtype=int)
    row_counts, active_weight = block_support_arrays(
        part.weight.to_numpy(dtype=float), part.layer.to_numpy(dtype=str),
        part.q.to_numpy(dtype=float), part.direction.to_numpy(dtype=float),
        block_id, list(LAYERS), 25,
    )
    for i, h in enumerate(LAYERS):
        if int(row_counts[i].sum()) != blocks["occupancy"][h]["rows"] \
                or int((row_counts[i] > 0).sum()) != blocks["occupancy"][h]["occupied_blocks"]:
            raise AssertionError("row support disagrees with build_fast")
    return {
        "unit": unit,
        "layers": list(LAYERS),
        "grid": list(GRID),
        "cells": blocks["cells"],
        "complete_block_dates": blocks["blocks"],
        "values": values,
        "radii": radii,
        "row_counts": row_counts,
        "active_weight": active_weight,
        "selection_design": selection_design,
        "eligible_frozen": eligible,
        "alpha_safe": alpha_safe,
        "alpha_harm": alpha_harm,
        "provenance": {
            "selection_path": str(selection_path),
            "selection_sha256": sha256_file(selection_path),
            "prepared_validation_sha256": selection["selection_input_sha256"],
            "selection_period": selection["selection_period"],
            "complete_blocks": 25,
            "used_days": 350,
            "excluded_tail_days": len(blocks["excluded_tail"]),
            "scenarios": 22,
            "seeds": 3,
            "selected_cap_quantile": selection["selected_cap_quantile"],
        },
    }


def run_unit(run_root: Path | str, unit: str,
             repetitions: int = DEFAULT_REPETITIONS) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    design = prepare_power_design(run_root, unit)
    planned = plan_power(design, repetitions=repetitions, seed=POWER_SEED)
    return {
        "unit": unit,
        "protocol": {
            "phase": "2022_selection_only_whole_block_plugin_power",
            "K_candidates": list(K_CANDIDATES),
            "repetitions": repetitions,
            "seed": POWER_SEED,
            "bootstrap": "with replacement; one whole-block index matrix shared by all layers and doses",
            "delta_safe": DELTA_SAFE,
            "delta_harm": DELTA_HARM,
            "alpha_safe_allocated": sum(design["alpha_safe"].values()),
            "alpha_harm_allocated": sum(design["alpha_harm"].values()),
            "alpha_reallocated_after_bootstrap": False,
            "new_period_min_rows": NEW_PERIOD_MIN_ROWS,
            "new_period_min_blocks": NEW_PERIOD_MIN_BLOCKS,
            "active_coverage_target": ACTIVE_COVERAGE_TARGET,
            "power_target_wilson_lower": POWER_TARGET,
            "K130_approx_years": 130 * BLOCK_DAYS / 365.25,
            "future_power_guarantee": False,
            "K_gt_25_new_empirical_information": False,
        },
        "provenance": design["provenance"],
        "selection_design": design["selection_design"],
        "eligible_frozen": design["eligible_frozen"],
        "alpha_safe": design["alpha_safe"],
        "alpha_harm": design["alpha_harm"],
        **planned,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_unit(args.run_root, args.unit, args.repetitions)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Direct write avoids filesystems where atomic rename returns ENOSYS.
    output.write_text(text, encoding="utf-8")
    print(f"Wrote selection-only plug-in power report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
