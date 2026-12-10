#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cdr_fusion"))
from cdr_core import hoeffding_ucb  # noqa: E402

COUNTRIES = ["FRA", "DEU", "BEL"]
SEEDS = [11, 22, 33]
SCENARIOS = ("natural", *(f"random{x}_p{p}" for x in (10, 30, 50) for p in (101, 202, 303)),
             *(f"block{x}_p{p}" for x in (1, 3, 7) for p in (101, 202, 303)),
             "delay1", "delay3", "delay7")
BLOCK = 14
DELTA = 0.05


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_protocol(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_unit(csv: Path, selection: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_csv(csv)
    frame["target_date"] = pd.to_datetime(frame.target_date, errors="raise")
    required = {"country", "scenario", "seed", "target_date", "y_true", "y_pred_local",
                "y_pred_cross", "missing_ratio", "recency"}
    if not required.issubset(frame.columns):
        raise ValueError(f"missing columns: {required - set(frame.columns)}")
    if len(frame) != 71874 or frame.target_date.nunique() != 363:
        raise ValueError("unexpected 2023 development grid")
    if frame.target_date.min() < pd.Timestamp("2023-01-01") or frame.target_date.max() > pd.Timestamp("2023-12-29"):
        raise ValueError("development period is not 2023")
    if set(frame.country) != set(COUNTRIES) or set(frame.seed) != set(SEEDS):
        raise ValueError("invalid country/seed roster")
    if set(frame.scenario) != set(SCENARIOS):
        raise ValueError("scenario roster incomplete")
    if not np.isfinite(frame[["y_true", "y_pred_local", "y_pred_cross",
                              "missing_ratio", "recency"]].to_numpy(float)).all():
        raise ValueError("nonfinite development row")
    gates = json.loads(selection.read_text(encoding="utf-8"))
    if gates.get("test_labels_used") is not False or gates.get("calibration_labels_used") is not False:
        raise ValueError("selection provenance invalid")
    if set(gates["layers"]) != {f"{c}|{b}" for c in COUNTRIES for b in range(4)}:
        raise ValueError("layer roster changed")
    if list(gates["dose_grid"]) != [0.0, 0.25, 0.5, 0.75, 1.0]:
        raise ValueError("dose grid changed")
    return frame, gates


def prepare_frame(frame: pd.DataFrame, gates: dict[str, Any], q_mode: str) -> pd.DataFrame:
    out = frame.copy()
    missing = out.missing_ratio.to_numpy(float)
    recency = out.recency.to_numpy(float)
    bm = out.country.map(lambda c: gates["gates"][c]["beta_missing"]).to_numpy(float)
    br = out.country.map(lambda c: gates["gates"][c]["beta_recency"]).to_numpy(float)
    if q_mode == "none":
        q = np.ones(len(out), float)
    elif q_mode == "full":
        q = np.exp(-bm * missing - br * recency / 28.0)
        q[(missing >= 1.0) | (recency >= 28.0)] = 0.0
    else:
        raise ValueError(q_mode)
    out["q"] = q
    out["alpha"] = out.country.map(lambda c: gates["gates"][c]["alpha_base_02"]).to_numpy(float)
    out["raw_direction"] = out.alpha * (out.y_pred_cross.to_numpy(float) - out.y_pred_local.to_numpy(float))
    out["reliability_bin"] = 2 * (missing > 0.1).astype(int) + (recency > 0.0).astype(int)
    out["layer"] = out.country.astype(str) + "|" + out.reliability_bin.astype(str)
    return out


def selection_cap_wide(validation: pd.DataFrame, gates: dict[str, Any]) -> dict[str, float]:
    if set(validation.country) != set(COUNTRIES) or len(validation) != 71478:
        raise ValueError("unexpected 2022 validation frame")
    out = {}
    for country in COUNTRIES:
        part = validation[validation.country == country]
        raw = gates["gates"][country]["alpha_base_02"] * (
            part.y_pred_cross.to_numpy(float) - part.y_pred_local.to_numpy(float))
        out[country] = max(float(np.max(np.abs(raw))), 1e-6)
    return out


def group_names(layers: list[str], mode: str) -> tuple[list[str], dict[str, str]]:
    if mode == "global":
        return ["ALL"], {h: "ALL" for h in layers}
    if mode == "country":
        return COUNTRIES, {h: h.split("|")[0] for h in layers}
    if mode == "layer12":
        return layers, {h: h for h in layers}
    raise ValueError(mode)


def build_arrays(frame: pd.DataFrame, gates: dict[str, Any], cfg: dict[str, Any],
                 cap_wide: dict[str, float]) -> dict[str, Any]:
    scenarios = ["natural"] if cfg["scenarios"] == "natural" else sorted(set(frame.scenario))
    selected = frame[frame.scenario.isin(scenarios)].copy()
    if selected.groupby("target_date").size().nunique() != 1:
        raise ValueError("incomplete date design")
    dates = sorted(selected.target_date.unique())
    if any((b - a).days != 1 for a, b in zip(dates, dates[1:])):
        raise ValueError("nonconsecutive calibration dates")
    q = selected.q.to_numpy(float)
    raw = selected.raw_direction.to_numpy(float)
    if cfg["cap"] == "layer":
        caps = selected.layer.map(lambda h: gates["caps"][h]["cap"]).to_numpy(float)
    elif cfg["cap"] == "wide":
        caps = selected.country.map(cap_wide).to_numpy(float)
    else:
        raise ValueError(cfg["cap"])
    direction = q * np.clip(raw, -caps, caps)
    weight = np.full(len(selected), 1.0 / (3 * len(scenarios) * 3), float)
    if abs(float(weight.sum()) - selected.target_date.nunique()) > 1e-9:
        raise ValueError("weights do not sum to one per date")
    group_list, mapping = group_names(sorted(set(selected.layer)), cfg["groups"])
    gindex = {g: i for i, g in enumerate(group_list)}
    group_of_row = selected.layer.map(mapping).map(gindex).to_numpy(int)
    date_index = selected.target_date.map({d: i for i, d in enumerate(dates)}).to_numpy(int)
    n, g, dmax = len(dates), len(group_list), len(cfg["dose_grid"])
    X = np.zeros((n, g, dmax), float)
    R = np.zeros_like(X)
    row_count = np.zeros((n, g), int)
    active = np.zeros((n, g), float)
    active_count = np.zeros((n, g), int)
    active_country = np.zeros((n, 3), float)
    for i, dose in enumerate(cfg["dose_grid"]):
        loss = np.abs(selected.y_true.to_numpy(float) - selected.y_pred_local.to_numpy(float) -
                      dose * direction) - np.abs(selected.y_true.to_numpy(float) -
                                                  selected.y_pred_local.to_numpy(float))
        for gi in range(g):
            mask = group_of_row == gi
            X[:, gi, i] = np.bincount(date_index, weights=weight * loss * mask, minlength=n)
            R[:, gi, i] = np.bincount(date_index, weights=weight * dose * caps * q * mask, minlength=n)
    for gi in range(g):
        mask = group_of_row == gi
        row_count[:, gi] = np.bincount(date_index, weights=mask, minlength=n).astype(int)
        am = mask * (q > 0) * (np.abs(direction) > 1e-12)
        active[:, gi] = np.bincount(date_index, weights=weight * am, minlength=n)
        active_count[:, gi] = np.bincount(date_index, weights=am, minlength=n).astype(int)
    for ci, country in enumerate(COUNTRIES):
        mask = selected.country.to_numpy() == country
        active_country[:, ci] = np.bincount(
            date_index, weights=weight * mask * (q > 0) * (np.abs(direction) > 1e-12), minlength=n)
    if np.any(np.abs(X) > R + 1e-8):
        raise AssertionError("X exceeds R")
    if np.any(row_count.sum(axis=1) != 3 * len(scenarios) * 3):
        raise AssertionError("row count design changed")
    return {"dates": dates, "X": X, "R": R, "row_count": row_count, "active": active,
            "active_count": active_count, "active_country": active_country,
            "cap_clip_fraction": float(np.mean(np.abs(raw) > caps)),
            "groups": group_list, "dose_grid": list(cfg["dose_grid"])}


def certify(data: dict[str, Any], blocks: int, min_rows: int, min_blocks: int,
            epsilon_override: float | None = None) -> dict[str, Any]:
    n = blocks * BLOCK
    if blocks < 1 or n > len(data["dates"]):
        raise ValueError("invalid block prefix")
    X = data["X"][:n].reshape(blocks, BLOCK, *data["X"].shape[1:]).mean(axis=1)
    R = data["R"][:n].reshape(blocks, BLOCK, *data["R"].shape[1:]).mean(axis=1)
    active = data["active"][:n]
    active_country = data["active_country"][:n]
    row_count = data["row_count"][:n]
    G, D = X.shape[1], X.shape[2]
    eps = float(epsilon_override) if epsilon_override is not None else DELTA / (G * D)
    row_blocks = row_count.reshape(blocks, BLOCK, G)
    groups = []
    for gi, name in enumerate(data["groups"]):
        rows_count = int(data["active_count"][:n, gi].sum())
        occupied_blocks = int((row_blocks[:, :, gi].sum(axis=1) > 0).sum())
        eligible = rows_count >= min_rows and occupied_blocks >= min_blocks
        cells = []
        for j, dose in enumerate(data["dose_grid"]):
            if dose == 0:
                continue
            item = hoeffding_ucb(X[:, gi, j].tolist(), R[:, gi, j].tolist(), eps)
            req = (blocks * (item["width"] / abs(item["mean"])) ** 2 if item["mean"] < 0 else float("inf"))
            cells.append({"group": name, "dose": float(dose), "eligible": eligible,
                          "rows": rows_count, "active_rows": rows_count,
                          "occupied_blocks": occupied_blocks,
                          "mean": item["mean"], "width": item["width"], "ucb": item["ucb"],
                          "passed": bool(item["ucb"] <= 0.0), "epsilon": eps,
                          "required_blocks_same_effect": req})
        group_safe = 0.0
        if eligible:
            for cell in cells:
                if cell["passed"]:
                    group_safe = max(group_safe, cell["dose"])
                else:
                    break
        groups.append({"group": name, "eligible": eligible, "active_rows": rows_count,
                       "occupied_blocks": occupied_blocks, "group_max_safe": group_safe,
                       "cells": cells})
    eligible = [g for g in groups if g["eligible"]]
    max_safe = 0.0
    if eligible:
        for dose in data["dose_grid"]:
            if dose == 0:
                continue
            ok = all(any(c["dose"] == dose and c["passed"] for c in g["cells"]) for g in eligible)
            if not ok:
                break
            max_safe = float(dose)
    country_active = {c: 0.0 for c in COUNTRIES}
    overall = 0.0
    if max_safe > 0:
        for row in groups:
            if not row["eligible"]:
                continue
            gi = data["groups"].index(row["group"])
            overall += float(active[:, gi].sum() / n)
            country = row["group"].split("|")[0] if row["group"] != "ALL" else None
            if country is None:
                for ci, c in enumerate(COUNTRIES):
                    country_active[c] += float(active_country[:, ci].sum() / n * 3)
            else:
                country_active[country] += float(active[:, gi].sum() / n * 3)
    if overall > 1 + 1e-9 or any(v > 1 + 1e-9 for v in country_active.values()):
        raise AssertionError("coverage exceeds one")
    return {"blocks": blocks, "used_dates": n, "G": G, "D": D, "epsilon": eps,
            "groups": groups, "max_safe_dose": max_safe, "n_eligible": len(eligible),
            "all_groups_pass": max_safe > 0, "all_zero": max_safe == 0,
            "active_coverage": overall,
            "active_coverage_by_country": country_active,
            "active_coverage_country_equal": float(np.mean(list(country_active.values()))),
            "min_ucb": min((c["ucb"] for g in groups for c in g["cells"]), default=float("nan")),
            "max_width": max((c["width"] for g in groups for c in g["cells"]), default=float("nan")),
            "cap_clip_fraction": data["cap_clip_fraction"],
            "epsilon_source": "common_0.05_per_48" if epsilon_override is not None else "actual_G_x_D"}


def config_row(unit: str, cfg: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    return {"unit": unit, "config": cfg["id"], "scenarios": cfg["scenarios"],
            "groups_mode": cfg["groups"], "q": cfg["q"], "cap": cfg["cap"],
            "blocks": result["blocks"], "used_dates": result["used_dates"],
            "G": result["G"], "D": result["D"], "epsilon": result["epsilon"],
            "epsilon_source": result["epsilon_source"],
            "max_safe_dose": result["max_safe_dose"], "n_eligible": result["n_eligible"],
            "all_zero": result["all_zero"], "active_coverage": result["active_coverage"],
            "active_coverage_by_country": result["active_coverage_by_country"],
            "active_coverage_country_equal": result["active_coverage_country_equal"],
            "min_ucb": result["min_ucb"], "max_width": result["max_width"],
            "cap_clip_fraction": result["cap_clip_fraction"],
            "inference_role": "descriptive_bridge_not_causal"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path,
                        default=Path("materials/next_experiments/e3a/e3a_bridge_v1.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/e3a/results"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(args.protocol)
    configs, factorial, support = [], [], []
    for unit, paths in protocol["units"].items():
        dev = Path(paths["dev_csv"])
        raw, gates = load_unit(dev, Path(paths["selection_json"]))
        val = pd.read_csv(dev.with_name(dev.name.replace("development", "validation")))
        wide = selection_cap_wide(val, gates)
        for cfg in protocol["configs"]:
            frame = prepare_frame(raw, gates, cfg["q"])
            arr = build_arrays(frame, gates, cfg, wide)
            result = certify(arr, int(cfg["blocks"]),
                             int(protocol["inference"]["support"]["min_rows"]),
                             int(protocol["inference"]["support"]["min_occupied_blocks"]))
            configs.append(config_row(unit, cfg, result))
            for g in result["groups"]:
                for c in g["cells"]:
                    support.append({"unit": unit, "config": cfg["id"], "group": g["group"],
                                    **{k: c[k] for k in ["dose", "eligible", "rows", "active_rows", "occupied_blocks",
                                                         "mean", "width", "ucb", "passed", "epsilon",
                                                         "required_blocks_same_effect"]},
                                    "cap_clip_fraction": result["cap_clip_fraction"]})
        for blocks in protocol["factorial_8"]["factors"]["blocks"]:
            for groups in protocol["factorial_8"]["factors"]["groups"]:
                for grid in protocol["factorial_8"]["factors"]["dose_grid"]:
                    cfg = {"id": f"F_k{blocks}_{groups}_d{len(grid)}", "scenarios": "all22",
                           "groups": groups, "q": "full", "cap": "layer", "blocks": blocks,
                           "dose_grid": grid}
                    arr = build_arrays(prepare_frame(raw, gates, cfg["q"]), gates, cfg, wide)
                    result = certify(arr, blocks,
                                     int(protocol["inference"]["support"]["min_rows"]),
                                     int(protocol["inference"]["support"]["min_occupied_blocks"]),
                                     epsilon_override=protocol["factorial_8"]["common_family_epsilon"])
                    factorial.append(config_row(unit, cfg, result))
    configs = pd.DataFrame(configs)
    factorial = pd.DataFrame(factorial)
    support = pd.DataFrame(support)
    configs.to_csv(args.output / "bridge_configs.csv", index=False)
    program = configs[["unit", "config", "max_safe_dose", "n_eligible", "min_ucb", "max_width", "all_zero"]]
    program.to_csv(args.output / "program_groups.csv", index=False)
    factorial.to_csv(args.output / "factorial8.csv", index=False)
    support.to_csv(args.output / "support_and_widths.csv", index=False)
    # C7 cell-level equivalence against v1, both units.
    c7_details = {}
    faults = []
    for unit in protocol["units"]:
        v1 = json.loads(Path(f"materials/cdr_fusion/replay_v1_all_units/calibration/{unit}/cdr.json").read_text())
        expected = {(x["layer"], float(x["dose"])): float(x["ucb"])
                    for x in v1["certificate"]["cells"] if float(x["dose"]) > 0}
        got = support[(support.unit == unit) &
                      (support.config == "C7_all22_layer12_q_cap_grid")]
        delta = 0.0
        if len(expected) != 48 or len(got) != 48:
            faults.append(f"{unit}: C7 cell count")
        for _, row in got.iterrows():
            key = (row["group"], float(row["dose"]))
            if key not in expected:
                faults.append(f"{unit}: missing {key}")
            else:
                delta = max(delta, abs(float(row["ucb"]) - expected[key]))
        if delta > 1e-9:
            faults.append(f"{unit}: C7 UCB delta {delta}")
        if int(got.passed.sum()) != 0:
            faults.append(f"{unit}: C7 passed nonzero")
        c7_details[unit] = {"cells": len(got), "passed": int(got.passed.sum()),
                            "max_abs_ucb_delta": delta}
    input_paths = []
    for unit, rec in protocol["units"].items():
        input_paths += [rec["dev_csv"], rec["selection_json"], rec["validation_csv"]]
    inputs = {p: sha(Path(p)) for p in sorted(set(input_paths))}
    for key in ["development", "selection", "validation_msgnet_natural"]:
        spec = protocol["inputs"][key]
        if inputs.get(spec["path"]) != spec["sha256"]:
            faults.append(f"input hash mismatch {key}")
    verification = {"passed": not faults, "faults": faults,
                    "protocol_sha256": sha(args.protocol), "input_hashes": inputs,
                    "C7_cells_by_unit": c7_details,
                    "all_configs_zero": bool(configs.all_zero.all() and factorial.all_zero.all()),
                    "evidence_role": "retrospective_method_diagnostic",
                    "note": "all-zero is a power failure, not proof of no cross-border benefit"}
    if not verification["passed"]:
        raise AssertionError(f"E3a verification failed: {faults}")
    (args.output / "verification_e3a.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({
        "protocol_sha256": sha(args.protocol), "script_sha256": sha(Path(__file__).resolve()),
        "created_utc": str(pd.Timestamp.now("UTC")),
        "outputs": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        "evidence_role": verification["evidence_role"]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(configs[["unit", "config", "epsilon", "max_safe_dose", "n_eligible",
                   "active_coverage"]].to_string(index=False))


if __name__ == "__main__":
    main()
