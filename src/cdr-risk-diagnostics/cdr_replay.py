
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from cdr_core import build_layer_blocks, certify_doses, reliability_q

COUNTRIES = ("BEL", "DEU", "FRA")
SEEDS = (11, 22, 33)
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
CAP_QUANTILES = (0.25, 0.5, 0.75, 0.9)
UCB_TYPES = ("hoeffding", "empirical_bernstein")
LAYERS = [f"{c}|{b}" for c in COUNTRIES for b in range(4)]
SCENARIOS = ("natural", *(f"random{level}_p{p}" for level in (10, 30, 50) for p in (101, 202, 303)),
             *(f"block{level}_p{p}" for level in (1, 3, 7) for p in (101, 202, 303)),
             "delay1", "delay3", "delay7")
METHODS = ("local", "direct_C", "fixed_R", "pressure_fixed", "mono", "cdr", "binary_ltt", "global_certificate")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def unit_name(backbone: str, mode: str) -> str:
    return f"{backbone}__{mode}"


def parse_units(values: list[str]) -> list[tuple[str, str]]:
    result = []
    for value in values:
        backbone, mode = value.split(":", 1)
        if backbone not in ("msgnet", "timexer") or mode not in ("natural", "augmented"):
            raise ValueError(value)
        result.append((backbone, mode))
    return result or [(b, m) for b in ("timexer", "msgnet") for m in ("natural", "augmented")]


def validate_dev(frame: pd.DataFrame, split: str, expected_dates: int) -> None:
    key = ["country", "scenario", "seed", "target_date"]
    if frame.duplicated(key).any() or set(frame.country) != set(COUNTRIES) \
            or set(frame.scenario) != set(SCENARIOS) or set(frame.seed) != set(SEEDS):
        raise RuntimeError("development coverage/duplicate failure")
    if len(frame) != 3 * 22 * 3 * expected_dates or frame.target_date.nunique() != expected_dates:
        raise RuntimeError("development row/date coverage failure")
    if set(frame.split) != {split}:
        raise RuntimeError("split contamination")
    numeric = ["y_true", "y_pred_local", "y_pred_cross", "missing_ratio", "recency"]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise RuntimeError("nonfinite development values")
    label_counts = frame.groupby(["country", "target_date"]).y_true.nunique()
    if not (label_counts == 1).all():
        raise RuntimeError("inconsistent shared labels")
    dates = pd.to_datetime(frame.target_date.unique())
    dates = pd.DatetimeIndex(sorted(dates))
    if len(dates) != expected_dates or not ((dates[1:] - dates[:-1]).days == 1).all():
        raise RuntimeError("development calendar gap")


def prepare(args: argparse.Namespace) -> None:
    project, root = Path(args.project), Path(args.run_root)
    prereg_hash = sha256_file(Path(args.preregistration))
    manifest_path = root / "prepare_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest.get("phase") != "prepare" or manifest.get("cdr_metrics_computed") is not False:
            raise RuntimeError("invalid existing prepare manifest")
        if manifest.get("preregistration_sha256") != prereg_hash:
            raise RuntimeError("prepare preregistration hash changed")
        manifest.setdefault("units", {})
    else:
        manifest = {"phase": "prepare", "preregistration_sha256": prereg_hash,
                    "units": {}, "labels_used_for_selection": False, "cdr_metrics_computed": False}
    for backbone, mode in parse_units(args.units):
        unit = unit_name(backbone, mode)
        pieces, sources = [], []
        for country in COUNTRIES:
            task = project / f"runs/rq1_pressure_20261121/pressure/tasks/pressure__{backbone}__{country}__{mode}"
            files = sorted((task / "base_predictions").glob("*.csv"))
            if {p.stem for p in files} != set(SCENARIOS):
                raise RuntimeError(f"scenario exact-set failure: {task}")
            for path in files:
                part = pd.read_csv(path)
                part["scenario"] = path.stem
                pieces.append(part)
                sources.append({"path": str(path), "sha256": sha256_file(path), "rows": len(part)})
        full = pd.concat(pieces, ignore_index=True)
        outputs = {}
        for split, expected in (("validation", 361), ("development", 363)):
            part = full[full.split == split].copy()
            validate_dev(part, split, expected)
            part = part.sort_values(["target_date", "country", "scenario", "seed"]).reset_index(drop=True)
            out = root / f"data/dev/{unit}__{split}.csv"
            atomic_csv(out, part)
            outputs[split] = {"path": str(out), "sha256": sha256_file(out), "rows": len(part),
                              "date_min": part.target_date.min(), "date_max": part.target_date.max()}
        manifest["units"][unit] = {"sources": sources, "outputs": outputs}
    atomic_json(root / "prepare_manifest.json", manifest)


def gate_map(project: Path, backbone: str, mode: str) -> tuple[dict, dict]:
    gates, hashes = {}, {}
    for country in COUNTRIES:
        path = project / f"runs/rq1_pressure_20261121/pressure/tasks/pressure__{backbone}__{country}__{mode}/selected_gates.json"
        gates[country] = read_json(path)
        hashes[country] = {"path": str(path), "sha256": sha256_file(path)}
    return gates, hashes


def add_reliability(frame: pd.DataFrame, gates: dict, component: str = "full") -> pd.DataFrame:
    out = frame.copy()
    missing = out.missing_ratio.to_numpy(dtype=float)
    recency = out.recency.to_numpy(dtype=float)
    bm = out.country.map(lambda c: gates[c]["beta_missing"]).to_numpy(dtype=float)
    br = out.country.map(lambda c: gates[c]["beta_recency"]).to_numpy(dtype=float)
    if component == "missing_only":
        br = np.zeros_like(br)
    elif component == "recency_only":
        bm = np.zeros_like(bm)
    elif component == "none":
        bm = np.zeros_like(bm); br = np.zeros_like(br)
    elif component != "full":
        raise ValueError(component)
    q = np.exp(-bm * missing - br * recency / 28.0)
    q[(missing >= 1.0) | (recency >= 28.0)] = 0.0
    out["q"] = q
    out["reliability_bin"] = 2 * (missing > .1).astype(int) + (recency > 0).astype(int)
    out["layer"] = out.country.astype(str) + "|" + out.reliability_bin.astype(str)
    out["weight"] = 1.0 / (3 * 22 * 3)
    return out


def estimate_caps(frame: pd.DataFrame, quantile: float) -> dict:
    error = np.abs(frame.y_true.to_numpy(dtype=float) - frame.y_pred_local.to_numpy(dtype=float))
    country_fallback = {}
    for country in COUNTRIES:
        mask = frame.country.to_numpy() == country
        country_fallback[country] = float(np.quantile(error[mask], quantile, method="linear"))
    caps = {}
    for layer in LAYERS:
        country, b = layer.split("|")
        mask = (frame.country.to_numpy() == country) & (frame.reliability_bin.to_numpy() == int(b))
        source = error[mask] if mask.sum() >= 100 else error[frame.country.to_numpy() == country]
        cap = float(np.quantile(source, quantile, method="linear"))
        if not np.isfinite(cap) or cap <= 0:
            raise RuntimeError(f"invalid cap for {layer}")
        caps[layer] = {"cap": cap, "rows": int(mask.sum()),
                       "fallback": bool(mask.sum() < 100), "country_quantile": country_fallback[country]}
    return caps


def add_direction(frame: pd.DataFrame, gates: dict, cap_spec: dict) -> pd.DataFrame:
    out = frame.copy()
    caps = out.layer.map(lambda h: cap_spec[h]["cap"] if isinstance(cap_spec[h], dict) else cap_spec[h]).to_numpy(dtype=float)
    alpha = out.country.map(lambda c: gates[c]["alpha_base_02"]).to_numpy(dtype=float)
    raw = alpha * (out.y_pred_cross.to_numpy(dtype=float) - out.y_pred_local.to_numpy(dtype=float))
    out["cap"] = caps
    out["direction"] = out.q.to_numpy(dtype=float) * np.clip(raw, -caps, caps)
    out["cap_binding"] = np.abs(raw) > caps + 1e-12
    return out


def build_fast(frame: pd.DataFrame, layers: list[str], caps: dict,
               grid: tuple[float, ...] = GRID, block_days: int = 14) -> dict:
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame.target_date.unique())))
    if len(dates) < block_days or not ((dates[1:] - dates[:-1]).days == 1).all():
        raise RuntimeError("invalid calibration calendar")
    k = len(dates) // block_days
    used, tail = dates[:k * block_days], dates[k * block_days:]
    part = frame[pd.to_datetime(frame.target_date).isin(used)].copy()
    block_lookup = {d.strftime("%Y-%m-%d"): i // block_days for i, d in enumerate(used)}
    block_id = part.target_date.map(block_lookup).to_numpy(dtype=int)
    weight = part.weight.to_numpy(dtype=float)
    if not np.allclose(part.groupby("target_date").weight.sum().to_numpy(), 1.0, atol=1e-12):
        raise RuntimeError("date weights changed")
    layer_values = part.layer.to_numpy(dtype=str)
    q = part.q.to_numpy(dtype=float)
    y = part.y_true.to_numpy(dtype=float)
    local = part.y_pred_local.to_numpy(dtype=float)
    direction = part.direction.to_numpy(dtype=float)
    cells, occupancy = {}, {}
    for h in layers:
        cap = caps[h]["cap"] if isinstance(caps[h], dict) else caps[h]
        mask = layer_values == h
        occupancy[h] = {"rows": int(mask.sum()), "occupied_blocks": int(len(np.unique(block_id[mask])))}
        radius_base = np.bincount(block_id, weights=weight * q * mask, minlength=k) / block_days
        for dose in grid:
            if dose == 0:
                values = np.zeros(k); radii = np.zeros(k)
            else:
                loss = np.abs(y - local - dose * direction) - np.abs(y - local)
                values = np.bincount(block_id, weights=weight * loss * mask, minlength=k) / block_days
                radii = dose * cap * radius_base
            if np.any(np.abs(values) > radii + 1e-8):
                raise AssertionError("fast block bound failure")
            cells[(h, dose)] = [{"value": float(v), "half_radius": float(r)} for v, r in zip(values, radii)]
    return {"cells": cells, "occupancy": occupancy,
            "blocks": [[d.date() for d in used[i * block_days:(i + 1) * block_days]] for i in range(k)],
            "used_dates": [d.date() for d in used], "excluded_tail": [d.date() for d in tail],
            "block_days": block_days}


def flatten_cells(certificate: dict, unit: str) -> pd.DataFrame:
    return pd.DataFrame([{"unit": unit, **row} for row in certificate["cells"]])


def score_mock(frame: pd.DataFrame, certificate: dict) -> dict:
    dose = frame.layer.map(lambda h: certificate["layers"][h]["certified_dose"]).to_numpy(dtype=float)
    effective = dose * (frame.q.to_numpy(dtype=float) > 0)
    prediction = frame.y_pred_local.to_numpy(dtype=float) + effective * frame.direction.to_numpy(dtype=float)
    weight = frame.weight.to_numpy(dtype=float)
    ae = np.abs(frame.y_true.to_numpy(dtype=float) - prediction)
    active = (effective > 0) & (np.abs(frame.direction.to_numpy(dtype=float)) > 1e-12)
    n_dates = frame.target_date.nunique()
    return {"mock_mae": float(np.sum(weight * ae) / n_dates),
            "active_dose_coverage": float(np.sum(weight * active) / n_dates),
            "mean_effective_dose": float(np.sum(weight * effective) / n_dates)}


def load_prepared(root: Path, unit: str, split: str) -> pd.DataFrame:
    manifest = read_json(root / "prepare_manifest.json")
    record = manifest["units"][unit]["outputs"][split]
    path = Path(record["path"])
    if sha256_file(path) != record["sha256"]:
        raise RuntimeError("prepared input hash mismatch")
    frame = pd.read_csv(path)
    validate_dev(frame, split, 361 if split == "validation" else 363)
    return frame


def select(args: argparse.Namespace) -> None:
    project, root = Path(args.project), Path(args.run_root)
    for backbone, mode in parse_units(args.units):
        unit = unit_name(backbone, mode)
        frame = load_prepared(root, unit, "validation")  # selection only; no 2023 file read
        gates, gate_hashes = gate_map(project, backbone, mode)
        frame = add_reliability(frame, gates)
        fit = frame[frame.target_date <= "2022-06-30"].copy()
        mock = frame[frame.target_date >= "2022-07-01"].copy()
        if fit.target_date.nunique() != 181 or mock.target_date.nunique() != 180:
            raise RuntimeError("selection split mismatch")
        candidates, certificates = [], {}
        for quantile in CAP_QUANTILES:
            caps = estimate_caps(fit, quantile)
            directed = add_direction(mock, gates, caps)
            blocks = build_fast(directed, LAYERS, caps)
            for ucb_type in UCB_TYPES:
                cert = certify_doses(blocks, LAYERS, list(GRID), ucb_type=ucb_type)
                score = score_mock(directed, cert)
                key = f"{quantile}:{ucb_type}"
                certificates[key] = cert
                candidates.append({"unit": unit, "cap_quantile": quantile, "ucb_type": ucb_type, **score})
        table = pd.DataFrame(candidates)
        table["ucb_tie"] = table.ucb_type.map({"hoeffding": 0, "empirical_bernstein": 1})
        table = table.sort_values(
            ["mock_mae", "active_dose_coverage", "cap_quantile", "ucb_tie"],
            ascending=[True, False, True, True], kind="stable").drop(columns="ucb_tie").reset_index(drop=True)
        best = table.iloc[0]
        quantile, ucb_type = float(best.cap_quantile), str(best.ucb_type)
        full_caps = estimate_caps(frame, quantile)
        out = root / f"selection/{unit}"
        atomic_csv(out / "cap_ucb_candidates.csv", table)
        atomic_json(out / "mock_selected_certificate.json", certificates[f"{quantile}:{ucb_type}"])
        selection = {"phase": "select", "unit": unit, "backbone": backbone, "training_mode": mode,
                     "selection_period": [frame.target_date.min(), frame.target_date.max()],
                     "cap_fit_period": ["2022-01-01", "2022-06-30"],
                     "mock_period": ["2022-07-01", frame.target_date.max()],
                     "selected_cap_quantile": quantile, "selected_ucb_type": ucb_type,
                     "caps": full_caps, "layers": LAYERS, "dose_grid": list(GRID),
                     "gates": gates, "gate_hashes": gate_hashes,
                     "selection_input_sha256": sha256_file(Path(read_json(root / "prepare_manifest.json")["units"][unit]["outputs"]["validation"]["path"])),
                     "preregistration_sha256": sha256_file(Path(args.preregistration)),
                     "calibration_labels_used": False, "test_labels_used": False}
        atomic_json(out / "selection.json", selection)
        atomic_json(out / "selection_receipt.json", {"selection_sha256": sha256_file(out / "selection.json")})


def subset_blocks(blocks: dict, grid: tuple[float, ...]) -> dict:
    return {**blocks, "cells": {key: value for key, value in blocks["cells"].items() if key[1] in grid}}


def calibrate(args: argparse.Namespace) -> None:
    root = Path(args.run_root)
    for backbone, mode in parse_units(args.units):
        unit = unit_name(backbone, mode)
        selection_path = root / f"selection/{unit}/selection.json"
        selection = read_json(selection_path)
        selection_hash = sha256_file(selection_path)
        if selection["calibration_labels_used"] is not False:
            raise RuntimeError("invalid selection receipt")
        frame = load_prepared(root, unit, "development")  # first CDR read of 2023 labels
        frame = add_reliability(frame, selection["gates"])
        frame = add_direction(frame, selection["gates"], selection["caps"])
        blocks = build_fast(frame, LAYERS, selection["caps"])
        cert = certify_doses(blocks, LAYERS, GRID, ucb_type=selection["selected_ucb_type"])
        binary = certify_doses(subset_blocks(blocks, (0., 1.)), LAYERS, [0., 1.],
                               ucb_type=selection["selected_ucb_type"])
        # Global comparator retains the same directions but uses a valid common cap/q bound.
        global_frame = frame.copy()
        max_cap = max(v["cap"] for v in selection["caps"].values())
        original_q = global_frame.q.to_numpy(dtype=float)
        original_cap = global_frame.cap.to_numpy(dtype=float)
        global_frame["q"] = original_cap * original_q / max_cap
        global_frame["layer"] = "GLOBAL"
        global_blocks = build_fast(global_frame, ["GLOBAL"], {"GLOBAL": max_cap})
        global_cert = certify_doses(global_blocks, ["GLOBAL"], GRID,
                                    ucb_type=selection["selected_ucb_type"], min_rows=100, min_occupied_blocks=5)
        out = root / f"calibration/{unit}"
        common = {"unit": unit, "selection_sha256": selection_hash,
                  "calibration_input_sha256": sha256_file(Path(read_json(root / "prepare_manifest.json")["units"][unit]["outputs"]["development"]["path"])),
                  "preregistration_sha256": selection["preregistration_sha256"],
                  "evidence_identity": "retrospective development calibration; not pristine confirmatory"}
        for name, certificate in (("cdr", cert), ("binary_ltt", binary), ("global_certificate", global_cert)):
            atomic_json(out / f"{name}.json", {**common, "certificate": certificate})
            atomic_csv(out / f"{name}_cells.csv", flatten_cells(certificate, unit))


def load_external(project: Path, backbone: str, mode: str) -> tuple[pd.DataFrame, list[dict]]:
    frames, sources = [], []
    for country in COUNTRIES:
        folder = project / f"runs/rq1_2024_pressure_external/tasks/external__{backbone}__{country}__{mode}/base_predictions"
        for scenario in SCENARIOS:
            for seed in SEEDS:
                path = folder / f"{scenario}__s{seed}.csv"
                if not path.is_file():
                    raise RuntimeError(f"missing external base: {path}")
                part = pd.read_csv(path)
                if any(c.lower() in ("y", "y_true", "label", "target") for c in part.columns):
                    raise RuntimeError("label-like column in external base")
                frames.append(part)
                sources.append({"path": str(path), "sha256": sha256_file(path), "rows": len(part)})
    frame = pd.concat(frames, ignore_index=True)
    expected = 3 * 22 * 3 * 366
    key = ["country", "scenario", "seed", "target_date"]
    if len(frame) != expected or frame.duplicated(key).any() or frame.target_date.nunique() != 366 \
            or set(frame.country) != set(COUNTRIES) or set(frame.scenario) != set(SCENARIOS) \
            or not np.isfinite(frame[["y_pred_local", "y_pred_cross", "missing_ratio", "recency"]].to_numpy(dtype=float)).all():
        raise RuntimeError("external coverage failure")
    return frame, sources


def predict(args: argparse.Namespace) -> None:
    project, root = Path(args.project), Path(args.run_root)
    manifest = {"phase": "predict", "labels_read": False, "complete": True,
                "uses_2024_for_selection": False, "evidence_identity": "retrospective_replay_not_untouch_confirmatory",
                "units": {}}
    for backbone, mode in parse_units(args.units):
        unit = unit_name(backbone, mode)
        selection = read_json(root / f"selection/{unit}/selection.json")
        frame, sources = load_external(project, backbone, mode)
        frame = add_reliability(frame, selection["gates"])
        frame = add_direction(frame, selection["gates"], selection["caps"])
        certificates = {name: read_json(root / f"calibration/{unit}/{name}.json") for name in ("cdr", "binary_ltt", "global_certificate")}
        for name, artifact in certificates.items():
            cert = artifact["certificate"]
            if name == "global_certificate":
                dose = np.full(len(frame), cert["layers"]["GLOBAL"]["certified_dose"])
                selected_ucb = np.full(len(frame), max(x["ucb"] for x in cert["layers"]["GLOBAL"]["dose_results"] if x["dose"] == cert["layers"]["GLOBAL"]["certified_dose"]))
            else:
                dose = frame.layer.map(lambda h: cert["layers"][h]["certified_dose"]).to_numpy(dtype=float)
                selected_ucb = frame.layer.map(lambda h: next(x["ucb"] for x in cert["layers"][h]["dose_results"] if x["dose"] == cert["layers"][h]["certified_dose"])).to_numpy(dtype=float)
            effective = dose * (frame.q.to_numpy(dtype=float) > 0)
            frame[f"certified_dose__{name}"] = dose
            frame[f"effective_dose__{name}"] = effective
            frame[f"ucb__{name}"] = selected_ucb
            frame[f"pred__{name}"] = frame.y_pred_local + effective * frame.direction
        local = frame.y_pred_local.to_numpy(dtype=float)
        cross = frame.y_pred_cross.to_numpy(dtype=float)
        diff = cross - local
        frame["pred__local"] = local
        frame["pred__direct_C"] = cross
        alpha_base = frame.country.map(lambda c: selection["gates"][c]["alpha_base_02"]).to_numpy(dtype=float)
        pressure = frame.country.map(lambda c: selection["gates"][c]["pressure_fixed_alpha"]).to_numpy(dtype=float)
        frame["pred__fixed_R"] = local + alpha_base * diff
        frame["pred__pressure_fixed"] = local + pressure * diff
        frame["pred__mono"] = local + alpha_base * np.exp(
            -frame.country.map(lambda c: selection["gates"][c]["beta_missing"]).to_numpy(dtype=float) * frame.missing_ratio
            -frame.country.map(lambda c: selection["gates"][c]["beta_recency"]).to_numpy(dtype=float) * frame.recency / 28) * diff
        target = pd.to_datetime(frame.target_date)
        frame["issue_time_utc"] = (target - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d") + "T18:00:00Z"
        frame["cutoff_date"] = (target - pd.Timedelta(days=2)).dt.strftime("%Y-%m-%d")
        frame["fusion_mode"] = np.where(frame.effective_dose__cdr == 0, "local",
                                        np.where(frame.effective_dose__cdr < 1, "partial", "full"))
        frame["fallback_reason"] = np.where(frame.q == 0, "no_cross_border_observation",
                                            np.where(frame.effective_dose__cdr == 0, "no_positive_certificate", ""))
        input_hash = hashlib.sha256("\n".join(sorted(x["sha256"] for x in sources)).encode()).hexdigest()
        frame["selection_hash"] = sha256_file(root / f"selection/{unit}/selection.json")
        frame["calibration_hash"] = sha256_file(root / f"calibration/{unit}/cdr.json")
        frame["model_hash"] = hashlib.sha256((unit + ":replicated_base_strict" if backbone == "msgnet" else unit + ":frozen_external").encode()).hexdigest()
        frame["input_hash"] = input_hash
        frame["base_model_identity"] = "replicated_base_strict" if backbone == "msgnet" else "frozen_external_timexer"
        frame["unit"] = unit
        frame["backbone"] = backbone
        frame["training_mode"] = mode
        keep = ["unit", "backbone", "training_mode", "country", "target_date", "issue_time_utc", "cutoff_date", "seed", "scenario",
                "layer", "q", "cap", "direction", "missing_ratio", "recency", "fusion_mode", "fallback_reason",
                "selection_hash", "calibration_hash", "model_hash", "input_hash", "base_model_identity"]
        keep += [c for c in frame.columns if c.startswith("pred__") or c.startswith("certified_dose__") or c.startswith("effective_dose__") or c.startswith("ucb__")]
        out_frame = frame[keep].sort_values(["target_date", "country", "scenario", "seed"])
        out = root / f"predictions/{unit}.csv"
        atomic_csv(out, out_frame)
        manifest["units"][unit] = {"path": str(out), "sha256": sha256_file(out), "rows": len(out_frame),
                                   "sources": sources, "methods": list(METHODS)}
    atomic_json(root / "predictions_pre_label_manifest.json", manifest)


def circular_bootstrap(values: np.ndarray, draws: int = 2000, block_days: int = 14,
                       seed: int = 20261105) -> tuple[float, float]:
    n = len(values)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n + block_days - 1) // block_days))
    samples = np.empty((draws, (n + block_days - 1) // block_days * block_days), dtype=float)
    for j in range(starts.shape[1]):
        idx = (starts[:, j, None] + np.arange(block_days)[None, :]) % n
        samples[:, j * block_days:(j + 1) * block_days] = values[idx]
    means = samples[:, :n].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def load_labels(econ: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(econ)
    frame["target_date"] = pd.to_datetime(frame.Timestamp, format="%Y/%m/%d")
    labels = frame[(frame.target_date >= "2024-01-01") & (frame.target_date <= "2024-12-31") & frame.ISO.isin(COUNTRIES)]
    labels = labels[["ISO", "target_date", "Value", "FLAG"]].rename(columns={"ISO": "country", "Value": "y"})
    labels["target_date"] = labels.target_date.dt.strftime("%Y-%m-%d")
    if len(labels) != 1098 or labels.duplicated(["country", "target_date"]).any() or not np.isfinite(labels.y).all():
        raise RuntimeError("label coverage failure")
    return labels, {"source_path": str(econ), "source_sha256": sha256_file(econ), "rows": len(labels),
                    "flags": {str(k): int(v) for k, v in labels.FLAG.value_counts().items()}}


def score(args: argparse.Namespace) -> None:
    root = Path(args.run_root)
    manifest_path = root / "predictions_pre_label_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("labels_read") is not False or manifest.get("complete") is not True:
        raise RuntimeError("refusing labels without complete pre-label manifest")
    frames = []
    for unit in [unit_name(*x) for x in parse_units(args.units)]:
        record = manifest["units"][unit]
        path = Path(record["path"])
        if sha256_file(path) != record["sha256"] or record["rows"] != 3 * 22 * 3 * 366:
            raise RuntimeError("pre-label prediction hash/rows failure")
        part = pd.read_csv(path)
        part["unit"] = unit
        frames.append(part)
    predictions = pd.concat(frames, ignore_index=True)
    labels, label_info = load_labels(Path(args.econ))  # first 2024 label read in this pipeline
    merged = predictions.merge(labels, on=["country", "target_date"], how="left", validate="many_to_one")
    if merged.y.isna().any():
        raise RuntimeError("missing labels")
    daily = merged[["unit", "country", "scenario", "target_date"]].copy()
    for method in METHODS:
        daily[method] = np.abs(merged[f"pred__{method}"].to_numpy(dtype=float) - merged.y.to_numpy(dtype=float))
    daily = daily.groupby(["unit", "country", "scenario", "target_date"], as_index=False)[list(METHODS)].mean()
    rows, contrasts, series_rows = [], [], []
    for unit, group in daily.groupby("unit"):
        per_date = group.groupby("target_date")[list(METHODS)].mean().sort_index()
        if len(per_date) != 366:
            raise RuntimeError("scored date coverage failure")
        for method in METHODS:
            rows.append({"unit": unit, "method": method, "mae": per_date[method].mean()})
        for candidate, reference in (("cdr", "local"), ("cdr", "fixed_R"), ("cdr", "mono"),
                                     ("binary_ltt", "local"), ("global_certificate", "local"),
                                     ("mono", "pressure_fixed"), ("mono", "fixed_R")):
            values = (per_date[candidate] - per_date[reference]).to_numpy(dtype=float)
            low, high = circular_bootstrap(values)
            contrasts.append({"unit": unit, "candidate": candidate, "reference": reference,
                              "difference": values.mean(), "ci95_low": low, "ci95_high": high,
                              "block_days": 14, "draws": 2000, "bootstrap_seed": 20261105})
        for target_date, values in per_date.iterrows():
            series_rows.append({"unit": unit, "target_date": target_date, **values.to_dict()})
    atomic_csv(root / "scores.csv", pd.DataFrame(rows))
    atomic_csv(root / "contrasts.csv", pd.DataFrame(contrasts))
    atomic_csv(root / "daily_errors.csv", pd.DataFrame(series_rows))
    atomic_json(root / "labels_read_receipt.json", {**label_info,
                "pre_label_manifest_sha256": sha256_file(manifest_path),
                "evidence_identity": "retrospective replay; 2024 previously developed"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "select", "calibrate", "predict", "score"))
    parser.add_argument("--project", default="/data/public/AgentX/paper-xb/研究实施/rq1_deep_models")
    parser.add_argument("--run-root", default="/data/public/AgentX/paper-xb/研究实施/rq1_deep_models/runs/cdr_fusion_20261122")
    parser.add_argument("--preregistration", default=str(Path(__file__).with_name("preregistration.json")))
    parser.add_argument("--econ", default="/data/public/AgentX/paper-xb/核查资料/econ.csv")
    parser.add_argument("--units", action="append", default=[])
    args = parser.parse_args()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
