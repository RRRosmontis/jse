#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FORMAL = Path(__file__).resolve().parent
PROJECT = FORMAL.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(PROJECT / "formal_gpu") not in sys.path:
    sys.path.insert(0, str(PROJECT / "formal_gpu"))

from common import (atomic_csv, atomic_json, atomic_torch_save, configure_torch,
                    seed_everything, setup_logger, sha256_file, utc_now)
from load_windows import load_windows, make_model_sequence
from msgnet_adapter import DailyMSGNet, verify_author_source
from msgnet_experiment import model_spec

SOURCE_PATTERN = "runs/rq1_gpu_20261121/final/tasks/final__msgnet__{country}__C__s{seed}__h128_lr0p001"


@torch.no_grad()
def predict_raw_gpu(model, batch, spec, batch_size: int):
    model.eval()
    values = []
    for first in range(0, len(batch["y_raw"]), batch_size):
        x = torch.from_numpy(batch["sequence"][first:first + batch_size]).cuda()
        calendar = torch.from_numpy(batch["known_target_calendar"][first:first + batch_size]).cuda()
        values.append(model(x, calendar).cpu().numpy())
    scaled = np.concatenate(values).astype("float64")
    assert np.isfinite(scaled).all()
    return scaled * spec["target_scale"] + spec["target_mean"]


def find_source(country: str, seed: int) -> Path:
    candidates = sorted((PROJECT / "runs/rq1_gpu_20261121/final/tasks").glob(
        f"final__msgnet__{country}__C__s{seed}__*"))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one source config for {country}/s{seed}, got {candidates}")
    return candidates[0]


def mask_cross_batch(batch: dict, country: str, split: str) -> tuple[dict, dict]:
    names = [str(n) for n in batch["feature_names"]]
    cross = [i for i, name in enumerate(names)
             if name.startswith("neighbor_ci_") or name.startswith("flow_")]
    if not cross:
        raise RuntimeError("no cross-border features found")
    local = [i for i, name in enumerate(names) if name == "local_ci"]
    if local != [len(names) - 1]:
        raise RuntimeError("local_ci must be the last raw feature")
    raw_before = batch["x_raw"].copy()
    scaled_before = batch["x_scaled"].copy()
    mask_before = batch["available_mask"].copy()
    out = {key: (value.copy() if isinstance(value, np.ndarray) else value)
           for key, value in batch.items()}
    out["x_raw"][:, :, cross] = np.nan
    out["x_scaled"][:, :, cross] = 0.0
    out["available_mask"][:, :, cross] = 0
    assert np.array_equal(out["x_raw"][:, :, local], raw_before[:, :, local], equal_nan=True)
    assert np.array_equal(out["x_scaled"][:, :, local], scaled_before[:, :, local])
    assert np.array_equal(out["available_mask"][:, :, local], mask_before[:, :, local])
    assert np.array_equal(out["x_scaled"][:, :, cross], np.zeros_like(out["x_scaled"][:, :, cross]))
    assert np.array_equal(out["available_mask"][:, :, cross],
                          np.zeros_like(out["available_mask"][:, :, cross]))
    receipt = {
        "country": country,
        "split": split,
        "raw_feature_count": len(names),
        "cross_indices": cross,
        "cross_names": [names[i] for i in cross],
        "cross_count": len(cross),
        "method": "x_raw cross = NaN; x_scaled cross = 0; available_mask cross = 0; local_ci untouched",
        "local_ci_index": local[0],
    }
    return out, receipt


def load_masked(config: dict, split: str) -> tuple[dict, dict]:
    folder = PROJECT / config["data_directory"]
    batch = load_windows(config["country"], config["group"], split, folder=folder,
                         quality=config["quality"])
    batch, receipt = mask_cross_batch(batch, config["country"], split)
    sequence, calendar = make_model_sequence(batch)
    expected_channels = 2 * len(batch["feature_names"]) + len(batch["calendar_names"])
    assert sequence.shape[-1] == expected_channels, (sequence.shape, expected_channels)
    batch["sequence"] = sequence
    batch["known_target_calendar"] = calendar
    expected_rows = {
        ("dev", "train"): 1061, ("dev", "validation"): 361, ("dev", "development"): 363,
        ("final", "train"): 1794, ("final", "development"): 366,
    }[(config["stage"], split)]
    if len(batch["y_raw"]) != expected_rows:
        raise ValueError(f"unexpected {config['stage']}/{split} rows: {len(batch['y_raw'])}")
    if config["stage"] == "final":
        if split == "train" and np.max(batch["target_dates"]) > np.datetime64("2023-12-30"):
            raise ValueError("2024 target appeared in final training split")
        if split == "development":
            if np.min(batch["target_dates"]) < np.datetime64("2024-01-01"):
                raise ValueError("pre-2024 target appeared in final development split")
            if not np.isnan(batch["y_raw"]).all():
                raise ValueError("2024 development labels must be withheld")
    receipt["sequence_shape"] = list(sequence.shape)
    receipt["expected_rows"] = expected_rows
    return batch, receipt


def build_config(country: str, seed: int, stage: str, epochs: int | None) -> tuple[dict, dict, dict]:
    source = find_source(country, seed)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    spec_source = json.loads((source / "model_spec.json").read_text(encoding="utf-8"))
    config = dict(config)
    config.update({
        "experiment": "e2a_local_local_20261125",
        "purpose": "capacity-matched masked cross-border local-only control",
        "country": country,
        "group": "C",
        "information_sets": ["C"],
        "seed": seed,
        "model": "msgnet",
        "data_directory": "data/windows_28d_v1" if stage == "dev" else "data/windows_28d_2024",
        "quality": "all",
        "history_days": 28,
        "cutoff_days_before_target": 2,
        "development_max_samples": None,
        "stage": stage,
        "device": "cuda:0",
        "max_epochs": epochs if epochs is not None else int(config["max_epochs"]),
        "task_id": f"e2a__{stage}__msgnet__{country}__L2__s{seed}",
    })
    source_dict = {"repository": spec_source["upstream_repository"],
                   "commit": spec_source["upstream_commit"]}
    return config, source_dict, spec_source


def run_dev(config: dict, source: dict, source_spec: dict, out: Path, logger) -> None:
    train, train_receipt = load_masked(config, "train")
    validation, validation_receipt = load_masked(config, "validation")
    if train["sequence"].shape[-1] != int(source_spec["input_channels"]):
        raise ValueError("masked input channels differ from source C model_spec")
    spec = model_spec(config, "C", train, source)
    spec["e2a_mask_control"] = {"cross_channels_unavailable": True,
                                "cross_count": train_receipt["cross_count"],
                                "mask_rule": train_receipt["method"]}
    spec["external_preprocessing_refitted"] = False
    spec["preprocessing_source"] = "same C scaler as the source task; no refit after masking"
    spec["masked_input_scaler_sha256"] = spec["preprocessing_sha256"]
    atomic_json(out / "mask_audit.json", {"train": train_receipt, "validation": validation_receipt,
                                          "source_array_sha256": sha256_file(
                                              PROJECT / config["data_directory"] / "arrays" /
                                              f"{config['country']}_C.npz")})
    atomic_json(out / "model_spec.json", spec)
    model = DailyMSGNet(spec).to(torch.device("cuda:0"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    dataset = TensorDataset(torch.from_numpy(train["sequence"]),
                            torch.from_numpy(train["known_target_calendar"]),
                            torch.from_numpy(train["y_scaled"]))
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]), num_workers=0)
    best = float("inf"); best_epoch = None; best_state = None; bad = 0
    history = []
    for epoch in range(1, int(config["max_epochs"]) + 1):
        started = time.perf_counter()
        model.train(); total = 0.0; seen = 0
        for x, calendar, y in loader:
            x = x.cuda(); calendar = calendar.cuda(); y = y.cuda()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, calendar)
            loss = nn.functional.l1_loss(prediction, y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all().item()
                       for p in model.parameters()):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            total += float(loss.item()) * len(y); seen += len(y)
        assert seen == len(dataset)
        val_raw = predict_raw_gpu(model, validation, spec, config["batch_size"])
        val_mae = float(np.abs(val_raw - validation["y_raw"]).mean())
        improved = val_mae < best - 1e-12
        if improved:
            best = val_mae; best_epoch = epoch; bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        history.append({"epoch": epoch, "train_l1": total / seen, "validation_mae": val_mae,
                        "best": improved, "seconds": time.perf_counter() - started})
        logger.info("epoch %d train_l1=%.6f val_mae=%.6f improved=%s", epoch,
                    total / seen, val_mae, improved)
        if bad >= int(config["early_stopping_patience"]):
            break
    if best_state is None:
        raise RuntimeError("no finite validation checkpoint")
    model.load_state_dict(best_state)
    atomic_torch_save(out / "best_state.pt", best_state)
    atomic_csv(out / "training_history.csv", pd.DataFrame(history))
    for split, batch in (("validation", validation),):
        raw = predict_raw_gpu(model, batch, spec, config["batch_size"])
        frame = pd.DataFrame({"country": config["country"], "seed": config["seed"],
                              "split": split, "target_date": pd.to_datetime(batch["target_dates"]),
                              "y_true": batch["y_raw"], "y_pred": raw})
        atomic_csv(out / f"predictions_{split}.csv", frame)
    dev_batch, _ = load_masked(config, "development")
    raw_dev = predict_raw_gpu(model, dev_batch, spec, config["batch_size"])
    atomic_csv(out / "predictions_development.csv", pd.DataFrame({
        "country": config["country"], "seed": config["seed"], "split": "development",
        "target_date": pd.to_datetime(dev_batch["target_dates"]),
        "y_true": dev_batch["y_raw"], "y_pred": raw_dev}))
    atomic_json(out / "status.json", {
        "status": "complete", "stage": "dev", "best_epoch": best_epoch,
        "best_validation_mae": best, "history_epochs": len(history),
        "input_shape": list(train["sequence"].shape),
        "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "mask_audit": train_receipt, "created_utc": utc_now()})
    (out / "DONE").write_text("done\n", encoding="utf-8")


def run_final(config: dict, source: dict, source_spec: dict, out: Path, logger, epochs: int) -> None:
    train, train_receipt = load_masked(config, "train")
    development, development_receipt = load_masked(config, "development")
    if train["sequence"].shape[-1] != int(source_spec["input_channels"]):
        raise ValueError("masked input channels differ from source C model_spec")
    assert np.isnan(development["y_raw"]).all(), "2024 labels must be withheld"
    spec = model_spec(config, "C", train, source)
    spec["e2a_mask_control"] = {"cross_channels_unavailable": True,
                                "cross_count": train_receipt["cross_count"],
                                "mask_rule": train_receipt["method"]}
    spec["external_preprocessing_refitted"] = False
    spec["preprocessing_source"] = "same C scaler as the source task; no refit after masking"
    spec["masked_input_scaler_sha256"] = spec["preprocessing_sha256"]
    atomic_json(out / "mask_audit.json", {
        "train": train_receipt, "development": development_receipt,
        "source_array_sha256": sha256_file(PROJECT / config["data_directory"] / "arrays" /
                                           f"{config['country']}_C.npz")})
    atomic_json(out / "model_spec.json", spec)
    model = DailyMSGNet(spec).to(torch.device("cuda:0"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    dataset = TensorDataset(torch.from_numpy(train["sequence"]),
                            torch.from_numpy(train["known_target_calendar"]),
                            torch.from_numpy(train["y_scaled"]))
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]), num_workers=0)
    history = []
    for epoch in range(1, int(epochs) + 1):
        started = time.perf_counter(); model.train(); total = 0.0; seen = 0
        for x, calendar, y in loader:
            x = x.cuda(); calendar = calendar.cuda(); y = y.cuda()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, calendar)
            loss = nn.functional.l1_loss(prediction, y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all().item()
                       for p in model.parameters()):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            total += float(loss.item()) * len(y); seen += len(y)
        assert seen == len(dataset)
        history.append({"epoch": epoch, "train_l1": total / seen,
                        "seconds": time.perf_counter() - started})
        logger.info("epoch %d train_l1=%.6f", epoch, total / seen)
    raw = predict_raw_gpu(model, development, spec, config["batch_size"])
    assert np.isfinite(raw).all()
    atomic_csv(out / "predictions.csv", pd.DataFrame({
        "country": config["country"], "seed": config["seed"], "split": "development",
        "target_date": pd.to_datetime(development["target_dates"]), "y_pred": raw}))
    atomic_torch_save(out / "final_state.pt", model.state_dict())
    atomic_csv(out / "training_history.csv", pd.DataFrame(history))
    atomic_json(out / "status.json", {
        "status": "complete", "stage": "final", "epochs": int(epochs),
        "input_shape": list(train["sequence"].shape),
        "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "labels_withheld": True, "mask_audit": train_receipt,
        "epoch_source": "dev/status.json best_epoch",
        "dev_status_sha256": sha256_file(out.parent.parent / "dev" /
                                          f"msgnet__{config['country']}__L2__s{config['seed']}" /
                                          "status.json"),
        "created_utc": utc_now()})
    (out / "DONE").write_text("done\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", required=True, choices=["FRA", "DEU", "BEL"])
    parser.add_argument("--seed", required=True, type=int, choices=[11, 22, 33])
    parser.add_argument("--stage", required=True, choices=["dev", "final"])
    parser.add_argument("--epochs", type=int, default=None,
                        help="Optional final stage; must equal the dev best_epoch")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--run-root", type=Path,
                        default=Path("runs/e2a_local_local_20261125"))
    args = parser.parse_args()
    global PROJECT
    if args.project_root is not None:
        PROJECT = args.project_root.resolve()
    if not (PROJECT / "data/windows_28d_v1").exists():
        raise FileNotFoundError(f"project root does not contain data/windows_28d_v1: {PROJECT}")
    if args.stage == "final":
        for required in ["data/windows_28d_2024", "runs/rq1_gpu_20261121/final/tasks"]:
            if not (PROJECT / required).exists():
                raise FileNotFoundError(f"project root missing final asset: {required}")
    if args.stage == "dev" and args.epochs is not None:
        raise ValueError("dev stage must not use a fixed epoch override")
    if args.stage == "final":
        status_path = PROJECT / args.run_root / "dev" / f"msgnet__{args.country}__L2__s{args.seed}" / "status.json"
        if not status_path.exists():
            raise FileNotFoundError(f"missing dev status for final epoch: {status_path}")
        expected_epochs = int(json.loads(status_path.read_text(encoding="utf-8"))["best_epoch"])
        if args.epochs is not None and int(args.epochs) != expected_epochs:
            raise ValueError(f"final epoch override {args.epochs} != dev best_epoch {expected_epochs}")
        args.epochs = expected_epochs
    out = (PROJECT / args.run_root / args.stage /
           f"msgnet__{args.country}__L2__s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    config, source, source_spec = build_config(args.country, args.seed, args.stage, args.epochs)
    config["gpu_visible"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    atomic_json(out / "config.json", config)
    atomic_json(out / "source_task.json", {
        "source_task": find_source(args.country, args.seed).name,
        "source_config_sha256": sha256_file(find_source(args.country, args.seed) / "config.json"),
        "source_spec_sha256": sha256_file(find_source(args.country, args.seed) / "model_spec.json"),
        "source_repository": source["repository"], "source_commit": source["commit"]})
    logger = setup_logger(f"e2a.{args.stage}.{args.country}.{args.seed}", out / "task.log")
    seed_everything(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    configure_torch(args.seed, int(config["torch_threads"]), logger)
    if args.stage == "dev":
        run_dev(config, source, source_spec, out, logger)
    else:
        run_final(config, source, source_spec, out, logger, int(args.epochs))
    logger.info("DONE %s", out)


if __name__ == "__main__":
    main()
