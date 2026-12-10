#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_experiments" / "src"))
from e1_strong_baselines import COUNTRIES, holm_adjust, paired_stats

SEEDS = [11, 22, 33]
BETA_GRID = np.arange(0, 1.0001, 0.05)
LAMBDA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
BASELINE_NAMES = ["latest", "weekly", "equal", "latest_weekly_mix", "local_mix", "local_arx_mix", "arx"]
METHODS = BASELINE_NAMES + ["R", "L", "C"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_econ(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["target_date"] = pd.to_datetime(frame.Timestamp, format="%Y/%m/%d", errors="raise")
    out = frame[frame.ISO.isin(COUNTRIES)][["ISO", "target_date", "Value"]].rename(
        columns={"ISO": "country", "Value": "y"})
    out["y"] = pd.to_numeric(out.y, errors="raise")
    return out.sort_values(["country", "target_date"])


def arx_features(labels: pd.DataFrame, country: str, target_dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    
    series = labels[labels.country == country].set_index("target_date").y.sort_index()
    rows, targets = [], []
    for date in target_dates:
        lag = {k: series.get(date - pd.Timedelta(days=k), np.nan) for k in [2, 3, 7, 8, 14, 28]}
        hist = series.reindex([date - pd.Timedelta(days=k) for k in range(2, 30)]).to_numpy(float)
        if not np.isfinite(list(lag.values())).all() or not np.isfinite(hist).all():
            raise ValueError(f"nonfinite ARX input for {country} at {date.date()}")
        dow = date.dayofweek
        month = date.month
        doy = date.dayofyear
        rows.append([
            lag[2], lag[3], lag[7], lag[8], lag[14], lag[28],
            hist[:7].mean(), hist.mean(), hist.std(),
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            float(dow >= 5),
        ])
        targets.append(float(series.get(date, np.nan)))
    return np.asarray(rows, float), np.asarray(targets, float)


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> dict:
    
    xm = X.mean(axis=0)
    xs = X.std(axis=0)
    xs = np.where(xs > 1e-12, xs, 1.0)
    ym, ys = float(y.mean()), float(y.std())
    if ys <= 1e-12:
        raise ValueError("constant training target")
    z = (X - xm) / xs
    z = np.column_stack([np.ones(len(z)), z])
    target = (y - ym) / ys
    penalty = np.eye(z.shape[1])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(z.T @ z + lam * penalty, z.T @ target)
    return {"x_mean": xm, "x_scale": xs, "y_mean": ym, "y_scale": ys, "coef": coef}


def predict_ridge(model: dict, X: np.ndarray) -> np.ndarray:
    z = (X - model["x_mean"]) / model["x_scale"]
    z = np.column_stack([np.ones(len(z)), z])
    return model["y_mean"] + model["y_scale"] * (z @ model["coef"])


def seed_mean_mae(pred: np.ndarray, y: np.ndarray, dates: np.ndarray, seed: np.ndarray) -> float:
    frame = pd.DataFrame({"date": dates, "seed": seed, "error": np.abs(pred - y)})
    return float(frame.groupby("date").error.mean().mean())


def select_beta(L: np.ndarray, other: np.ndarray, y: np.ndarray, dates: np.ndarray, seed: np.ndarray) -> tuple[float, list[dict]]:
    records = []
    for beta in BETA_GRID:
        pred = beta * L + (1 - beta) * other
        records.append({"beta": float(beta), "mae": seed_mean_mae(pred, y, dates, seed)})
    best = min(records, key=lambda x: (x["mae"], x["beta"]))
    return float(best["beta"]), records


def align_by_date(values: np.ndarray, value_dates: pd.DatetimeIndex, target_dates: pd.Series) -> np.ndarray:
    
    lookup = dict(zip(value_dates, values))
    out = target_dates.map(lookup).to_numpy(float)
    if not np.isfinite(out).all():
        raise ValueError("date alignment produced nonfinite values")
    return out


def load_dev_l(root: Path, country: str) -> pd.DataFrame:
    parts = []
    for seed in SEEDS:
        path = root / f"msgnet__{country}__L__s{seed}" / "predictions_validation.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, parse_dates=["target_date"])
        cpath = root / f"msgnet__{country}__C__s{seed}" / "predictions_validation.csv"
        cross = pd.read_csv(cpath, parse_dates=["target_date"])
        if len(frame) != 361 or len(cross) != 361 or frame.y_true.isna().any() or frame.y_pred.isna().any():
            raise ValueError(f"invalid dev L/C {country}/{seed}")
        frame = frame[["country", "target_date", "seed", "y_true", "y_pred"]].merge(
            cross[["target_date", "y_pred"]].rename(columns={"y_pred": "y_pred_cross"}),
            on="target_date", validate="one_to_one")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def build_method_predictions(data: pd.DataFrame, selection: dict, labels: pd.DataFrame) -> pd.DataFrame:
    
    out = data.copy()
    label_map = labels.set_index(["country", "target_date"]).y
    for lag, name in [(2, "latest"), (7, "weekly")]:
        out[name] = label_map.reindex(pd.MultiIndex.from_arrays([out.country, out.target_date - pd.Timedelta(days=lag)])).to_numpy(float)
    if out[["latest", "weekly"]].isna().any().any():
        raise ValueError("missing final baseline source label")
    out["equal"] = (out.pred_L + out.pred_C) / 2
    out["latest_weekly_mix"] = out.beta_lw * out.latest + (1 - out.beta_lw) * out.weekly
    out["local_mix"] = out.beta_local * out.pred_L + (1 - out.beta_local) * out.latest
    out["local_arx_mix"] = out.beta_arx * out.pred_L + (1 - out.beta_arx) * out.arx
    out["R"] = out.pred_R
    out["L"] = out.pred_L
    out["C"] = out.pred_C
    return out


def compute_errors(data: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for method in METHODS:
        item = data[["country", "target_date", "seed"]].copy()
        item["method"] = method
        item["abs_error"] = np.abs(data[method].to_numpy(float) - data.y.to_numpy(float))
        pieces.append(item)
    errors = pd.concat(pieces, ignore_index=True)
    if errors.abs_error.isna().any() or not np.isfinite(errors.abs_error).all():
        raise ValueError("nonfinite method error")
    return errors.groupby(["country", "target_date", "method"], as_index=False).abs_error.mean()


def contrast_panel(errors: pd.DataFrame, reference: str) -> np.ndarray:
    a = errors[errors.method == "R"].set_index(["country", "target_date"]).abs_error
    b = errors[errors.method == reference].set_index(["country", "target_date"]).abs_error
    matrix = (a - b).rename("difference").reset_index().pivot(
        index="target_date", columns="country", values="difference")
    matrix = matrix.reindex(columns=COUNTRIES).sort_index()
    if matrix.shape != (366, 3) or matrix.isna().any().any():
        raise ValueError(f"incomplete contrast panel {reference}")
    return matrix.to_numpy(float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    inputs = protocol["inputs"]
    # Preflight all raw inputs before any prediction or score.
    input_files = [Path(inputs[k]) for k in ["frozen_per_seed", "labels", "reference_main_family", "timexer_absolute"]]
    for country in COUNTRIES:
        for seed in SEEDS:
            input_files.append(Path(inputs["dev_original_root"]) /
                               f"msgnet__{country}__L__s{seed}" / "predictions_validation.csv")
            input_files.append(Path(inputs["dev_original_root"]) /
                               f"msgnet__{country}__C__s{seed}" / "predictions_validation.csv")
    for path in input_files:
        if not path.exists():
            raise FileNotFoundError(path)
    input_hashes = {str(p): sha(p) for p in sorted(set(input_files), key=str)}
    expected = protocol.get("expected_hashes", {})
    if input_hashes != expected:
        raise AssertionError("E1b input hashes differ from frozen protocol")
    (args.output / "input_hashes.json").write_text(
        json.dumps(input_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    labels = load_econ(Path(inputs["labels"]))
    selection, selection_rows = {}, []
    for country in COUNTRIES:
        dev = load_dev_l(Path(inputs["dev_original_root"]), country)
        if dev.duplicated(["target_date", "seed"]).any():
            raise ValueError(f"duplicate dev rows {country}")
        dev_dates = pd.DatetimeIndex(sorted(dev.target_date.unique()))
        X_train, y_train = arx_features(labels, country, pd.date_range("2019-02-01", "2021-12-31"))
        X_sel, y_sel = arx_features(labels, country, dev_dates)
        y_true = dev.y_true.to_numpy(float)
        dates = dev.target_date.to_numpy()
        seed = dev.seed.to_numpy(int)
        L = dev.y_pred.to_numpy(float)
        C = dev.y_pred_cross.to_numpy(float)
        latest = labels.set_index(["country", "target_date"]).y.reindex(
            pd.MultiIndex.from_arrays([dev.country, dev.target_date - pd.Timedelta(days=2)])).to_numpy(float)
        weekly = labels.set_index(["country", "target_date"]).y.reindex(
            pd.MultiIndex.from_arrays([dev.country, dev.target_date - pd.Timedelta(days=7)])).to_numpy(float)
        if not np.isfinite([latest, weekly]).all():
            raise ValueError(f"nonfinite dev baseline {country}")
        arx_curves = []
        best_lambda = None
        best_arx = None
        for lam in LAMBDA_GRID:
            model = fit_ridge(X_train, y_train, lam)
            arx_pred = predict_ridge(model, X_sel)
            mae = seed_mean_mae(arx_pred, y_sel, dev_dates.to_numpy(), np.zeros(len(dev_dates), int))
            # Selection is country-specific on the 2022 date-level ARX errors.
            arx_curves.append({"lambda": lam, "mae": mae})
        best_lambda = min(arx_curves, key=lambda x: (x["mae"], x["lambda"]))["lambda"]
        arx_model = fit_ridge(X_train, y_train, best_lambda)
        arx_pred = predict_ridge(arx_model, X_sel)
        arx_full = align_by_date(arx_pred, dev_dates, dev.target_date)
        beta_lw, curve_lw = select_beta(latest, weekly, y_true, dates, seed)
        beta_local, curve_local = select_beta(L, latest, y_true, dates, seed)
        beta_arx, curve_arx = select_beta(L, arx_full, y_true, dates, seed)
        baseline_mae = {
            "latest": seed_mean_mae(latest, y_true, dates, seed),
            "weekly": seed_mean_mae(weekly, y_true, dates, seed),
            "equal": seed_mean_mae((L + C) / 2, y_true, dates, seed),
            "latest_weekly_mix": seed_mean_mae(beta_lw * latest + (1 - beta_lw) * weekly, y_true, dates, seed),
            "local_mix": seed_mean_mae(beta_local * L + (1 - beta_local) * latest, y_true, dates, seed),
            "local_arx_mix": seed_mean_mae(beta_arx * L + (1 - beta_arx) * arx_full, y_true, dates, seed),
            "arx": seed_mean_mae(arx_full, y_true, dates, seed),
        }
        best_baseline = min(baseline_mae, key=lambda k: (baseline_mae[k], k))
        selection[country] = {"lambda_arx": best_lambda, "beta_lw": beta_lw,
                              "beta_local": beta_local, "beta_arx": beta_arx,
                              "best_baseline_2022": best_baseline,
                              "baseline_mae_2022": baseline_mae}
        selection_rows.append(selection[country] | {"country": country})
    # Final ARX fit and 2024 predictions.
    frozen = pd.read_csv(inputs["frozen_per_seed"], parse_dates=["target_date"])
    frozen = frozen.merge(labels.rename(columns={"y": "y"}), on=["country", "target_date"], how="left", validate="many_to_one")
    if len(frozen) != 3294 or frozen.y.isna().any():
        raise ValueError("invalid frozen final labels")
    if not (frozen.groupby(["country", "target_date"]).seed.nunique() == 3).all():
        raise ValueError("2024 country/date grid does not contain exactly three seeds")
    if frozen.groupby("country").target_date.nunique().to_dict() != {c: 366 for c in COUNTRIES}:
        raise ValueError("2024 date grid is not 366 days per country")
    frozen["arx"] = np.nan
    for country in COUNTRIES:
        dates = pd.date_range("2019-02-01", "2023-12-30")
        X_train, y_train = arx_features(labels, country, dates)
        model = fit_ridge(X_train, y_train, selection[country]["lambda_arx"])
        dates_2024 = pd.DatetimeIndex(sorted(frozen[frozen.country == country].target_date.unique()))
        X_2024, _ = arx_features(labels, country, dates_2024)
        pred_2024 = predict_ridge(model, X_2024)
        lookup = dict(zip(dates_2024, pred_2024))
        mask = frozen.country == country
        frozen.loc[mask, "arx"] = frozen.loc[mask, "target_date"].map(lookup)
    frozen["beta_lw"] = frozen.country.map(lambda c: selection[c]["beta_lw"])
    frozen["beta_local"] = frozen.country.map(lambda c: selection[c]["beta_local"])
    frozen["beta_arx"] = frozen.country.map(lambda c: selection[c]["beta_arx"])
    data = build_method_predictions(frozen, selection, labels)
    if not np.isfinite(data[METHODS].to_numpy(float)).all():
        raise ValueError("nonfinite final baseline prediction")
    errors = compute_errors(data)
    country_metrics = errors.groupby(["country", "method"], as_index=False).abs_error.mean().rename(columns={"abs_error": "mae"})
    equal = country_metrics.groupby("method", as_index=False).mae.mean().assign(country="equal_country_mean")
    absolute = pd.concat([country_metrics, equal], ignore_index=True)
    rows = []
    for reference in BASELINE_NAMES:
        stats = paired_stats(contrast_panel(errors, reference), 14, 2000, 20261105)
        rows.append({"candidate": "R", "reference": reference,
                     **{k: stats[k] for k in ["difference", "ci95_low", "ci95_high", "p_value_unadjusted"]}})
    contrast_frame = pd.DataFrame(rows)
    contrast_frame["holm_adjusted_p"] = holm_adjust(contrast_frame.p_value_unadjusted.tolist())
    contrast_frame["family_size"] = len(BASELINE_NAMES)
    # TimeXer absolute context from existing external secondary predictions.
    timexer = pd.read_csv(inputs["timexer_absolute"])
    timexer = timexer[(timexer.unit == "timexer__natural") &
                      (timexer.method.isin(["local_alpha0", "direct_C", "fixed_R_02"]))].copy()
    timexer["method"] = timexer.method.map({"local_alpha0": "L", "direct_C": "C", "fixed_R_02": "R"})
    timexer = timexer.groupby(["unit", "method", "country"], as_index=False).mae.mean()
    # Reproduce the frozen E1 main-family contrasts.
    old = pd.read_csv(inputs["reference_main_family"])
    checks = []
    for reference in ["latest", "weekly", "equal"]:
        a = contrast_frame[contrast_frame.reference == reference].iloc[0]
        b = old[old.reference == reference].iloc[0]
        checks.append({"reference": reference, "difference_error": abs(a.difference - b.difference),
                       "ci95_low_error": abs(a.ci95_low - b.ci95_low),
                       "ci95_high_error": abs(a.ci95_high - b.ci95_high)})
    verification = {"passed": all(c["difference_error"] < 1e-9 and c["ci95_low_error"] < 1e-5 and c["ci95_high_error"] < 1e-5 for c in checks),
                    "reproduction_checks": checks, "input_hashes": input_hashes,
                    "protocol_sha256": sha(args.protocol), "script_sha256": sha(Path(__file__).resolve()),
                    "selection": selection, "evidence_role": protocol["evidence_role"]}
    if not verification["passed"]:
        raise AssertionError(verification)
    (args.output / "e1b_model_selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    absolute.to_csv(args.output / "e1b_absolute_mae.csv", index=False)
    contrast_frame.to_csv(args.output / "e1b_contrasts.csv", index=False)
    timexer.to_csv(args.output / "timexer_absolute_context.csv", index=False)
    (args.output / "verification_e1b.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs = {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    (args.output / "result_manifest.json").write_text(json.dumps({"status": "complete", "protocol_sha256": verification["protocol_sha256"], "script_sha256": verification["script_sha256"], "verification_sha256": sha(args.output / "verification_e1b.json"), "evidence_role": protocol["evidence_role"], "output_hashes": outputs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({"protocol_sha256": verification["protocol_sha256"], "script_sha256": verification["script_sha256"], "result_manifest_sha256": sha(args.output / "result_manifest.json"), "output_hashes": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, ensure_ascii=False, indent=2))
    print(contrast_frame.to_string(index=False))


if __name__ == "__main__":
    main()
