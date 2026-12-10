#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COUNTRIES = ["FRA", "DEU", "BEL"]
SEEDS = [11, 22, 33]
MAIN_METHODS = ["L", "C", "R", "latest", "weekly", "equal", "stack"]
ALPHA = {"BEL": 0.55, "DEU": 0.45, "FRA": 0.45}
BETA_LOCAL = {"FRA": 0.40, "DEU": 0.60, "BEL": 0.70}
INCOMING = {
    "FRA": ["BE_FR", "CH_FR", "DE_FR", "ES_FR", "IT_FR"],
    "DEU": ["AT_DE", "BE_DE", "CH_DE", "CZ_DE", "DK_DE", "FR_DE", "NL_DE",
            "PL_DE", "SE_DE", "NO_DE"],
    "BEL": ["FR_BE", "NL_BE", "DE_BE"],
}
OUTGOING = {"FRA": ["FR_BE", "FR_DE"], "DEU": ["DE_BE", "DE_FR"],
            "BEL": ["BE_FR", "BE_DE"]}
STATES = ["vre", "carbon", "net_import", "load"]
BINS = ["low", "mid", "high"]
BLOCK = 14
DRAWS = 2000
BOOT_SEED = 20261105
MIN_STRATUM_DAYS = 20
TOL_RAW_MAE = 5e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_labels(path: Path) -> pd.DataFrame:
    econ = pd.read_csv(path)
    econ["target_date"] = pd.to_datetime(econ["Timestamp"], format="%Y/%m/%d", errors="raise")
    labels = econ[econ.ISO.isin(COUNTRIES)][["ISO", "target_date", "Value"]].copy()
    labels = labels.rename(columns={"ISO": "country", "Value": "y"})
    labels["y"] = pd.to_numeric(labels.y, errors="raise")
    labels = labels[(labels.target_date >= "2024-01-01") & (labels.target_date <= "2024-12-31")]
    if len(labels) != 1098 or labels.duplicated(["country", "target_date"]).any() \
            or labels.y.isna().any():
        raise ValueError("2024 label grid is not exactly 3 countries x 366 days")
    return labels


def date_grid() -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", "2024-12-31", freq="D")


def panel_from_errors(errors: pd.DataFrame, methods: list[str]) -> dict[str, np.ndarray]:
    dates = date_grid()
    panels: dict[str, np.ndarray] = {}
    for method in methods:
        block = errors[errors.method == method]
        pivot = block.pivot(index="target_date", columns="country", values="abs_error")
        pivot = pivot.reindex(index=dates, columns=COUNTRIES)
        if pivot.shape != (366, 3) or pivot.isna().any().any():
            raise ValueError(f"incomplete panel for {method}")
        panels[method] = pivot.to_numpy(float)
    return panels


def circular_indices(n: int, draws: int, block: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(draws, nblocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(draws, -1)[:, :n]


def normalized_contrast(panel_a: np.ndarray, panel_b: np.ndarray, scale: np.ndarray,
                        idx: np.ndarray) -> dict[str, Any]:
    diff = (panel_a - panel_b) / scale[None, :]
    mean = diff.mean(axis=0)
    boot = diff[idx].mean(axis=1)                     # draws x 3
    pooled_boot = boot.mean(axis=1)
    return {
        "country": {c: {"norm_diff": float(mean[i]),
                        "ci_low": float(np.quantile(boot[:, i], .025)),
                        "ci_high": float(np.quantile(boot[:, i], .975))}
                    for i, c in enumerate(COUNTRIES)},
        "pooled": {"norm_diff": float(diff.mean()),
                   "ci_low": float(np.quantile(pooled_boot, .025)),
                   "ci_high": float(np.quantile(pooled_boot, .975))},
    }


def raw_contrast(panel_a: np.ndarray, panel_b: np.ndarray) -> dict[str, float]:
    d = panel_a - panel_b
    return {**{c: float(d[:, i].mean()) for i, c in enumerate(COUNTRIES)},
            "pooled": float(d.mean())}


def load_states(local_path: Path, flow_path: Path, labels: pd.DataFrame) -> pd.DataFrame:
    local = pd.read_csv(local_path)
    local.columns = [c.lstrip("\ufeff") for c in local.columns]
    flows = pd.read_csv(flow_path)
    flows.columns = [c.lstrip("\ufeff") for c in flows.columns]
    local["date"] = pd.to_datetime(local.date, errors="raise")
    flows["date"] = pd.to_datetime(flows.date, errors="raise")
    for col in ["gen_B16_mwh", "gen_B18_mwh", "gen_B19_mwh"]:
        local[col] = local[col].fillna(0.0)
    local["vre"] = (local.gen_B16_mwh + local.gen_B18_mwh + local.gen_B19_mwh) / local.load_mwh
    flows = flows.set_index("date")
    pieces = []
    for country in COUNTRIES:
        incoming = flows[[c for c in INCOMING[country] if c in flows.columns]].sum(axis=1)
        outgoing = flows[[c for c in OUTGOING[country] if c in flows.columns]].sum(axis=1)
        load = local[local.country == country].set_index("date").load_mwh.reindex(flows.index)
        pieces.append(pd.DataFrame({"country": country, "date": flows.index,
                                    "net_import": (incoming - outgoing).values,
                                    "load": load.values}))
    net = pd.concat(pieces, ignore_index=True)
    states = local[["country", "date", "load_mwh", "vre"]].merge(net, on=["country", "date"])
    states = states.merge(labels.rename(columns={"target_date": "date"}), on=["country", "date"],
                          how="left", validate="one_to_one")
    if len(states) != 1098 or states[["vre", "load", "net_import", "y"]].isna().any().any():
        raise ValueError("incomplete physical-state panel")
    states = states.rename(columns={"load_mwh": "load_raw", "y": "carbon"})
    states["net_import"] = states.net_import / states.load
    states["load"] = states.load_raw
    return states.sort_values(["country", "date"]).reset_index(drop=True)


def stratum_frame(states: pd.DataFrame, state: str) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for country in COUNTRIES:
        block = states[states.country == country].sort_values("date")
        values = block[state].to_numpy(float)
        bins = pd.qcut(values, 3, labels=BINS, duplicates="drop")
        out[country] = pd.Series(np.asarray(bins.astype(str)), index=block.date.to_numpy())
    return out


def stratified_contrast(panel_a: np.ndarray, panel_b: np.ndarray, scale: np.ndarray,
                        bins: dict[str, pd.Series], idx: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, country in enumerate(COUNTRIES):
        labels = bins[country].reindex(date_grid()).to_numpy()
        for bin_name in BINS:
            mask = labels == bin_name
            n = int(mask.sum())
            if n < MIN_STRATUM_DAYS:
                continue
            a = panel_a[mask, i]
            b = panel_b[mask, i]
            raw_diff = float(a.mean() - b.mean())
            norm_diff = raw_diff / float(scale[i])
            rel_improvement = float((b.mean() - a.mean()) / b.mean())
            selected = mask[idx]
            with np.errstate(invalid="ignore"):
                ab = np.where(selected, panel_a[idx, i], np.nan)
                bb = np.where(selected, panel_b[idx, i], np.nan)
                boot_norm = (np.nanmean(ab, axis=1) - np.nanmean(bb, axis=1)) / float(scale[i])
                boot_ri = (np.nanmean(bb, axis=1) - np.nanmean(ab, axis=1)) / np.nanmean(bb, axis=1)
            ok = selected.sum(axis=1) >= MIN_STRATUM_DAYS
            rows.append({"state": "", "country": country, "bin": bin_name, "n_days": n,
                         "mae_a": float(a.mean()), "mae_b": float(b.mean()),
                         "raw_diff": raw_diff, "norm_diff": norm_diff,
                         "norm_ci_low": float(np.quantile(boot_norm[ok], .025)),
                         "norm_ci_high": float(np.quantile(boot_norm[ok], .975)),
                         "rel_improvement": rel_improvement,
                         "ri_ci_low": float(np.quantile(boot_ri[ok], .025)),
                         "ri_ci_high": float(np.quantile(boot_ri[ok], .975))})
    return rows


def load_main_errors(path: Path) -> pd.DataFrame:
    errors = pd.read_csv(path, parse_dates=["target_date"])
    if len(errors) != 7686 or errors.duplicated(["country", "target_date", "method"]).any():
        raise ValueError("invalid main error grid")
    return errors


def load_timexer_panels(tar_path: Path, labels: pd.DataFrame) -> dict[str, np.ndarray]:
    frames = []
    wanted = {"local_alpha0": "L", "direct_C": "C", "fixed_R_02": "R"}
    with tarfile.open(tar_path, "r:gz") as archive:
        for country in COUNTRIES:
            member = f"tasks/external__timexer__{country}__natural/method_predictions/natural.csv"
            raw = archive.extractfile(member)
            if raw is None:
                raise ValueError(f"missing member {member}")
            frame = pd.read_csv(io.BytesIO(raw.read()), parse_dates=["target_date"])
            frame = frame.merge(labels, on=["country", "target_date"], how="left",
                                validate="many_to_one")
            if frame.y.isna().any() or len(frame) != 1098:
                raise ValueError(f"TimeXer natural grid incomplete for {country}")
            for method, short in wanted.items():
                frames.append(pd.DataFrame({
                    "country": country, "target_date": frame.target_date, "seed": frame.seed,
                    "method": short,
                    "abs_error": (frame[f"pred__{method}"] - frame.y).abs()}))
    errors = pd.concat(frames, ignore_index=True)
    errors = errors.groupby(["country", "target_date", "method"], as_index=False).abs_error.mean()
    return panel_from_errors(errors, ["L", "C", "R"])


def load_e2a_panels(root: Path, labels: pd.DataFrame) -> dict[str, np.ndarray]:
    pred_path = root / "next_experiments/e2a/inputs/predictions_per_seed_frozen.csv"
    pred = pd.read_csv(pred_path, parse_dates=["target_date"])
    if len(pred) != 3294:
        raise ValueError("unexpected E2a frozen prediction rows")
    pieces = []
    for country in COUNTRIES:
        for seed in SEEDS:
            path = root / "next_experiments/e2a/inputs/final" / f"msgnet__{country}__L2__s{seed}" / "predictions.csv"
            frame = pd.read_csv(path, parse_dates=["target_date"])
            if len(frame) != 366:
                raise ValueError(f"unexpected E2a L2 rows {country}/s{seed}")
            frame["country"] = country
            frame["seed"] = seed
            pieces.append(frame[["country", "target_date", "seed", "y_pred"]])
    l2 = pd.concat(pieces, ignore_index=True)
    data = pred.merge(l2, on=["country", "target_date", "seed"], how="left", validate="one_to_one")
    data = data.merge(labels, on=["country", "target_date"], how="left", validate="many_to_one")
    if data[["pred_L", "pred_C", "pred_R", "y_pred", "y"]].isna().any().any():
        raise ValueError("missing E2a prediction or label")
    data["pred_R_LL"] = data.pred_L + data.country.map(ALPHA) * (data.y_pred - data.pred_L)
    data["pred_R_cross"] = data.pred_L + data.country.map(ALPHA) * (data.pred_C - data.pred_L)
    max_delta = float(np.max(np.abs(data.pred_R_cross - data.pred_R)))
    if max_delta > 1e-9:
        raise ValueError(f"E2a cross reconstruction mismatch {max_delta}")
    frames = []
    for method, column in [("L", "pred_L"), ("R_cross", "pred_R_cross"), ("R_LL", "pred_R_LL")]:
        frames.append(pd.DataFrame({"country": data.country, "target_date": data.target_date,
                                    "method": method,
                                    "abs_error": (data[column] - data.y).abs()}))
    errors = pd.concat(frames, ignore_index=True)
    errors = errors.groupby(["country", "target_date", "method"], as_index=False).abs_error.mean()
    panels = panel_from_errors(errors, ["L", "R_cross", "R_LL"])
    return panels, max_delta


def load_local_mix_panel(root: Path, labels: pd.DataFrame) -> np.ndarray:
    path = root / "next_experiments/runs/e1_strong_baselines_20261125_v2/predictions_e1_2024.csv"
    pred = pd.read_csv(path, parse_dates=["target_date"])
    econ = pd.read_csv(root / "实验交接_20261120/核查资料/econ.csv")
    econ["target_date"] = pd.to_datetime(econ["Timestamp"], format="%Y/%m/%d", errors="raise")
    full = econ[econ.ISO.isin(COUNTRIES)][["ISO", "target_date", "Value"]].rename(
        columns={"ISO": "country", "Value": "y"})
    lag = full.copy()
    lag["target_date"] = lag.target_date + pd.Timedelta(days=2)
    lag = lag.rename(columns={"y": "y_lag2"})
    data = pred.merge(labels, on=["country", "target_date"], how="left", validate="many_to_one")
    data = data.merge(lag, on=["country", "target_date"], how="left", validate="many_to_one")
    if data[["pred_L", "y", "y_lag2"]].isna().any().any():
        raise ValueError("missing local_mix inputs")
    mix = data.country.map(BETA_LOCAL) * data.pred_L + (1 - data.country.map(BETA_LOCAL)) * data.y_lag2
    frame = pd.DataFrame({"country": data.country, "target_date": data.target_date,
                          "method": "local_mix", "abs_error": (mix - data.y).abs()})
    frame = frame.groupby(["country", "target_date", "method"], as_index=False).abs_error.mean()
    return panel_from_errors(frame, ["local_mix"])["local_mix"]


def verify_inputs(root: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    actual = {}
    for rel, expected in protocol["expected_hashes"].items():
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(path)
        digest = sha256(path)
        if digest != expected:
            raise ValueError(f"hash mismatch for {rel}: {digest} != {expected}")
        actual[rel] = digest
    l2_files = sorted((root / "next_experiments/e2a/inputs/final").glob("msgnet__*__L2__s*/predictions.csv"))
    if len(l2_files) != 9:
        raise ValueError(f"expected 9 E2a L2 prediction files, got {len(l2_files)}")
    l2_manifest = "\n".join(f"{p.parent.name}/{p.name}:{sha256(p)}" for p in l2_files)
    l2_digest = hashlib.sha256(l2_manifest.encode()).hexdigest()
    if l2_digest != protocol["expected_e2a_l2_manifest_sha256"]:
        raise ValueError(f"E2a L2 manifest mismatch: {l2_digest}")
    return {"file_hashes": actual, "e2a_l2_manifest_sha256": l2_digest,
            "e2a_l2_file_count": len(l2_files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("/mnt/A/documents/edu/papers/9_系统工程学报/materials"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()
    protocol = read_json(args.protocol)
    verification = {"protocol_sha256": sha256(args.protocol),
                    "script_sha256": sha256(Path(__file__).resolve())}
    verification["inputs"] = verify_inputs(root, protocol)

    labels = load_labels(root / "实验交接_20261120/核查资料/econ.csv")
    errors = load_main_errors(root / "next_experiments/runs/e1_strong_baselines_20261125_v2/errors_seed_averaged_e1.csv")
    panels = panel_from_errors(errors, MAIN_METHODS)
    panels["local_mix"] = load_local_mix_panel(root, labels)
    scale = panels["weekly"].mean(axis=0)
    idx = circular_indices(366, DRAWS, BLOCK, BOOT_SEED)

    # normalized main metrics
    metric_rows = []
    for method in ["L", "C", "R", "latest", "weekly", "equal", "local_mix"]:
        for i, country in enumerate(COUNTRIES):
            metric_rows.append({"backbone": "msgnet", "method": method, "country": country,
                                "mae": float(panels[method][:, i].mean()),
                                "weekly_scale": float(scale[i]),
                                "nmae": float(panels[method][:, i].mean() / scale[i])})
    timexer = load_timexer_panels(root / "next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz",
                                  labels)
    for method in ["L", "C", "R"]:
        for i, country in enumerate(COUNTRIES):
            metric_rows.append({"backbone": "timexer", "method": method, "country": country,
                                "mae": float(timexer[method][:, i].mean()),
                                "weekly_scale": float(scale[i]),
                                "nmae": float(timexer[method][:, i].mean() / scale[i])})
    metrics = pd.DataFrame(metric_rows)

    contrasts = []
    contrast_specs = [
        ("msgnet", "R", "L"), ("msgnet", "R", "C"), ("msgnet", "C", "L"),
        ("msgnet", "R", "latest"), ("msgnet", "R", "equal"), ("msgnet", "R", "local_mix"),
        ("timexer", "R", "L"), ("timexer", "R", "C"), ("timexer", "C", "L"),
    ]
    for backbone, candidate, reference in contrast_specs:
        panel = panels if backbone == "msgnet" else timexer
        norm = normalized_contrast(panel[candidate], panel[reference], scale, idx)
        raw = raw_contrast(panel[candidate], panel[reference])
        for country in COUNTRIES + ["pooled"]:
            if country == "pooled":
                row = {"backbone": backbone, "candidate": candidate, "reference": reference,
                       "country": "equal_country_mean", "raw_diff": raw["pooled"],
                       **norm["pooled"], "n_days": 366}
            else:
                row = {"backbone": backbone, "candidate": candidate, "reference": reference,
                       "country": country, "raw_diff": raw[country], **norm["country"][country],
                       "n_days": 366}
            contrasts.append(row)
    contrasts = pd.DataFrame(contrasts)

    # attribution decomposition (E2a)
    e2 = load_e2a_panels(root, labels)
    e2_panels, e2_max_delta = e2
    verification["e2a_reconstruction_max_abs_delta"] = e2_max_delta
    decomposition_rows = []
    components = [("local_ensemble", "R_LL", "L"), ("cross_specific", "R_cross", "R_LL"),
                  ("total", "R_cross", "L")]
    for name, candidate, reference in components:
        norm = normalized_contrast(e2_panels[candidate], e2_panels[reference], scale, idx)
        raw = raw_contrast(e2_panels[candidate], e2_panels[reference])
        for country in COUNTRIES + ["pooled"]:
            if country == "pooled":
                decomposition_rows.append({"component": name,
                                           "country": "equal_country_mean",
                                           "raw_diff": raw["pooled"], **norm["pooled"]})
            else:
                decomposition_rows.append({"component": name, "country": country,
                                           "raw_diff": raw[country], **norm["country"][country]})
    decomposition = pd.DataFrame(decomposition_rows)
    total_by_country = decomposition[decomposition.component == "total"].set_index("country").norm_diff
    decomposition["share_of_country_total"] = [
        row.norm_diff / total_by_country[row.country] for row in decomposition.itertuples(index=False)]
    pooled_total = float(total_by_country["equal_country_mean"])
    decomposition["share_of_pooled_total"] = [
        np.nan if row.country == "equal_country_mean" else row.norm_diff / (3.0 * pooled_total)
        for row in decomposition.itertuples(index=False)]

    # physical-state strata
    states = load_states(root / "final_2024_inputs/daily_local_inputs_2024.csv",
                         root / "final_2024_inputs/daily_incoming_flow_utc_mwh_2024.csv", labels)
    state_rows = []
    state_specs = [
        ("msgnet_R_minus_L", panels["R"], panels["L"]),
        ("msgnet_cross_minus_LL", e2_panels["R_cross"], e2_panels["R_LL"]),
        ("timexer_R_minus_L", timexer["R"], timexer["L"]),
    ]
    for contrast_name, panel_a, panel_b in state_specs:
        for state in STATES:
            bins = stratum_frame(states, state)
            rows = stratified_contrast(panel_a, panel_b, scale, bins, idx)
            for row in rows:
                row["contrast"] = contrast_name
                row["state"] = state
            state_rows.extend(rows)
    strata = pd.DataFrame(state_rows)[["contrast", "state", "country", "bin", "n_days",
                                       "mae_a", "mae_b", "raw_diff", "norm_diff",
                                       "norm_ci_low", "norm_ci_high", "rel_improvement",
                                       "ri_ci_low", "ri_ci_high"]]

    # verification
    published = {"L": 23.4784, "C": 23.3257, "R": 22.5645}
    checks = {}
    for method, value in published.items():
        checks[f"raw_mae_{method}"] = abs(float(panels[method].mean()) - value) < TOL_RAW_MAE
    checks["raw_R_minus_L"] = abs(float((panels["R"] - panels["L"]).mean()) + 0.9139) < TOL_RAW_MAE
    checks["raw_local_mix"] = abs(float(panels["local_mix"].mean()) - 21.8358) < 5e-3
    checks["timexer_raw_mae"] = all(
        abs(float(timexer[m].mean()) - v) < 5e-4
        for m, v in {"L": 21.7799, "C": 21.6166, "R": 21.6600}.items())
    e2_raw = decomposition[(decomposition.component == "cross_specific") &
                           (decomposition.country == "equal_country_mean")].raw_diff.iloc[0]
    checks["e2a_raw_cross_pooled"] = abs(float(e2_raw) + 0.0232) < 1e-3
    checks["date_grid"] = len(labels) == 1098
    checks["strata_complete"] = len(strata) == 3 * len(STATES) * 3 * 3
    verification["checks"] = checks
    verification["passed"] = all(checks.values())
    if not verification["passed"]:
        raise AssertionError(verification)

    metrics.to_csv(args.output / "normalized_metrics.csv", index=False)
    contrasts.to_csv(args.output / "normalized_contrasts.csv", index=False)
    decomposition.to_csv(args.output / "attribution_decomposition.csv", index=False)
    strata.to_csv(args.output / "state_strata.csv", index=False)
    write_json(args.output / "verification_e7.json", verification)

    outputs = {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    result_manifest = {"status": "complete", "protocol_sha256": verification["protocol_sha256"],
                       "script_sha256": verification["script_sha256"],
                       "verification_sha256": sha256(args.output / "verification_e7.json"),
                       "evidence_role": protocol["evidence_role"], "output_hashes": outputs}
    write_json(args.output / "result_manifest.json", result_manifest)
    run_manifest = {"protocol_sha256": verification["protocol_sha256"],
                    "script_sha256": verification["script_sha256"],
                    "result_manifest_sha256": sha256(args.output / "result_manifest.json"),
                    "python": sys.version.split()[0], "pandas": pd.__version__,
                    "numpy": np.__version__, "output_hashes": outputs}
    write_json(args.output / "run_manifest.json", run_manifest)
    print("verification:", json.dumps(checks, ensure_ascii=False))
    print(contrasts[contrasts.country == "equal_country_mean"].to_string(index=False))
    print(decomposition.to_string(index=False))


if __name__ == "__main__":
    main()
