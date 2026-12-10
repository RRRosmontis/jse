#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COUNTRIES = ["FRA", "DEU", "BEL"]
COUNTRY_SUFFIX = {"FRA": "FR", "DEU": "DE", "BEL": "BE"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def runs(values: np.ndarray) -> tuple[int, int]:
    missing = np.asarray(values, dtype=bool)
    if not missing.any():
        return 0, 0
    longest = count = 0
    previous = False
    for flag in missing:
        if flag and previous:
            count += 1
        elif flag:
            count = 1
        else:
            count = 0
        longest = max(longest, count)
        previous = bool(flag)
    starts = missing & ~np.r_[False, missing[:-1]]
    return int(starts.sum()), int(longest)


def quality_rows(frame: pd.DataFrame, value_columns: list[str], source: str,
                 complete_map: dict[tuple[str, str, str], pd.Series] | None = None) -> list[dict]:
    rows = []
    for country in COUNTRIES:
        for year, year_frame in frame[frame.country == country].groupby("year"):
            for channel in value_columns:
                part = year_frame[["date", channel]].sort_values("date")
                values = part[channel].to_numpy(float)
                observed = np.isfinite(values)
                run_count, longest = runs(np.isnan(values))
                complete_days = incomplete_days = 0
                if complete_map is not None:
                    hours = complete_map.get((country, str(channel), str(year)))
                    if hours is not None:
                        h = part.date.map(hours).to_numpy(float)
                        complete_days = int(np.sum(h == 24))
                        incomplete_days = int(np.sum((h > 0) & (h < 24)))
                rows.append({
                    "source": source, "country": country, "year": int(year),
                    "channel": channel, "days": len(part), "observed_days": int(observed.sum()),
                    "missing_days": int((~observed).sum()),
                    "coverage": float(observed.mean()),
                    "reported_zero_days": int(np.sum(observed & (values == 0))),
                    "negative_days": int(np.sum(observed & (values < 0))),
                    "missing_runs": run_count, "longest_missing_run_days": longest,
                    "complete_hour_days": complete_days,
                    "incomplete_hour_days": incomplete_days,
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path,
                        default=Path("materials/next_experiments/e5a/e5a_quality_audit_v1.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/e5a/results"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    p = {k: Path(v["path"]) for k, v in protocol["inputs"].items()
         if isinstance(v, dict) and "path" in v}
    coverage = pd.read_csv(p["coverage_2024"])
    hour_paths = [Path(x) for x in protocol["inputs"]["complete_hours_2024"]["paths"]]
    local_h = pd.read_csv(p["local_history"], parse_dates=["date"])
    local_24 = pd.read_csv(p["local_2024"], parse_dates=["date"])
    flow_h = pd.read_csv(p["flow_history"], parse_dates=["date"])
    flow_24 = pd.read_csv(p["flow_2024"], parse_dates=["date"])
    features = pd.read_csv(p["features_history"], parse_dates=["first_target_date"])

    local = pd.concat([local_h, local_24], ignore_index=True)
    local["year"] = local.date.dt.year
    value_cols = ["load_mwh"] + [f"gen_B{i:02d}_mwh" for i in range(1, 21)]
    if not all(c in local.columns for c in value_cols):
        raise ValueError("unexpected local channels")
    complete_map = {}
    hist_dir = p["local_history"].parent
    paths = list(hour_paths) + [hist_dir / f"{c}_daily_complete_hours.csv" for c in COUNTRIES]
    for path in paths:
        country = path.name.split("_")[0]
        ch = pd.read_csv(path, parse_dates=["date"])
        for column in [c for c in ch.columns if c != "date"]:
            mapped = "load_mwh" if column == "load" else f"gen_{column}_mwh"
            key = (country, mapped)
            series = ch.set_index("date")[column]
            complete_map[key] = series if key not in complete_map else pd.concat([complete_map[key], series])
    quality = []
    for country in COUNTRIES:
        part = local[local.country == country]
        for year, ypart in part.groupby("year"):
            for channel in value_cols:
                vals = ypart.sort_values("date")[channel].to_numpy(float)
                obs = np.isfinite(vals)
                r, longest = runs(np.isnan(vals))
                h = complete_map.get((country, channel))
                hvals = ypart.sort_values("date").date.map(h).to_numpy(float) if h is not None else np.full(len(ypart), np.nan)
                quality.append({
                    "source": "final_archive_local", "country": country, "year": int(year),
                    "channel": channel, "days": len(ypart), "observed_days": int(obs.sum()),
                    "missing_days": int((~obs).sum()), "coverage": float(obs.mean()),
                    "reported_zero_days": int(np.sum(obs & (vals == 0))),
                    "negative_days": int(np.sum(obs & (vals < 0))),
                    "missing_runs": r, "longest_missing_run_days": longest,
                    "complete_hour_days": int(np.sum(hvals == 24)),
                    "incomplete_hour_days": int(np.sum((hvals > 0) & (hvals < 24))),
                })
    quality = pd.DataFrame(quality)
    # Cross-border flows.
    flow = pd.concat([flow_h, flow_24], ignore_index=True)
    flow["year"] = flow.date.dt.year
    flow_cols = [c for c in flow.columns if c not in {"date", "year"}]
    if len(flow_cols) != 18:
        raise ValueError("flow channel count changed")
    flow_rows = []
    for year, block in flow.groupby("year"):
        for channel in flow_cols:
            vals = block.sort_values("date")[channel].to_numpy(float)
            obs = np.isfinite(vals)
            r, longest = runs(np.isnan(vals))
            target = channel.split("_")[-1]
            flow_rows.append({"source": "final_archive_flow", "year": int(year), "channel": channel,
                              "target": {"FR": "FRA", "DE": "DEU", "BE": "BEL"}[target],
                              "days": len(block), "observed_days": int(obs.sum()),
                              "missing_days": int((~obs).sum()), "coverage": float(obs.mean()),
                              "reported_zero_days": int(np.sum(obs & (vals == 0))),
                              "negative_days": int(np.sum(obs & (vals < 0))),
                              "missing_runs": r, "longest_missing_run_days": longest})
    flow_quality = pd.DataFrame(flow_rows)
    # Neighbor CI prepared lags, 2019-02..2023.
    features["year"] = features.first_target_date.dt.year
    neighbor_cols = [c for c in features.columns if c.startswith("neighbor_") and c.endswith("_lag0")]
    nb_rows = []
    for country in COUNTRIES:
        block = features[features.country == country]
        for year, ypart in block.groupby("year"):
            for channel in neighbor_cols:
                vals = ypart[channel].to_numpy(float)
                obs = np.isfinite(vals)
                r, longest = runs(np.isnan(vals))
                nb_rows.append({"source": "prepared_neighbor_ci", "country": country, "year": int(year),
                                "channel": channel, "days": len(ypart),
                                "observed_days": int(obs.sum()), "missing_days": int((~obs).sum()),
                                "coverage": float(obs.mean()),
                                "reported_zero_days": int(np.sum(obs & (vals == 0))),
                                "negative_days": int(np.sum(obs & (vals < 0))),
                                "missing_runs": r, "longest_missing_run_days": longest,
                                "complete_hour_days": None, "incomplete_hour_days": None})
    neighbor = pd.DataFrame(nb_rows)
    quality = pd.concat([quality, neighbor], ignore_index=True)
    status_map = {(str(r.country), int(r.year), str(r.variable)): str(r.status)
                  for r in coverage.itertuples(index=False)}
    quality["archive_status"] = ["no_complete_daily_value" if r.observed_days == 0 else "observed"
                                 for r in quality.itertuples(index=False)]
    # Synchronous flow outages.
    sync_rows = []
    regional_all = flow[flow_cols].isna().all(axis=1)
    for country in COUNTRIES:
        ext = [c for c in flow_cols if c.endswith(COUNTRY_SUFFIX[country])]
        if not ext:
            raise ValueError(country)
        for year, block in flow.groupby("year"):
            block = block.sort_values("date")
            all_ext = block[ext].isna().all(axis=1).to_numpy()
            any_ext = block[ext].isna().any(axis=1).to_numpy()
            run_count, longest = runs(all_ext)
            sync_rows.append({"country": country, "year": int(year), "external_channels": len(ext),
                              "days": len(block), "all_external_missing_days": int(all_ext.sum()),
                              "any_external_missing_days": int(any_ext.sum()),
                              "all_external_missing_runs": run_count,
                              "longest_all_external_missing_days": longest,
                              "regional_all18_missing_days": int(regional_all[block.index].sum())})
    sync = pd.DataFrame(sync_rows)
    # 2024 completion candidate: only fill NaN, never rewrite valid values.
    candidate = pd.read_csv(p["completion_candidate"], parse_dates=["date"])
    original = local_24.copy()
    if len(candidate) != len(original) or set(candidate.country) != set(COUNTRIES):
        raise ValueError("completion candidate grid changed")
    candidate = candidate.sort_values(["country", "date"]).reset_index(drop=True)
    original = original.sort_values(["country", "date"]).reset_index(drop=True)
    completion_rows = []
    for channel in value_cols:
        for country in COUNTRIES:
            mask = original.country == country
            o = original.loc[mask, channel].to_numpy(float)
            c = candidate.loc[mask, channel].to_numpy(float)
            valid = np.isfinite(o)
            if not np.allclose(o[valid], c[valid], equal_nan=False, atol=0.0, rtol=0.0):
                raise AssertionError(f"completion modified valid values: {country}/{channel}")
            completion_rows.append({"country": country, "channel": channel,
                                    "original_missing": int(np.sum(~valid)),
                                    "filled": int(np.sum(~valid & np.isfinite(c))),
                                    "still_missing": int(np.sum(~np.isfinite(c)))})
    completion = pd.DataFrame(completion_rows)
    provenance = pd.read_csv(p["completion_provenance"], parse_dates=["date"])
    provenance_summary = (provenance.groupby(["country", "variable", "source", "rule"], as_index=False)
                          .size().rename(columns={"size": "filled_rows"}))
    # Remaining 2024 gaps.
    gaps = quality[(quality.source == "final_archive_local") & (quality.year == 2024) &
                   (quality.missing_days > 0)].copy()
    gaps = gaps.merge(completion.rename(columns={"channel": "variable"})[["country", "variable", "filled", "still_missing"]],
                      left_on=["country", "channel"], right_on=["country", "variable"], how="left")
    gaps["filled"] = gaps.filled.fillna(0).astype(int)
    gaps["still_missing"] = gaps.still_missing.fillna(gaps.missing_days).astype(int)
    gaps = gaps.drop(columns=["variable"], errors="ignore")
    gaps["archive_status"] = [
        ("no_complete_daily_value" if r.observed_days == 0 and r.filled == 0 else
         "filled_by_official_source" if r.filled == r.missing_days and r.missing_days > 0 else
         "partial_official_fill" if r.filled > 0 else "archive_gap")
        for r in gaps.itertuples(index=False)]
    # Publication metadata audit.
    manifest = json.loads(p["manifest_2024"].read_text(encoding="utf-8"))
    publication = {"manifest_sha256": sha(p["manifest_2024"]),
                   "source": manifest.get("source"),
                   "raw_file_count": len(manifest.get("raw_files", [])),
                   "raw_has_created_or_release_time": False,
                   "derived_created_utc": manifest.get("created_utc"),
                   "first_release_audit": "not_recoverable",
                   "reason": "raw_files entries contain only name, bytes and SHA256; manifest created_utc is the derived-package creation time, not an official first release; prepared source_manifest calls it the latest response",
                   "prepared_verification_claim": "historical_first_publication_verified=false",
                   "note": "final archive absence is not interpreted as real-time outage"}
    quality.to_csv(args.output / "quality_by_country_year_channel.csv", index=False)
    flow_quality.to_csv(args.output / "flow_quality_by_channel.csv", index=False)
    sync.to_csv(args.output / "synchronous_outages.csv", index=False)
    completion.to_csv(args.output / "completion_summary.csv", index=False)
    provenance_summary.to_csv(args.output / "completion_provenance_summary.csv", index=False)
    gaps.to_csv(args.output / "archive_gaps_2024.csv", index=False)
    (args.output / "publication_audit.json").write_text(json.dumps(publication, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checks = {
        "local_rows_history": len(local_h) == 5478,
        "local_rows_2024": len(local_24) == 1098,
        "flow_rows_history": len(flow_h) == 1826,
        "flow_rows_2024": len(flow_24) == 366,
        "features_rows": len(features) == 5355,
        "completion_filled": int(completion.filled.sum()) == 869,
        "provenance_rows": len(provenance) == 869,
        "completion_grid": len(completion) == 63,
        "gap_rows": len(gaps) == 26,
        "sync_rows": len(sync) == 18,
        "all_external_zero": int(sync.all_external_missing_days.sum()) == 0,
        "regional_zero": int(sync.regional_all18_missing_days.sum()) == 0,
        "publication_not_recoverable": publication["first_release_audit"] == "not_recoverable",
    }
    input_paths = [p[k] for k in ["local_history", "flow_history", "features_history", "local_2024",
                                  "flow_2024", "completion_candidate", "completion_provenance", "manifest_2024"]]
    input_paths += [p["coverage_2024"]] + paths
    input_hashes = {str(path): sha(path) for path in sorted(set(input_paths))}
    checks["input_hash_count"] = len(input_hashes) == 15
    verification = {"passed": all(checks.values()), "checks": checks,
                    "input_hashes": input_hashes,
                    "coverage_hash": sha(p["coverage_2024"]),
                    "local_rows_history_2024": [len(local_h), len(local_24)],
                    "flow_rows_history_2024": [len(flow_h), len(flow_24)],
                    "features_rows": len(features),
                    "completion_filled_total": int(completion.filled.sum()),
                    "provenance_rows": len(provenance),
                    "quality_rows": len(quality), "flow_quality_rows": len(flow_quality),
                    "sync_rows": len(sync), "publication_first_release_available": False,
                    "role": protocol["evidence_role"]}
    if not verification["passed"]:
        raise AssertionError(f"E5a verification failed: {verification}")
    (args.output / "verification_e5a.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({
        "protocol_sha256": sha(args.protocol), "script_sha256": sha(Path(__file__).resolve()),
        "outputs": {x.name: sha(x) for x in sorted(args.output.iterdir()) if x.is_file()},
        "created_utc": str(pd.Timestamp.now("UTC")), "role": protocol["evidence_role"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("local quality", quality.source.value_counts().to_dict(), "flow", len(flow_quality), "sync", len(sync), "filled", int(completion.filled.sum()))


if __name__ == "__main__":
    main()
