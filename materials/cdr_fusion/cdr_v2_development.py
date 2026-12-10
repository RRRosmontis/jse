
import argparse
import json
from pathlib import Path

import pandas as pd

from cdr_replay import (LAYERS, GRID, load_prepared, add_reliability, add_direction,
                        build_fast, atomic_json, atomic_csv, sha256_file)
from cdr_v2 import certify_tri_state


def selection_design(frame):
    result = {}
    for h in LAYERS:
        part = frame[frame.layer == h]
        result[h] = {"occupied_days": int(part.target_date.nunique()), "rows": int(len(part))}
    return result


def active_coverage(frame, certificate, used_dates):
    part = frame[frame.target_date.isin(used_dates)].copy()
    dose = part.layer.map(lambda h: certificate["layers"][h]["certified_dose"]).to_numpy(float)
    active = (dose > 0) & (part.q.to_numpy(float) > 0) & (abs(part.direction.to_numpy(float)) > 1e-12)
    part["active"] = part.weight.to_numpy(float) * active
    n_dates = len(used_dates)
    overall = float(part.active.sum() / n_dates)
    by_country = {}
    for country, group in part.groupby("country"):
        # Each country accounts for 1/3 of total daily design weight.
        by_country[country] = float(group.active.sum() * 3 / n_dates)
    return overall, by_country


def run(args):
    root = Path(args.run_root)
    for unit in args.units:
        selection_path = root / f"selection/{unit}/selection.json"
        selection = json.loads(selection_path.read_text())
        selection_frame = add_reliability(load_prepared(root, unit, "validation"), selection["gates"])
        design = selection_design(selection_frame)
        calibration = add_reliability(load_prepared(root, unit, "development"), selection["gates"])
        calibration = add_direction(calibration, selection["gates"], selection["caps"])
        blocks = build_fast(calibration, LAYERS, selection["caps"])
        certificate = certify_tri_state(blocks, LAYERS, GRID, design)
        used_dates = [d.isoformat() for d in blocks["used_dates"]]
        overall, by_country = active_coverage(calibration, certificate, used_dates)
        artifact = {"evidence_identity": "development diagnostic only; 2023 is not a new v2 confirmatory calibration",
                    "unit": unit, "selection_sha256": sha256_file(selection_path),
                    "preregistration_v2_sha256": sha256_file(Path(args.preregistration)),
                    "selection_design": design, "calibration_active_coverage": overall,
                    "calibration_active_coverage_by_country": by_country,
                    "calibration_used_dates": [used_dates[0], used_dates[-1]],
                    "certificate": certificate}
        out = root / f"v2_development/{unit}"
        atomic_json(out / "tri_state.json", artifact)
        atomic_csv(out / "diagnostics.csv", pd.DataFrame(certificate["diagnostics"]))
        print(unit, "active", overall,
              "safe", {h: v["certified_dose"] for h, v in certificate["layers"].items()},
              "reasons", {h: v["reason_code"] for h, v in certificate["layers"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="/data/public/AgentX/paper-xb/研究实施/rq1_deep_models/runs/cdr_fusion_20261122")
    parser.add_argument("--preregistration", default=str(Path(__file__).with_name("preregistration_v2.json")))
    parser.add_argument("--units", nargs="+", default=["timexer__natural"])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
