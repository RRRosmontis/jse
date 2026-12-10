#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COUNTRIES = ["FRA", "DEU", "BEL"]
SEEDS = [11, 22, 33]
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
ALPHA_C = {"BEL": 0.55, "DEU": 0.45, "FRA": 0.45}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path,
                        default=Path("materials/next_experiments/e2a/inputs"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/e2a/alpha_selection_e2a.json"))
    parser.add_argument("--selected-weights", type=Path,
                        default=Path("materials/next_experiments/e2a/inputs/selected_weights.csv"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    rows = []
    for country in COUNTRIES:
        pieces = []
        for seed in SEEDS:
            base = args.inputs / "original_dev" / f"msgnet__{country}__"
            l1 = pd.read_csv(base.with_name(base.name + f"L__s{seed}") / "predictions_validation.csv")
            c = pd.read_csv(base.with_name(base.name + f"C__s{seed}") / "predictions_validation.csv")
            l2 = pd.read_csv(args.inputs / "dev" / f"msgnet__{country}__L2__s{seed}" /
                             "predictions_validation.csv")
            for frame in (l1, c, l2):
                frame["target_date"] = pd.to_datetime(frame.target_date, errors="raise")
            keys = ["country", "target_date", "seed"]
            if len(l1) != 361 or len(c) != 361 or len(l2) != 361:
                raise ValueError(f"row count mismatch for {country}/s{seed}")
            merged = l1[keys + ["y_true", "y_pred"]].rename(columns={"y_pred": "L1"}).merge(
                c[keys + ["y_pred"]].rename(columns={"y_pred": "C"}), on=keys,
                validate="one_to_one").merge(
                l2[["target_date", "y_pred"]].rename(columns={"y_pred": "L2"}),
                on="target_date", validate="one_to_one")
            pieces.append(merged)
        data = pd.concat(pieces, ignore_index=True)
        if len(data) != 1083 or data.duplicated(["country", "target_date", "seed"]).any():
            raise ValueError(f"selection grid mismatch for {country}")
        curve = []
        for alpha in GRID:
            pred = data.L1.to_numpy(float) + alpha * (data.L2.to_numpy(float) - data.L1.to_numpy(float))
            curve.append({"alpha": float(alpha),
                          "mae": float(np.abs(pred - data.y_true.to_numpy(float)).mean())})
        best = min(curve, key=lambda item: (item["mae"], item["alpha"]))
        rows.append({"country": country, "alpha_LL": best["alpha"],
                     "selection_rows": len(data), "curve": curve,
                     "l1_source": "2019-2021 task validation predictions",
                     "l2_source": "masked C-shaped local-only 2022 validation"})
    weights = pd.read_csv(args.selected_weights)
    original_rows = weights[weights.model == "MSGNet_adapted"][["country", "alpha", "validation_rows"]]
    if len(original_rows) != 3 or original_rows.country.duplicated().any():
        raise ValueError("selected_weights MSGNet rows are not exactly one per country")
    if not (original_rows.validation_rows == 1083).all():
        raise ValueError("alpha_C source validation rows are not 1083")
    original = original_rows.set_index("country").alpha.to_dict()
    if original != ALPHA_C:
        raise ValueError(f"alpha_C source differs from frozen values: {original}")
    payload = {
        "status": "frozen_before_final_2024_L2",
        "role": "2022-only alpha selection; 2024 labels never used",
        "alpha_C": ALPHA_C,
        "alpha_C_source": str(args.selected_weights),
        "alpha_C_source_sha256": sha(args.selected_weights),
        "alpha_C_validation_rows": int(weights[weights.model == "MSGNet_adapted"].validation_rows.iloc[0]),
        "alpha_LL": {row["country"]: row["alpha_LL"] for row in rows},
        "countries": rows,
        "grid": GRID,
        "tie_break": "smaller alpha",
        "input_files": {str(p.relative_to(args.inputs)): sha(p) for p in sorted(args.inputs.rglob("*.csv"))},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("alpha_C", ALPHA_C)
    print("alpha_LL", payload["alpha_LL"])


if __name__ == "__main__":
    main()
