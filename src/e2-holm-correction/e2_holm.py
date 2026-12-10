#!/usr/bin/env python3

from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E7 = HERE.parent / "e7"
sys.path.insert(0, str(E7))
from e7_scale_states import (COUNTRIES, BOOT_SEED, BLOCK, DRAWS, circular_indices,
                             load_labels, load_main_errors, load_e2a_panels,
                             panel_from_errors)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm(pvals: np.ndarray) -> np.ndarray:
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvals[idx])))
        adjusted[idx] = running
    return adjusted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    hashes = {}
    for rel, expected in protocol["expected_hashes"].items():
        path = args.root / rel
        actual = sha(path)
        if actual != expected:
            raise ValueError(f"hash mismatch {rel}")
        hashes[rel] = actual
    root = args.root
    labels = load_labels(root / "实验交接_20261120/核查资料/econ.csv")
    errors = load_main_errors(root / "next_experiments/runs/e1_strong_baselines_20261125_v2/errors_seed_averaged_e1.csv")
    scale = panel_from_errors(errors, ["weekly"])["weekly"].mean(axis=0)
    e2, max_delta = load_e2a_panels(root, labels)
    diff = (e2["R_cross"] - e2["R_LL"]) / scale[None, :]
    idx = circular_indices(366, DRAWS, BLOCK, BOOT_SEED)
    rows = []
    for i, country in enumerate(COUNTRIES):
        series = diff[:, i]
        observed = float(series.mean())
        null = (series - observed)[idx].mean(axis=1)
        p = float((1 + np.sum(np.abs(null) >= abs(observed))) / (DRAWS + 1))
        boot = diff[idx, i].mean(axis=1)
        rows.append({"country": country, "observed_norm_diff": observed,
                     "ci_low": float(np.quantile(boot, .025)),
                     "ci_high": float(np.quantile(boot, .975)), "p_raw": p})
    frame = pd.DataFrame(rows)
    frame["p_holm"] = holm(frame.p_raw.to_numpy())
    frame["family_size"] = len(frame)
    frame.to_csv(args.output / "country_holm.csv", index=False)
    pooled = diff.mean(axis=1)
    pooled_obs = float(pooled.mean())
    pooled_p = float((1 + np.sum(np.abs((pooled - pooled_obs)[idx].mean(axis=1)) >= abs(pooled_obs))) / (DRAWS + 1))
    summary = {"contrast": "normalized R_cross - R_LL_common",
               "family": "3 countries, Holm m=3",
               "pooled": {"observed": pooled_obs, "p_raw": pooled_p,
                          "note": "descriptive; not part of the 3-country Holm family"},
               "e2a_reconstruction_max_delta": max_delta,
               "bootstrap": {"block_days": BLOCK, "draws": DRAWS, "seed": BOOT_SEED},
               "input_hashes": hashes,
               "protocol_sha256": sha(args.protocol),
               "script_sha256": sha(Path(__file__).resolve())}
    (args.output / "e2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checks = {"three_countries": len(frame) == 3,
              "holm_dominates_raw": bool((frame.p_holm >= frame.p_raw - 1e-12).all()),
              "reconstruction_exact": max_delta == 0.0}
    verification = {"passed": all(checks.values()), "checks": checks,
                    "protocol_sha256": summary["protocol_sha256"],
                    "script_sha256": summary["script_sha256"]}
    (args.output / "verification_e2.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not verification["passed"]:
        raise AssertionError(verification)
    outputs = {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    (args.output / "result_manifest.json").write_text(json.dumps(
        {"status": "complete", "verification_sha256": sha(args.output / "verification_e2.json"),
         "output_hashes": outputs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(frame.to_string(index=False))
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
