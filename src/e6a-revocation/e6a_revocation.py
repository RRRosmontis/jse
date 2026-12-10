#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAYERS = tuple(f"{c}|{b}" for c in ("BEL", "DEU", "FRA") for b in range(4))
BLOCK = 14
N_BLOCKS = 25
DRIFT_START = 13  # 1-based
DELTA_BENEFIT = -0.03
DELTA_HARM = 0.03
ALPHA = 0.01


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_blocks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    X, R = z["X"], z["R"]
    if X.shape != (363, 12, 5) or R.shape != (363, 12, 5):
        raise ValueError("unexpected CMB arrays")
    h = LAYERS.index("FRA|2")
    dose = 1  # 0.25
    m = X[:N_BLOCKS * BLOCK, h, dose].reshape(N_BLOCKS, BLOCK).mean(axis=1)
    r = R[:N_BLOCKS * BLOCK, h, dose].reshape(N_BLOCKS, BLOCK).mean(axis=1)
    if not np.isfinite(m).all() or not np.isfinite(r).all() or (r < 0).any():
        raise ValueError("invalid block moments")
    return m, r


def ucb(window: np.ndarray, radius: np.ndarray, alpha: float = ALPHA) -> float:
    return float(window.mean() + math.sqrt(2.0 * math.log(1.0 / alpha) *
                                           float(np.sum(radius ** 2))) / len(window))


def simulate(m: np.ndarray, r: np.ndarray, delta: np.ndarray, policy: str,
             rng: np.random.Generator) -> dict:
    observed = m + delta + rng.uniform(-r, r)
    active = np.ones(N_BLOCKS, dtype=bool)
    revoked_at = None
    if policy == "always_local":
        active[:] = False
    elif policy == "never_revoke":
        pass
    elif policy in {"fixed_review_5", "fixed_review_3"}:
        reviews = [5, 10, 15, 20, 25] if policy == "fixed_review_5" else [10, 15, 20]
        for b in reviews:  # review after 1-based block b
            lo = max(0, b - 5)
            window = observed[lo:b]
            radius = r[lo:b]
            if ucb(window, radius) > 0.0:
                revoked_at = b + 1  # first inactive block, 1-based
                active[b:] = False
                break
    else:
        raise ValueError(policy)
    harm = float(np.sum(np.maximum(delta, 0.0) * active))
    benefit = float(np.sum(np.maximum(-delta, 0.0) * active))
    total_benefit = float(np.sum(np.maximum(-delta, 0.0)))
    post_drift = revoked_at is not None and revoked_at >= DRIFT_START
    return {"policy": policy, "revoked": revoked_at is not None, "post_drift_revoked": post_drift,
            "revoked_at_block": revoked_at,
            "detection_delay": (revoked_at - DRIFT_START) if post_drift else None,
            "harm": harm, "benefit_retention": benefit / total_benefit if total_benefit else 0.0,
            "active_blocks": int(active.sum()), "observed": observed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path,
                        default=Path("materials/next_experiments/e6a/e6a_revocation_v1.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("materials/next_experiments/e6a/results"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    data_path = Path(protocol["input"])
    m, r = load_blocks(data_path)
    rng = np.random.default_rng(int(protocol["seed"]))
    reps = int(protocol["repetitions"])
    rows, examples = [], []
    for scenario, delta in {
        "stationary_benefit": np.full(N_BLOCKS, DELTA_BENEFIT),
        "sign_flip_drift": np.concatenate([np.full(DRIFT_START - 1, DELTA_BENEFIT),
                                           np.full(N_BLOCKS - (DRIFT_START - 1), DELTA_HARM)]),
    }.items():
        for policy in ["never_revoke", "fixed_review_5", "fixed_review_3", "always_local"]:
            sims = [simulate(m, r, delta, policy, rng) for _ in range(reps)]
            detect = [s for s in sims if s["post_drift_revoked"]]
            rows.append({
                "scenario": scenario, "policy": policy, "reps": reps,
                "pre_drift_revoke_rate": sum(s["revoked"] and not s["post_drift_revoked"] for s in sims) / reps,
                "detection_rate": len(detect) / reps,
                "mean_detection_delay_blocks": float(np.mean([s["detection_delay"] for s in detect])) if detect else None,
                "mean_harm": float(np.mean([s["harm"] for s in sims])),
                "mean_benefit_retention": float(np.mean([s["benefit_retention"] for s in sims])),
                "false_revoke_rate": (sum(s["revoked"] for s in sims) / reps) if scenario == "stationary_benefit" else None,
                "mean_active_blocks": float(np.mean([s["active_blocks"] for s in sims])),
            })
            if scenario == "sign_flip_drift" and policy == "fixed_review_5":
                for b, (m_b, r_b, d_b) in enumerate(zip(m, r, delta), 1):
                    examples.append({"block": b, "actual_block_mean": float(m_b),
                                     "radius": float(r_b), "delta": float(d_b),
                                     "active_never": 1,
                                     "active_fixed_review_5": int(b < (detect[0]["revoked_at_block"] or 10**9))})
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output / "policy_summary.csv", index=False)
    pd.DataFrame(examples).to_csv(args.output / "block_stream_example.csv", index=False)
    drift = summary[summary.scenario == "sign_flip_drift"].set_index("policy")
    stationary = summary[summary.scenario == "stationary_benefit"].set_index("policy")
    checks = {
        "blocks": N_BLOCKS == len(m), "finite": bool(np.isfinite(m).all() and np.isfinite(r).all()),
        "drift_fixed5_reduces_harm": bool(drift.loc["fixed_review_5", "mean_harm"] <
                                          drift.loc["never_revoke", "mean_harm"]),
        "drift_fixed3_reduces_harm": bool(drift.loc["fixed_review_3", "mean_harm"] <
                                          drift.loc["never_revoke", "mean_harm"]),
        "stationary_false_revoke_reported": bool(stationary.loc["fixed_review_5", "false_revoke_rate"] is not None),
        "no_nan": not summary[["mean_harm", "mean_benefit_retention", "mean_active_blocks"]].isna().any().any(),
    }
    verification = {"passed": all(checks.values()), "checks": checks,
                    "protocol_sha256": sha(args.protocol), "input_sha256": sha(data_path),
                    "layer": "FRA|2", "dose": 0.25, "reps": reps,
                    "evidence_role": protocol["evidence_role"],
                    "real_revocation": False}
    if not verification["passed"]:
        raise AssertionError(verification)
    (args.output / "verification_e6.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({
        "protocol_sha256": sha(args.protocol), "script_sha256": sha(Path(__file__).resolve()),
        "outputs": {p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        "evidence_role": protocol["evidence_role"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
