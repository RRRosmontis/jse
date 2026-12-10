#!/usr/bin/env python3

from __future__ import annotations
import hashlib, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "final_2024_secondary_results/frozen/metrics_secondary_2024.csv"
OUT = Path(__file__).resolve().parent
PAPER = {
    ("timexer", "L", "equal_country_mean"): 21.7799,
    ("timexer", "C", "equal_country_mean"): 21.6166,
    ("timexer", "R", "equal_country_mean"): 21.6600,
    ("lightgbm_fixed", "L", "equal_country_mean"): 47.7263,
    ("lightgbm_fixed", "C", "equal_country_mean"): 44.8862,
    ("lightgbm_fixed", "R", "equal_country_mean"): 47.4305,
    ("lightgbm_tuned", "L", "equal_country_mean"): 47.8521,
    ("lightgbm_tuned", "C", "equal_country_mean"): 43.6525,
}
PAPER_SENS = {
    ("timexer", "L", "equal_country_mean"): 21.7951,
    ("timexer", "C", "equal_country_mean"): 21.6282,
    ("timexer", "R", "equal_country_mean"): 21.6747,
    ("lightgbm_fixed", "L", "equal_country_mean"): 49.4242,
    ("lightgbm_fixed", "C", "equal_country_mean"): 45.3611,
    ("lightgbm_fixed", "R", "equal_country_mean"): 49.1432,
    ("lightgbm_tuned", "L", "equal_country_mean"): 51.4708,
    ("lightgbm_tuned", "C", "equal_country_mean"): 43.9666,
}

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    frame = pd.read_csv(METRICS)
    lookup = {(r.model, r.method, r.country): float(r.mae) for r in frame.itertuples(index=False)}
    checks = []
    mismatches = []
    for (model, method, country), expected in PAPER.items():
        actual = lookup[(model, method, country)]
        ok = abs(actual - expected) < 5e-4
        checks.append({"model": model, "method": method, "country": country,
                       "paper": expected, "source": actual, "ok": ok})
        if not ok:
            mismatches.append(checks[-1])
    # R construction constraints
    constraints = {
        "timexer_FRA_R_equals_C": abs(lookup[("timexer", "R", "FRA")] - lookup[("timexer", "C", "FRA")]) < 1e-9,
        "lightgbm_fixed_DEU_R_equals_L": abs(lookup[("lightgbm_fixed", "R", "DEU")] - lookup[("lightgbm_fixed", "L", "DEU")]) < 1e-9,
        "lightgbm_fixed_DEU_C_lower_than_L": lookup[("lightgbm_fixed", "C", "DEU")] < lookup[("lightgbm_fixed", "L", "DEU")],
    }
    # Prediction-level R construction check on the TimeXer natural branch.
    with tarfile.open(ROOT / "next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz", "r:gz") as archive:
        raw = archive.extractfile("tasks/external__timexer__DEU__natural/method_predictions/natural.csv").read()
    tx = pd.read_csv(io.BytesIO(raw))
    alpha = tx["alpha__fixed_R_02"].to_numpy(float)
    recon = tx.pred__local_alpha0.to_numpy(float) + alpha * (tx.pred__direct_C.to_numpy(float) - tx.pred__local_alpha0.to_numpy(float))
    constraints["timexer_R_reconstruction_max_delta"] = float(np.max(np.abs(tx.pred__fixed_R_02.to_numpy(float) - recon))) < 1e-9
    # MSGNet entity rule: pressure MSGNet is a strict retrained branch, not the frozen model.
    design = (ROOT / "tex/publish/sections/design.tex").read_text(encoding="utf-8")
    results = (ROOT / "tex/publish/sections/results.tex").read_text(encoding="utf-8")
    entity_rule = {
        "design_states_strict_retraining_branch": "严格补训复现" in design,
        "pressure_note_mentions_retrained": "补训复现分支" in results and "不是原冻结" in results,
        "secondary_note_says_secondary": "次级" in results,
    }
    passed = (not mismatches) and all(constraints.values()) and all(entity_rule.values())
    payload = {"status": "complete" if passed else "fail", "passed": passed,
               "metrics_sha256": sha(METRICS), "checks": checks,
               "mismatch_count": len(mismatches), "r_construction": constraints,
               "entity_rule": entity_rule,
               "note": "Table 10 columns are ordered L/C/R; no L/C swap was found. The pressure MSGNet is a strict retrained branch and is disclosed separately from the frozen main model."}
    (OUT / "verification_e3.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["passed", "mismatch_count", "r_construction", "entity_rule"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
