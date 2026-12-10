#!/usr/bin/env python3

import json
from pathlib import Path
import numpy as np, pandas as pd

C = ["FRA","DEU","BEL"]
# from D4 (14-day Newey-West LRV of the 2024 net cross-border series) and point estimates
LRV = {"FRA":0.793,"DEU":122.897,"BEL":10.858}
THETA = {"FRA":-0.1891,"DEU":0.2120,"BEL":-0.0925}
WEEKLY = {"FRA":4.0911,"DEU":60.4219,"BEL":23.7459}
Z = 1.959964

def h(n, lrv): return Z*np.sqrt(lrv/n)

def classify(theta, lrv, n, delta):
    hj = h(n, lrv)
    if theta + hj < -delta: return "improvement"
    if abs(theta) + hj < delta: return "equivalence"
    return "undetermined"

def required_n(theta, lrv, delta):
    
    cands = []
    # equivalence: |theta| + z sqrt(lrv/n) < delta  -> n > lrv (z/(delta-|theta|))^2
    if delta > abs(theta):
        cands.append(lrv*(Z/(delta-abs(theta)))**2)
    # improvement: theta + z sqrt(lrv/n) < -delta -> needs theta < -delta; n > lrv (z/(|theta|-delta))^2
    if theta < -delta:
        cands.append(lrv*(Z/(abs(theta)-delta))**2)
    return min(cands) if cands else np.inf

def main():
    out = Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    rows = []
    for delta in [0.5, 0.25]:
        for c in C:
            n366 = classify(THETA[c], LRV[c], 366, delta)
            nreq = required_n(THETA[c], LRV[c], delta)
            rows.append({"delta":delta,"country":c,"theta":THETA[c],"lrv":LRV[c],
                         "state_at_366":n366,"h_at_366":round(h(366,LRV[c]),4),
                         "required_n_days":round(nreq,1) if np.isfinite(nreq) else None,
                         "required_years":round(nreq/366,2) if np.isfinite(nreq) else None})
    df = pd.DataFrame(rows); df.to_csv(out/"e19_certification_states.csv", index=False)
    print("== three-state certification (delta = practical equivalence bound, kg CO2/MWh) ==")
    print(df.to_string(index=False))

    # sample allocation under fixed total budget
    # required n at delta=0.5 (primary)
    delta = 0.5
    nreq = {c: required_n(THETA[c], LRV[c], delta) for c in C}
    print("\n== required n (days) for definitive classification at delta=0.5 ==")
    for c in C: print(f"  {c}: {nreq[c]:.0f} days ({nreq[c]/366:.1f} years)" if np.isfinite(nreq[c]) else f"  {c}: infeasible")
    # allocation: maximize #countries certified, budget B (country-days), greedy cheapest-first vs equal split
    alloc_rows = []
    feasible = {c: nreq[c] for c in C if np.isfinite(nreq[c])}
    for B in [150, 300, 500, 800, 1098]:
        # equal split
        neq = B/3
        eq_cert = sum(1 for c in C if neq >= nreq.get(c, np.inf))
        # optimal: greedy cheapest-first
        remaining = B; opt_cert = 0; funded = []
        for c in sorted(feasible, key=lambda x: feasible[x]):
            if remaining >= feasible[c]:
                remaining -= feasible[c]; opt_cert += 1; funded.append(c)
        alloc_rows.append({"budget_country_days":B,"equal_certified":eq_cert,
                           "optimal_certified":opt_cert,"optimal_funded":"+".join(funded) if funded else "none"})
    adf = pd.DataFrame(alloc_rows); adf.to_csv(out/"e19_allocation.csv", index=False)
    print("\n== sample allocation: #countries with definitive certification ==")
    print(adf.to_string(index=False))
    json.dump({"note":"three-state certification; Germany undetermined at feasible n",
               "required_n_delta0.5":{c:(round(nreq[c],1) if np.isfinite(nreq[c]) else None) for c in C}},
              open(out/"e19_summary.json","w"), indent=1)

if __name__ == "__main__":
    main()
