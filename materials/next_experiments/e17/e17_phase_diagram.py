#!/usr/bin/env python3

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

def ridge(A, b, lam=1.0):
    A1 = np.column_stack([np.ones(len(A)), A])
    return np.linalg.solve(A1.T@A1 + lam*np.eye(A1.shape[1]), A1.T@b)

def run_cell(g1, f, a=0.6, rho=0.85, g2=1.0, T=4000, ntr=2800, seed=7):
    
    rng = np.random.default_rng(seed)
    e = rng.normal(scale=0.5, size=T); u = rng.normal(scale=0.3, size=T); v = rng.normal(scale=0.3, size=T)
    z = np.zeros(T); y = np.zeros(T); x = np.zeros(T)
    for t in range(1, T):
        z[t] = rho*z[t-1] + e[t]
        y[t] = a*y[t-1] + g1*z[t] + u[t]
        x[t] = g2*z[t] + v[t]
    tgt = (1-f)*y + f*x
    LAGS = [1,2,3,7]
    idx = np.arange(8, T)
    Yl = np.column_stack([tgt[idx-k] for k in LAGS])
    Xn = np.column_stack([x[idx-k] for k in LAGS])
    Yl2 = np.column_stack([tgt[idx-k] for k in LAGS] + [tgt[idx-k] for k in [4,5,6,8]])
    yy = tgt[idx]
    def mae(A):
        beta = ridge(A[:ntr], yy[:ntr])
        return float(np.abs(np.column_stack([np.ones(len(A)-ntr), A[ntr:]])@beta - yy[ntr:]).mean())
    mL, mC, mL2 = mae(Yl), mae(np.column_stack([Yl, Xn])), mae(Yl2)
    return {"g1": g1, "f": f, "mae_L": mL, "mae_C": mC, "mae_L2": mL2,
            "apparent_gain": mL-mC, "net_cross": mC-mL2, "local_replication": mL-mL2}

def main():
    out = Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    rows = [run_cell(g1, f) for g1 in [0.0, 0.3, 0.6, 1.0] for f in [0.05, 0.15, 0.30, 0.50]]
    df = pd.DataFrame(rows)
    df.to_csv(out/"e17_phase_grid.csv", index=False)
    # country positions (2024): exposure X1 mean, redundancy = max neighbor-local corr (E9)
    pos = pd.DataFrame([
        {"country":"FRA","X1":0.0225,"redundancy":0.646},
        {"country":"DEU","X1":0.1648,"redundancy":0.837},
        {"country":"BEL","X1":0.2981,"redundancy":0.774}])
    pos.to_csv(out/"e17_country_positions.csv", index=False)
    # phase summary
    summ = []
    for g1 in [0.0,0.3,0.6,1.0]:
        for f in [0.05,0.15,0.30,0.50]:
            r = df[(df.g1==g1)&(df.f==f)].iloc[0]
            region = ("true_increment" if r.net_cross < -0.02 else
                      "illusion" if r.apparent_gain > 0.02 else "no_signal")
            summ.append({"g1":g1,"f":f,"region":region,"apparent_gain":round(r.apparent_gain,3),"net_cross":round(r.net_cross,3)})
    pd.DataFrame(summ).to_csv(out/"e17_regions.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(pd.DataFrame(summ).to_string(index=False))

if __name__ == "__main__":
    main()
