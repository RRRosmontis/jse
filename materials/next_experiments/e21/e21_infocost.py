#!/usr/bin/env python3

from pathlib import Path
import numpy as np, pandas as pd

def main():
    out = Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    e = pd.read_csv(Path(__file__).parent.parent/"e20/perseed_errors.csv")
    piv = e.pivot_table(index=["backbone","training_mode","country","level","seed"],
                        columns="method", values="ae").reset_index()
    piv["voi_fixedR"] = piv["local"] - piv["fixedR"]
    # equal-country VoI per (backbone,training,level)
    eq = piv.groupby(["backbone","training_mode","level","seed"]).voi_fixedR.mean().reset_index()
    voi = eq.groupby(["backbone","training_mode","level"]).voi_fixedR.mean().reset_index()
    costs = np.round(np.arange(0, 1.01, 0.05), 2)
    rows = []
    for (bb,tm), g in voi.groupby(["backbone","training_mode"]):
        v = g.voi_fixedR.to_numpy()
        for c in costs:
            always_on = float(v.mean() - c)
            cond = float(np.maximum(0, v-c).mean())
            cov = float((v>c).mean())
            rows.append({"backbone":bb,"training":tm,"cost":c,
                         "net_always_on":round(always_on,4),"net_always_off":0.0,
                         "net_conditional":round(cond,4),"coverage":round(cov,3),
                         "always_on_negative":bool(always_on<0)})
    df = pd.DataFrame(rows); df.to_csv(out/"e21_cost_decision.csv", index=False)
    # break-even: cost at which always-on net = 0 (c = mean VoI), and max cost with any coverage
    be = []
    for (bb,tm), g in voi.groupby(["backbone","training_mode"]):
        v = g.voi_fixedR.to_numpy()
        be.append({"backbone":bb,"training":tm,"mean_voi":round(float(v.mean()),3),
                   "always_on_breakeven_cost":round(float(v.mean()),3),
                   "max_state_voi":round(float(v.max()),3),"min_state_voi":round(float(v.min()),3)})
    bdf = pd.DataFrame(be); bdf.to_csv(out/"e21_breakeven.csv", index=False)
    print("== break-even (固定残差 VoI, kg CO2/MWh) ==")
    print(bdf.to_string(index=False))
    print("\n== conditional policy: net benefit & coverage vs cost (MSGNet natural) ==")
    sub = df[(df.backbone=="msgnet")&(df.training=="natural")]
    print(sub[["cost","net_always_on","net_conditional","coverage","always_on_negative"]].to_string(index=False))

if __name__ == "__main__":
    main()
