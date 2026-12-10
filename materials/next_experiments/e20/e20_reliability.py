#!/usr/bin/env python3

from pathlib import Path
import numpy as np, pandas as pd

FUSION = {"fixedR":"固定残差","pressfix":"压力固定权重","mono":"动态调权"}
ORDER = ["natural","random10","random30","random50","block1","block3","block7","delay1","delay3","delay7"]
KIND = {"natural":"正常","random10":"随机缺失","random30":"随机缺失","random50":"随机缺失",
        "block1":"连续中断","block3":"连续中断","block7":"连续中断",
        "delay1":"信息过期","delay3":"信息过期","delay7":"信息过期"}

def main():
    out = Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    e = pd.read_csv(Path(__file__).parent/"perseed_errors.csv")
    # paired VoI per (backbone,training,country,level,seed): local - fusion
    piv = e.pivot_table(index=["backbone","training_mode","country","level","seed"],
                        columns="method", values="ae").reset_index()
    rows = []
    for fk, fl in FUSION.items():
        piv["voi_"+fk] = piv["local"] - piv[fk]
    long = piv.melt(id_vars=["backbone","training_mode","country","level","seed"],
                    value_vars=["voi_fixedR","voi_pressfix","voi_mono"],
                    var_name="fusion", value_name="voi")
    long["fusion"] = long.fusion.str.replace("voi_","")
    long["kind"] = long.level.map(KIND)
    # per (backbone,training,fusion,level): mean VoI + 95% CI across seeds (equal-country: avg country first)
    eq = long.groupby(["backbone","training_mode","fusion","level","kind","seed"]).voi.mean().reset_index()
    g = eq.groupby(["backbone","training_mode","fusion","level","kind"]).voi
    summ = g.agg(["mean","std","count"]).reset_index()
    summ["lo"] = summ["mean"] - 1.96*summ["std"]/np.sqrt(summ["count"])
    summ["hi"] = summ["mean"] + 1.96*summ["std"]/np.sqrt(summ["count"])
    def cls(r):
        if r.lo > 0: return "融合可靠有益"
        if r.hi < 0: return "融合有害→回退"
        return "边缘(区间跨零)"
    summ["state_class"] = summ.apply(cls, axis=1)
    summ["level"] = pd.Categorical(summ["level"], ORDER, ordered=True)
    summ = summ.sort_values(["backbone","training_mode","fusion","level"])
    summ.to_csv(out/"e20_reliability_states.csv", index=False)

    # fail-safe policy: per state pick best fusion if its VoI CI lower>0 else local fallback
    # evaluate expected MAE of policies (equal-country, per level)
    mae = e.groupby(["backbone","training_mode","country","level","seed","method"]).ae.mean().reset_index()
    eqm = mae.groupby(["backbone","training_mode","level","seed","method"]).ae.mean().reset_index()
    pol = eqm.pivot_table(index=["backbone","training_mode","level","seed"], columns="method", values="ae").reset_index()
    # safe policy: use fixedR where its VoI CI lower>0 else local
    safe_cls = summ[summ.fusion=="fixedR"][["backbone","training_mode","level","state_class","lo"]]
    pol = pol.merge(safe_cls, on=["backbone","training_mode","level"], how="left")
    pol["mae_safe"] = np.where(pol["lo"]>0, pol["fixedR"], pol["local"])
    psum = pol.groupby(["backbone","training_mode"])[["local","fixedR","pressfix","mono","mae_safe"]].mean().reset_index()
    psum.to_csv(out/"e20_policy_comparison.csv", index=False)
    print("== reliability state classes (固定残差) ==")
    fr = summ[summ.fusion=="fixedR"][["backbone","training_mode","level","kind","mean","lo","hi","state_class"]]
    print(fr.round(3).to_string(index=False))
    print("\n== policy comparison (equal-country MAE, kg CO2/MWh) ==")
    print(psum.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
