#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

C = ["FRA","DEU","BEL"]
FUSION = ["固定残差","压力固定权重","动态调权"]
ORDER = ["natural","random10","random30","random50","block1","block3","block7","delay1","delay3","delay7"]
KIND = {"natural":"自然","random10":"随机缺失","random30":"随机缺失","random50":"随机缺失",
        "block1":"连续中断","block3":"连续中断","block7":"连续中断",
        "delay1":"额外延迟","delay3":"额外延迟","delay7":"额外延迟"}
INTENSITY = {"natural":0,"random10":10,"random30":30,"random50":50,"block1":1,"block3":3,"block7":7,"delay1":1,"delay3":3,"delay7":7}

def main():
    root = Path(__file__).resolve().parents[2]
    out = Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    d = pd.read_csv(root/"next_experiments/runs/e6_scenario_frontier_20261128/scenario_frontier.csv")
    # VoI per backbone/training/country/level/fusion-method
    fb = d[d.method=="完全本地回退"][["backbone","training_mode","country","level","mae"]].rename(columns={"mae":"mae_fb"})
    rows = []
    for m in FUSION:
        f = d[d.method==m][["backbone","training_mode","country","level","mae"]].rename(columns={"mae":"mae_fu"})
        j = fb.merge(f, on=["backbone","training_mode","country","level"])
        j["fusion"]=m; j["voi"]=j.mae_fb-j.mae_fu
        rows.append(j)
    v = pd.concat(rows)
    v["kind"]=v.level.map(KIND); v["intensity"]=v.level.map(INTENSITY)
    v.to_csv(out/"d2_voi_by_scenario.csv", index=False)
    # equal-country VoI per backbone/training/level/fusion
    eq = v.groupby(["backbone","training_mode","fusion","level","kind","intensity"]).voi.mean().reset_index()
    eq.to_csv(out/"d2_voi_equal_country.csv", index=False)
    # break-even summary: for each backbone/training/fusion, does VoI stay >0 across levels?
    summ = []
    for (bb,tm,fu), g in eq.groupby(["backbone","training_mode","fusion"]):
        pos = g[g.voi>0]
        summ.append({"backbone":bb,"training":tm,"fusion":fu,
                     "voi_natural":float(g[g.level=="natural"].voi.iloc[0]),
                     "voi_min":float(g.voi.min()),"voi_max":float(g.voi.max()),
                     "levels_voi_positive":int((g.voi>0).sum()),"n_levels":len(g),
                     "worst_level":str(g.loc[g.voi.idxmin(),"level"])})
    s = pd.DataFrame(summ); s.to_csv(out/"d2_voi_summary.csv", index=False)
    print("== VoI summary (equal-country, kg CO2/MWh) ==")
    print(s.round(3).to_string(index=False))
    print("\n== fixed-residual VoI by level (natural training) ==")
    nat = eq[(eq.training_mode=="natural")&(eq.fusion=="固定残差")]
    print(nat.pivot_table(index=["kind","intensity"],columns="backbone",values="voi").round(3).to_string())

if __name__ == "__main__":
    main()
