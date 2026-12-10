#!/usr/bin/env python3

from __future__ import annotations
import glob, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

C = ["FRA","DEU","BEL"]
ALPHA = {"msgnet":{"FRA":0.45,"DEU":0.45,"BEL":0.55},"timexer":{"FRA":1.0,"DEU":0.45,"BEL":0.1}}

def decompose(df, alpha, label):
    
    out = {"label": label}
    for c in C:
        q = df[df.country==c]
        eL, eC, eR, eLL = q.eL.to_numpy(), q.eC.to_numpy(), q.eR.to_numpy(), q.eLL.to_numpy()
        a = alpha[c]
        sL, sC = eL.std(ddof=1), eC.std(ddof=1)
        rho = np.corrcoef(eL, eC)[0,1]
        D = 2*a*(1-a)*sL*(sL - rho*sC)
        I = a*a*(sL**2 - sC**2)
        pred_gain = D + I
        mse_gain = eL.var(ddof=1) - eR.var(ddof=1)
        # identity check
        mse_R_formula = (1-a)**2*sL**2 + a**2*sC**2 + 2*a*(1-a)*rho*sL*sC
        out[c] = {"alpha":a,"sL":float(sL),"sC":float(sC),"rho":float(rho),
                  "D_diversification":float(D),"I_information":float(I),
                  "pred_gain":float(pred_gain),"actual_mse_gain":float(mse_gain),
                  "identity_err":float(abs(mse_R_formula - eR.var(ddof=1))),
                  "D_share":float(D/pred_gain) if abs(pred_gain)>1e-12 else np.nan,
                  "mae_gain":float(np.abs(eL).mean()-np.abs(eR).mean())}
    return out

def load_msgnet(root, *, per_seed=False):
    pred = pd.read_csv(root/"next_experiments/e2a/inputs/predictions_per_seed_frozen.csv", parse_dates=["target_date"])
    econ = pd.read_csv(root/"实验交接_20261120/核查资料/econ.csv"); econ["date"]=pd.to_datetime(econ.Timestamp,format="%Y/%m/%d")
    lab = econ[econ.ISO.isin(C)][["ISO","date","Value"]].rename(columns={"ISO":"country","date":"target_date","Value":"y"})
    l2s=[]
    for c in C:
        for s in [11,22,33]:
            f=pd.read_csv(root/f"next_experiments/e2a/inputs/final/msgnet__{c}__L2__s{s}/predictions.csv",parse_dates=["target_date"])
            f["country"]=c; f["seed"]=s; l2s.append(f[["country","target_date","seed","y_pred"]])
    d = pred.merge(pd.concat(l2s),on=["country","target_date","seed"]).merge(lab,on=["country","target_date"])
    d["a"]=d.country.map(ALPHA["msgnet"]); d["RLL"]=d.pred_L+d.a*(d.y_pred-d.pred_L)
    for k,col in [("eL","pred_L"),("eC","pred_C"),("eR","pred_R"),("eLL","RLL")]:
        d[k]=d[col]-d.y
    if per_seed:
        return d
    return d.groupby(["country","target_date"])[["eL","eC","eR","eLL"]].mean().reset_index()

def load_timexer(root, *, per_seed=False):
    econ = pd.read_csv(root/"实验交接_20261120/核查资料/econ.csv"); econ["date"]=pd.to_datetime(econ.Timestamp,format="%Y/%m/%d")
    lab = econ[econ.ISO.isin(C)][["ISO","date","Value"]].rename(columns={"ISO":"country","date":"target_date","Value":"y"})
    with tarfile.open(root/"next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz") as a:
        fr = pd.concat([pd.read_csv(io.BytesIO(a.extractfile(f"tasks/external__timexer__{c}__natural/method_predictions/natural.csv").read()),parse_dates=["target_date"]) for c in C])
    fr = fr[["country","seed","target_date","pred__local_alpha0","pred__direct_C","pred__fixed_R_02"]].rename(columns={"pred__local_alpha0":"L","pred__direct_C":"Cc","pred__fixed_R_02":"R"})
    ps=[pd.read_csv(f,parse_dates=["target_date"]) for f in sorted(glob.glob(str(root/"next_experiments/e1/inputs/l2_timexer_final/*/predictions_2024.csv")))]
    d = fr.merge(pd.concat(ps)[["country","seed","target_date","y_pred"]].rename(columns={"y_pred":"L2"}),on=["country","seed","target_date"]).merge(lab,on=["country","target_date"])
    d["a"]=d.country.map(ALPHA["timexer"]); d["RLL"]=d.L+d.a*(d.L2-d.L)
    for k,col in [("eL","L"),("eC","Cc"),("eR","R"),("eLL","RLL")]:
        d[k]=d[col]-d.y
    if per_seed:
        return d
    return d.groupby(["country","target_date"])[["eL","eC","eR","eLL"]].mean().reset_index()

def main():
    root = Path(__file__).resolve().parents[2]
    out = Path(__file__).parent/"results"; out.mkdir(exist_ok=True)
    results = {}
    for name, loader in [("msgnet",load_msgnet),("timexer",load_timexer)]:
        df = loader(root)
        r = decompose(df, ALPHA[name], name)
        # R_LL vs L: same decomposition with L2 in the C role (local-only ensemble)
        df2 = df.copy(); df2["eC"]=df["eLL"]; df2["eR"]=df["eLL"]
        rll = decompose(df2, ALPHA[name], name+"_LL")
        r["_RLL_decomposition"] = rll
        results[name] = r
        print(f"\n== {name} (R vs L) ==")
        for c in C:
            v = r[c]
            print(f"  {c}: rho={v['rho']:.3f}  D={v['D_diversification']:.3f}  I={v['I_information']:.3f}  "
                  f"pred={v['pred_gain']:.3f} actual={v['actual_mse_gain']:.3f}  D_share={v['D_share']:.2f}  identity_err={v['identity_err']:.2e}")
        print(f"  -- R_LL (local-only ensemble) vs L --")
        for c in C:
            v = rll[c]
            print(f"  {c}: rho={v['rho']:.3f}  D={v['D_diversification']:.3f}  I={v['I_information']:.3f}  D_share={v['D_share']:.2f}")
    (out/"d1_decomposition.json").write_text(json.dumps(results,indent=1)+"\n")
    # flat csv
    rows=[]
    for name,r in results.items():
        for c in C:
            rows.append({"backbone":name,"country":c, **{k:v for k,v in r[c].items()}})
    pd.DataFrame(rows).to_csv(out/"d1_decomposition.csv",index=False)
    print("\nsaved", out)

if __name__ == "__main__":
    main()
