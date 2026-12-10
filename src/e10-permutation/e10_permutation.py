#!/usr/bin/env python3

from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from daily_forecast_common import load_phase, model_spec, predict_raw
from msgnet_adapter import DailyMSGNet, verify_author_source
from l2_train import NATIVE

C=["FRA","DEU","BEL"]
def main():
    econ=pd.read_csv("data/econ.csv")
    econ["date"]=pd.to_datetime(econ.Timestamp,format="%Y/%m/%d")
    source=verify_author_source()
    rows=[]
    for c in C:
        cfg={"country":c,"seed":11,"stage":"final","data_directory":"data/windows_final","quality":"all",
             "batch_size":32,"max_epochs":5,"early_stopping_patience":999,"learning_rate":0.001,
             "weight_decay":1e-4,"gradient_clip_norm":1.0,"development_max_samples":None,
             "native_model":NATIVE["msgnet"],"adapter":{"version":"msgnet_l2_final_v1"}}
        batch=load_phase(cfg,"C","development")
        spec=model_spec(cfg,"C",batch,source)
        names=[str(n) for n in batch["feature_names"]]; n=len(names)
        cross=[j for j,m in enumerate(names) if m.startswith(("neighbor_ci_","flow_"))]
        seq0=batch["sequence"].copy()
        y=econ[econ.ISO==c].set_index("date").Value.reindex(pd.to_datetime(batch["target_dates"])).to_numpy(float)
        for s in [11,22,33]:
            state=torch.load(f"runs/l2f_msgnet_C_{c}_s{s}/model_state.pt",map_location="cpu",weights_only=True)
            model=DailyMSGNet(spec); model.load_state_dict(state); model.eval()
            base=predict_raw(model,batch,spec,32)
            base_mae=float(np.abs(base-y).mean())
            for ps in range(5):
                rng=np.random.default_rng(20261129+ps)
                perm_day=rng.random((len(seq0),28)).argsort(axis=1)
                seq=seq0.copy()
                for j in cross:
                    seq[:,:,j]=np.take_along_axis(seq0[:,:,j],perm_day,axis=1)
                    seq[:,:,n-1+j]=np.take_along_axis(seq0[:,:,n-1+j],perm_day,axis=1)
                batch["sequence"]=seq
                pred=predict_raw(model,batch,spec,32)
                batch["sequence"]=seq0
                rows.append({"country":c,"seed":s,"perm_seed":ps,"base_mae":base_mae,
                             "perm_mae":float(np.abs(pred-y).mean()),
                             "delta_mae":float(np.abs(pred-y).mean()-base_mae)})
            print(c,s,base_mae,flush=True)
    frame=pd.DataFrame(rows); frame.to_csv("e10_permutation_2024.csv",index=False)
    print(frame.groupby(["country","seed"]).agg(base=("base_mae","first"),delta=("delta_mae","mean")).round(3))

if __name__=="__main__": main()
