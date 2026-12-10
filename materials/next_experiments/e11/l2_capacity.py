#!/usr/bin/env python3

from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from daily_forecast_common import load_phase, model_spec, predict_raw, reseed
from timexer_adapter import DailyTimeXer, verify_author_source
from l2_train import NATIVE, mask_cross

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--country",required=True,choices=["FRA","DEU","BEL"])
    ap.add_argument("--seed",type=int,default=11)
    ap.add_argument("--d-model",type=int,required=True,choices=[32,64,128])
    ap.add_argument("--mask",action="store_true")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    native=dict(NATIVE["timexer"]); native["d_model"]=args.d_model; native["d_ff"]=2*args.d_model
    config={"country":args.country,"seed":args.seed,"stage":"dev","data_directory":"data/windows_28d_v1",
            "quality":"all","batch_size":32,"max_epochs":80,"early_stopping_patience":10,
            "learning_rate":3e-4,"weight_decay":1e-4,"gradient_clip_norm":1.0,
            "development_max_samples":None,"native_model":native,
            "adapter":{"version":"timexer_capacity_v1"}}
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    reseed(args.seed)
    source=verify_author_source()
    train=load_phase(config,"C","train"); valid=load_phase(config,"C","validation"); dev=load_phase(config,"C","development")
    if args.mask:
        mask_cross(train); mask_cross(valid); mask_cross(dev)
    spec=model_spec(config,"C",train,source)
    model=DailyTimeXer(spec).to(device)
    ds=TensorDataset(torch.from_numpy(train["sequence"]),torch.from_numpy(train["known_target_calendar"]),torch.from_numpy(train["y_scaled"]))
    loader=DataLoader(ds,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(args.seed),num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    best,bad,be=float("inf"),0,None
    for epoch in range(1,81):
        model.train(); run=0.; seen=0
        for x,cal,y in loader:
            x,cal,y=x.to(device),cal.to(device),y.to(device)
            opt.zero_grad(set_to_none=True); loss=torch.nn.functional.l1_loss(model(x,cal),y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            run+=float(loss)*len(y); seen+=len(y)
        vp=predict_raw(model,valid,spec,32); vm=float(np.abs(vp-valid["y_raw"]).mean())
        if vm<best: best,bad,be=vm,0,epoch; torch.save(model.state_dict(),args.out/"best_state.pt")
        else: bad+=1
        if bad>=10: break
    model.load_state_dict(torch.load(args.out/"best_state.pt",map_location="cpu",weights_only=True)); model.to(device)
    rows=[]
    for phase,batch in [("validation",valid),("development",dev)]:
        p=predict_raw(model,batch,spec,32)
        rows.append(pd.DataFrame({"country":args.country,"seed":args.seed,"d_model":args.d_model,"masked":bool(args.mask),
                                  "split":phase,"target_date":pd.to_datetime(batch["target_dates"]),"y_true":batch["y_raw"],"y_pred":p}))
    pd.concat(rows).to_csv(args.out/"predictions.csv",index=False)
    summ={"country":args.country,"seed":args.seed,"d_model":args.d_model,"masked":bool(args.mask),
          "best_epoch":be,"best_validation_mae":best,"parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    (args.out/"summary.json").write_text(json.dumps(summ,ensure_ascii=False)+"\n",encoding="utf-8")
    print(summ,flush=True)

if __name__=="__main__": main()
