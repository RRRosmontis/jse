
from run_experiments import *

def bucket(f):
 return np.where(f.q_cross_feed_age_days>2,'stale',np.where(f.q_cross_missing>=.2,'high_missing','low_missing'))

def best_alpha(a,b,y):
 grid=np.array([0.,.25,.5,.75,1.])
 loss=np.array([np.mean(np.abs(a+w*(b-a)-y)) for w in grid])
 return float(grid[np.argmin(loss)])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--base',required=True);args=ap.parse_args()
 base=Path(args.base).resolve();out=base/'reliability_gate';out.mkdir(exist_ok=False)
 cfg=json.loads((base/'protocol.json').read_text(encoding='utf-8'))
 dump(out/'amendment.json',dict(date='2026-11-07',development_results_seen=True,calibration_year=2022,
  alpha_grid=[0,.25,.5,.75,1],gate_bins=['age>2','otherwise missing_fraction>=0.2','otherwise low_missing'],minimum_bin_size=40,
  rationale='Check explicit reliability-conditioned local/cross fusion against static blending; no new fitting on2023 labels, no2024 scores.'))
 df=pd.read_csv(ROOT/'核查资料/econ.csv');df['date']=pd.to_datetime(df.Timestamp,format='%Y/%m/%d');df=df[df.date<'2024-01-01']
 y=df.pivot(index='date',columns='ISO',values='Value').asfreq('D')
 flows=pd.read_csv(base/'daily_incoming_flow_mwh.csv',index_col=0,parse_dates=True)
 pred=pd.read_csv(base/'predictions_2023.csv',parse_dates=['origin_date','target_date','cutoff_date'])
 val_dates=pd.date_range('2022-01-01','2022-12-27');add=[];calibration=[]
 for c in COUNTRIES:
  fv={s:features(y,flows,c,val_dates,s,cfg['validation_seed']) for s in cfg['scenarios']}
  for h in [1,2,3]:
   pa=[];pb=[];truth=[];bins=[]
   for s,f in fv.items():
    pp=[]
    for name in ['A_local','B_cross']:
     model=lgb.Booster(model_str=(base/'models'/f'{c}_h{h}_{name}.txt').read_text(encoding='utf-8'))
     pp.append(model.predict(f[columns(f,name)],num_threads=2))
    pa.extend(pp[0]);pb.extend(pp[1]);truth.extend(y[c].reindex(val_dates+pd.Timedelta(days=h-1)));bins.extend(bucket(f))
   pa,pb,truth,bins=map(np.array,[pa,pb,truth,bins])
   static=best_alpha(pa,pb,truth);alphas={}
   for label in ['stale','high_missing','low_missing']:
    use=bins==label
    alphas[label]=best_alpha(pa[use],pb[use],truth[use]) if use.sum()>=40 else static
    calibration.append(dict(country=c,horizon=h,bin=label,n=int(use.sum()),alpha=alphas[label],static_alpha=static))
   selected=pred[(pred.country==c)&(pred.horizon==h)]
   for (s,seed),g in selected.groupby(['scenario','stress_seed']):
    a=g[g.model=='A_local'].sort_values('origin_date').copy();b=g[g.model=='B_cross'].sort_values('origin_date')
    assert a.origin_date.tolist()==b.origin_date.tolist()
    f=features(y,flows,c,pd.DatetimeIndex(a.origin_date),s,int(seed))
    weights=np.array([alphas[v] for v in bucket(f)])
    for name,w in [('E_reliability_gate',weights),('F_static_blend',static)]:
     rows=a.copy();rows['model']=name;rows['prediction']=a.prediction.to_numpy()+w*(b.prediction.to_numpy()-a.prediction.to_numpy())
     rows['abs_error']=(rows.prediction-rows.reference).abs();add.extend(rows.to_dict('records'))
 result=pd.concat([pred,pd.DataFrame(add)],ignore_index=True)
 result.to_csv(out/'predictions_2023_with_gate.csv',index=False,encoding='utf-8-sig')
 csvout(out/'gate_validation_weights.csv',calibration);csvout(out/'forecast_metrics.csv',metric_table(result))
 # Dedicated paired intervals: country-synchronized14-day blocks, E-B and E-static.
 intervals=[];rng=np.random.default_rng(20261105)
 for (s,seed),g in result[result.horizon==1].groupby(['scenario','stress_seed']):
  wide=g.pivot(index=['origin_date','country'],columns='model',values='abs_error')
  for ref in ['B_cross','F_static_blend','A_local']:
   delta=(wide.E_reliability_gate-wide[ref]).unstack('country').mean(axis=1).to_numpy();n=len(delta)
   starts=rng.integers(0,n,(2000,math.ceil(n/14)));idx=((starts[:,:,None]+np.arange(14))%n).reshape(2000,-1)[:,:n]
   lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
   intervals.append(dict(scenario=s,stress_seed=seed,comparison='E_reliability_gate minus '+ref,mean_mae_difference=float(delta.mean()),ci95_low=float(lo),ci95_high=float(hi)))
 csvout(out/'paired_block_intervals.csv',intervals)
 dc=dict(cfg);dc['decision']=dict(cfg['decision'],evaluated_models=['E_reliability_gate','F_static_blend'])
 decision(result,y,out,dc)
 dump(out/'verification.json',dict(calibrated_only_2022=True,holdout_2024_scored=False,target_flags_not_features=True,decision_constraints_asserted=True,development_amendment=True))
 print('Reliability fusion completed:',out)

if __name__=='__main__':main()
