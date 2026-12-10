
from pathlib import Path
import sys, os
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime_packages'))
ROOT=HERE.parent.parent
import argparse, hashlib, json, csv, math, traceback, subprocess
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import linprog
from xml_data import read_xml,hourly

ISO={'AT':'AUT','BE':'BEL','CH':'CHE','CZ':'CZE','DE':'DEU','DK':'DNK','ES':'ESP','FR':'FRA','IT':'ITA','NL':'NLD','NO':'NOR','PL':'POL','SE':'SWE'}
COUNTRIES=['FRA','DEU','BEL']
MODELS=['A_local','B_cross','C_local_quality','D_cross_quality','B_clean_train','D_flag_half']

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def csvout(p,x):pd.DataFrame(x).to_csv(p,index=False,encoding='utf-8-sig')

def protocol():
 cfg=json.loads((HERE/'source_areas.json').read_text(encoding='utf-8'))
 neighbors={ISO[t]:[ISO[b if a==t else a] for a,b in [p.split('-') for p in cfg['pairs']] if t in [a,b]] for t in ['FR','DE','BE']}
 return dict(version='development-v1',frozen_before_learning_results='2026-11-07',countries=COUNTRIES,neighbors=neighbors,
  train_origin=['2019-02-01','2021-12-27'],validation_origin=['2022-01-01','2022-12-27'],development_origin=['2023-01-01','2023-12-29'],
  horizons=[1,2,3],source_cutoff_days_before_first_target=2,model_family='LightGBM native regressor',
  feature_lags_from_cutoff=[0,1,5,7,14],rolling_days=[7,28],seed=20261107,
  scenarios=['clean','random30','block7','delay7'],development_seeds=[11,22,33],train_seed=101,validation_seed=202,
  perturbation='Neighbor daily CI feeds and incoming directional-flow feeds only; same raw masks across horizons/models. random30=30% independent source-days removed; block7=7-day outage every28days with source-specific phase; delay7=all cross feeds7days stale.',
  augmentation='A/B/C/D/flag-half share clean+3 stressed copies with weight1/4 per copy; B_clean_train is explicit augmentation ablation.',
  quality_features='Observed input missing fractions, finite-source counts, and assumed known cross-feed age. No target FLAG predictor. N/F only training sensitivity/after-score stratification.',
  parameters=dict(objective='regression',metric='l1',learning_rate=.03,num_leaves=15,min_data_in_leaf=30,feature_fraction=1.,bagging_fraction=1.,verbosity=-1,num_threads=2,deterministic=True,force_col_wise=True,seed=20261107),
  max_rounds=400,early_stopping=30,parameter_candidates=1,
  bootstrap=dict(replicates=2000,block_days=14,seed=20261105,method='synchronized circular moving blocks across countries, paired MAE difference'),
  decision=dict(arrival_mwh=1.,deadline_days=3,capacity_mwh=1.5,scenario_parameters_not_enterprise_data=True,known_future_arrivals=False,execute='current day only; replan tomorrow',evaluated_models=['latest','A_local','B_cross','C_local_quality','D_cross_quality']),
  scope='Three previously fixed candidate countries; development results, not final paper evidence. Partial network features, official consumption-CI labels; no national label reconstruction.',
  limitations=['Daily label timezone is not independently certified; UTC physical-flow days aligned to date labels is an explicit development assumption.',
   'Final-vintage historical data with assumed2-day/9-day lag, not an as-published backtest.',
   'Incoming features cover declared28-country graph only, omit e.g.GB/LU outside graph; not full national imports.',
   'Local model currently historicalCI+calendar; no local energy-mix or load covariates yet.',
   'Synthetic reliability tests do not establish real missing-data performance or that N flags are error-free.',
   '2024 final holdout remains unused for model prediction/evaluation. Novelty is not established by these experiments.'])

def prepare(out,cfg):
 src=ROOT/'核查资料/econ.csv';before=sha(src)
 assert before=='6f62a712f0eddcffc587a63c5a28ffd27b26e73f9c51da4de7a3696efe600923'
 df=pd.read_csv(src);df['date']=pd.to_datetime(df['Timestamp'],format='%Y/%m/%d')
 # The complete source is identity-checked, but experimental targets/features stop at2023.
 df=df[df.date<'2024-01-01'].copy()
 y=df.pivot(index='date',columns='ISO',values='Value').asfreq('D')
 flags=df.pivot(index='date',columns='ISO',values='FLAG').reindex(y.index)
 neighbors=sorted({n for ns in cfg['neighbors'].values() for n in ns})
 assert y[COUNTRIES+neighbors].loc['2018-12-01':'2023-12-31'].notna().all().all()
 if cfg.get('prepared_from'):
  cached=Path(cfg['prepared_from'])
  manifest=json.loads((cached/'source_manifest.json').read_text(encoding='utf-8'))
  assert manifest['econ_sha256']==before
  assert all(sha(Path(r['file']))==r['sha256'] for r in manifest['flow_files'])
  flows=pd.read_csv(cached/'daily_incoming_flow_mwh.csv',index_col=0,parse_dates=True)
  for name in ['daily_incoming_flow_mwh.csv','source_manifest.json','flow_coverage.csv']:(out/name).write_bytes((cached/name).read_bytes())
  print('Reused daily-flow derivation after verifying all raw hashes.',flush=True)
  return y,flags,flows,before
 basecfg=json.loads((HERE/'source_areas.json').read_text(encoding='utf-8'))
 flow={};manifest=[];audit=[]
 for dst in ['FR','DE','BE']:
  for source in cfg['neighbors'][ISO[dst]]:
   a=next(k for k,v in ISO.items() if v==source)
   values={}
   for year in range(2019,2024):
    folder='full/flow' if year<=2021 else 'innovation_flow'
    p=ROOT/'CFCG复现/原始数据'/folder/f'{a}_{dst}_{year}01010000_{year+1}01010000.xml'
    h=sha(p);manifest.append(dict(file=str(p),sha256=h))
    with p.open('rb') as f:ack=b'Acknowledgement_MarketDocument' in f.read(1500)
    if ack:
     audit.append(dict(direction=a+'_'+dst,year=year,status='ack_retained_missing',complete_hours=0));continue
    for role,code,native,meta in read_xml(p):
     assert meta['out_Domain.mRID']==basecfg['country_eic'][a] and meta['in_Domain.mRID']==basecfg['country_eic'][dst]
     for t,v in hourly(native).items():
      t=pd.Timestamp(t).tz_convert('UTC').tz_localize(None)
      if not pd.Timestamp(f'{year}-01-01')<=t<pd.Timestamp(f'{year+1}-01-01'):continue
      if t in values:assert values[t]==v,'Resolve conflicting hourly flow before experiment.'
      values[t]=v
    audit.append(dict(direction=a+'_'+dst,year=year,status='parsed',complete_hours=sum(t.year==year for t in values)))
   hours=pd.Series(values,dtype=float).reindex(pd.date_range('2019-01-01','2023-12-31 23:00',freq='h'))
   daily=hours.resample('D').sum(min_count=24)
   flow[f'{source}__{ISO[dst]}']=daily
   print('Daily flow prepared:',a,'->',dst,'complete days',int(daily.notna().sum()),flush=True)
 flows=pd.DataFrame(flow)
 flows.to_csv(out/'daily_incoming_flow_mwh.csv',encoding='utf-8-sig',index_label='date_utc')
 dump(out/'source_manifest.json',dict(econ=str(src),econ_sha256=before,flow_files=manifest))
 csvout(out/'flow_coverage.csv',audit)
 return y,flags,flows,before

def corrupt(frame,scenario,seed):
 x=frame.copy();rng=np.random.default_rng(seed)
 if scenario=='random30':x=x.mask(rng.random(x.shape)<.3)
 elif scenario=='block7':
  for c in x:
   phase=int(rng.integers(0,28));x.loc[(np.arange(len(x))+phase)%28<7,c]=np.nan
 elif scenario=='delay7':x=x.shift(7)
 return x

def features(y,flows,c,origins,scenario,seed):
 cut=origins-pd.Timedelta(days=2);f=pd.DataFrame(index=origins)
 for lag in [0,1,5,7,14]:f[f'local_lag{lag}']=y[c].reindex(cut-pd.Timedelta(days=lag)).to_numpy()
 for win in [7,28]:
  for name,v in [('mean',y[c].rolling(win,min_periods=win).mean()),('std',y[c].rolling(win,min_periods=win).std())]:f[f'local_{name}{win}']=v.reindex(cut).to_numpy()
 f['dow']=origins.dayofweek;f['month']=origins.month
 f['annual_sin']=np.sin(2*np.pi*origins.dayofyear/365.25);f['annual_cos']=np.cos(2*np.pi*origins.dayofyear/365.25)
 ns=protocol()['neighbors'][c]
 # Feeds corrupted once per seed/scenario before lagging; no prediction-row mask shortcuts.
 cross_y=corrupt(y[ns],scenario,seed)
 cols=[n+'__'+c for n in ns]
 cross_f=corrupt(flows[cols],scenario,seed+10000)
 for n in ns:
  for lag in [0,1,5,7]:f[f'neighbor_{n}_lag{lag}']=cross_y[n].reindex(cut-pd.Timedelta(days=lag)).to_numpy()
 for n in ns:
  for lag in [0,5]:f[f'flow_{n}_lag{lag}']=cross_f[n+'__'+c].reindex(cut-pd.Timedelta(days=lag)).to_numpy()
 fv=cross_f.reindex(cut).to_numpy();cv=cross_y.reindex(cut).to_numpy()
 valid=np.isfinite(fv).all(axis=1)&np.isfinite(cv).all(axis=1)&(np.nan_to_num(fv).sum(axis=1)>0)
 weighted=np.full(len(f),np.nan);weighted[valid]=(fv[valid]*cv[valid]).sum(axis=1)/fv[valid].sum(axis=1)
 f['import_weighted_neighbor_ci']=weighted
 local=[x for x in f if x.startswith('local_')]
 cross=[x for x in f if x.startswith(('neighbor_','flow_')) or x=='import_weighted_neighbor_ci']
 f['q_local_missing']=f[local].isna().mean(axis=1)
 f['q_cross_missing']=f[cross].isna().mean(axis=1)
 f['q_flow_sources_observed']=np.isfinite(fv).sum(axis=1)
 f['q_cross_feed_age_days']=9 if scenario=='delay7' else 2
 return f

def columns(f,model):
 names=list(f)
 if model.startswith(('A_','C_')):names=[x for x in names if x.startswith(('local_','annual_')) or x in ['dow','month','q_local_missing']]
 if model in ['A_local','B_cross','B_clean_train']:names=[x for x in names if not x.startswith('q_')]
 return names

def metric_table(pred):
 records=[]
 for key,g in pred.groupby(['scenario','stress_seed','country','horizon','model']):
  e=g.prediction-g.reference
  records.append(dict(zip(['scenario','stress_seed','country','horizon','model'],key),n=len(g),MAE=float(e.abs().mean()),RMSE=float(np.sqrt((e*e).mean()))))
 return records

def bootstrap(pred,cfg):
 rec=[];rng=np.random.default_rng(cfg['bootstrap']['seed'])
 for (scenario,seed),g in pred[pred.horizon==1].groupby(['scenario','stress_seed']):
  wide=g.pivot(index=['origin_date','country'],columns='model',values='abs_error')
  for a,b in [('D_cross_quality','B_cross'),('B_cross','A_local'),('B_cross','B_clean_train'),('D_flag_half','D_cross_quality')]:
   delta=(wide[a]-wide[b]).unstack('country').mean(axis=1).to_numpy();n=len(delta)
   starts=rng.integers(0,n,size=(2000,math.ceil(n/14)))
   idx=((starts[:,:,None]+np.arange(14))%n).reshape(2000,-1)[:,:n]
   interval=np.quantile(delta[idx].mean(axis=1),[.025,.975])
   rec.append(dict(scenario=scenario,stress_seed=seed,comparison=a+' minus '+b,n_dates=n,mean_mae_difference=float(delta.mean()),ci95_low=float(interval[0]),ci95_high=float(interval[1])))
 return rec

def schedule(costs,truth,capacity,oracle=False):
 
 days=len(truth);remaining={};records=[];total_jobs=days-2
 for t in range(days):
  if t<total_jobs:remaining[t]=1.
  jobs=sorted(j for j,v in remaining.items() if v>1e-9)
  slots=[(j,d) for j in jobs for d in range(t,min(j+3,days))]
  assert slots or not jobs
  if not jobs:
   records.append(dict(day=t,energy_mwh=0.,emissions_kg=0.,overdue_mwh=0.,capacity_violation=0.));continue
  eq=np.zeros((len(jobs),len(slots)));ub=np.zeros((min(3,days-t),len(slots)))
  for k,(j,d) in enumerate(slots):eq[jobs.index(j),k]=1;ub[d-t,k]=1
  weights=[float(truth[d] if oracle else costs[t,d-t])+1e-8*(d-t) for j,d in slots]
  sol=linprog(weights,A_ub=ub,b_ub=np.full(len(ub),capacity),A_eq=eq,b_eq=[remaining[j] for j in jobs],bounds=(0,None),method='highs')
  if not sol.success:raise RuntimeError('Infeasible rolling task allocation: '+sol.message)
  executed=0.
  for (j,d),v in zip(slots,sol.x):
   if d==t:remaining[j]-=float(v);executed+=float(v)
  overdue=sum(v for j,v in remaining.items() if j+2<=t and v>1e-8)
  assert overdue<1e-7 and executed<=capacity+1e-7
  records.append(dict(day=t,energy_mwh=executed,emissions_kg=executed*truth[t],overdue_mwh=overdue,capacity_violation=max(0.,executed-capacity)))
 assert sum(remaining.values())<1e-7
 assert abs(sum(x['energy_mwh'] for x in records)-total_jobs)<1e-7
 return records

def decision(pred,y,out,cfg):
 results=[];details=[]
 for c in COUNTRIES:
  idx=pd.date_range('2023-01-01','2023-12-29');truth=y[c].reindex(idx).to_numpy()
  oracle=schedule(None,truth,1.5,oracle=True);oracle_em=sum(x['emissions_kg'] for x in oracle)
  fixed=float(truth[:-2].sum());base=dict(country=c,total_energy_mwh=len(idx)-2,reference='final-vintage averageCI; scenario allocation, not marginal system emissions')
  results.extend([dict(base,scenario='all',stress_seed=0,model='fixed_immediate',emissions_kg=fixed,vs_fixed_percent=0.,vs_rolling_oracle_kg=fixed-oracle_em),dict(base,scenario='all',stress_seed=0,model='rolling_true_future',emissions_kg=oracle_em,vs_fixed_percent=100*(fixed-oracle_em)/fixed,vs_rolling_oracle_kg=0.)])
  for (scenario,seed,model),g in pred[(pred.country==c)&pred.model.isin(cfg['decision']['evaluated_models'])].groupby(['scenario','stress_seed','model']):
   # Decision prototype: one common stress seed per condition; forecasting retains3 seeds.
   if seed not in [0,11]:continue
   costs=g.pivot(index='origin_date',columns='horizon',values='prediction').reindex(idx).to_numpy()
   assert costs.shape==(len(idx),3) and np.isfinite(costs).all()
   rows=schedule(costs,truth,1.5)
   emission=sum(x['emissions_kg'] for x in rows)
   results.append(dict(base,scenario=scenario,stress_seed=seed,model=model,emissions_kg=emission,vs_fixed_percent=100*(fixed-emission)/fixed,vs_rolling_oracle_kg=emission-oracle_em))
   details.extend([dict(country=c,scenario=scenario,stress_seed=seed,model=model,date=str(idx[r['day']].date()),**r) for r in rows])
 csvout(out/'decision_metrics.csv',results);csvout(out/'decision_daily_allocations.csv',details)
 return results

def main():
 global protocol
 parser=argparse.ArgumentParser();parser.add_argument('--run-id');parser.add_argument('--prepared-from');args=parser.parse_args()
 run=args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 out=HERE/'runs'/run;out.mkdir(parents=True,exist_ok=False)
 cfg=protocol()
 if args.prepared_from:cfg['prepared_from']=str(Path(args.prepared_from).resolve())
 dump(out/'protocol.json',cfg)
 from contextlib import redirect_stdout,redirect_stderr
 class Tee:
  def __init__(self,a,b):self.a=a;self.b=b
  def write(self,s):self.a.write(s);self.b.write(s);self.b.flush()
  def flush(self):self.a.flush();self.b.flush()
 with (out/'console.log').open('w',encoding='utf-8') as log:
  with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
   try:run_all(out,cfg)
   except Exception:
    traceback.print_exc();raise

def run_all(out,cfg):
 print('Protocol frozen; only2019-2023 experiment,2024 holdout unscored.',flush=True)
 shutil_source=Path(__file__);(out/'experiment_source.py').write_bytes(shutil_source.read_bytes())
 y,flags,flows,original_hash=prepare(out,cfg)
 (out/'models').mkdir()
 origins=pd.date_range('2019-02-01','2023-12-29')
 train=(origins<=cfg['train_origin'][1]);val=(origins>=cfg['validation_origin'][0])&(origins<=cfg['validation_origin'][1]);dev=(origins>='2023-01-01')
 predictions=[];training=[];feature_audit=[]
 for c in COUNTRIES:
  training_features={s:features(y,flows,c,origins,s,cfg['train_seed']) for s in cfg['scenarios']}
  validation_features={s:features(y,flows,c,origins,s,cfg['validation_seed']) for s in cfg['scenarios']}
  dev_keys=[('clean',0)]+[(s,seed) for s in cfg['scenarios'][1:] for seed in cfg['development_seeds']]
  development_features={(s,seed):features(y,flows,c,origins,s,seed) for s,seed in dev_keys}
  for s,f in training_features.items():feature_audit.append(dict(country=c,scenario=s,training_origins=int(train.sum()),cross_missing_mean=float(f.loc[train,'q_cross_missing'].mean())))
  for horizon in cfg['horizons']:
   targets=origins+pd.Timedelta(days=horizon-1);target=y[c].reindex(targets).to_numpy()
   assert targets[train].max()<pd.Timestamp('2022-01-01') and targets[val].max()<pd.Timestamp('2023-01-01') and targets[dev].max()<pd.Timestamp('2024-01-01')
   assert targets[train].max()<=origins[val].min()-pd.Timedelta(days=2)
   assert targets[val].max()<=origins[dev].min()-pd.Timedelta(days=2)
   label_flags=flags[c].reindex(targets).to_numpy()
   for model in MODELS:
    selected=columns(training_features['clean'],model)
    scenarios=['clean'] if model=='B_clean_train' else cfg['scenarios']
    tx=pd.concat([training_features[s].loc[train,selected] for s in scenarios],ignore_index=True)
    ty=np.tile(target[train],len(scenarios));weights=np.ones(len(ty))/len(scenarios)
    if model=='D_flag_half':weights*=np.where(np.tile(label_flags[train],len(scenarios))=='F',.5,1.)
    vx=pd.concat([validation_features[s].loc[val,selected] for s in cfg['scenarios']],ignore_index=True)
    vy=np.tile(target[val],len(cfg['scenarios']))
    assert np.isfinite(ty).all() and np.isfinite(vy).all()
    booster=lgb.train(cfg['parameters'],lgb.Dataset(tx,label=ty,weight=weights),num_boost_round=cfg['max_rounds'],valid_sets=[lgb.Dataset(vx,label=vy)],callbacks=[lgb.early_stopping(cfg['early_stopping'],verbose=False)])
    path=out/'models'/f'{c}_h{horizon}_{model}.txt'
    path.write_text(booster.model_to_string(),encoding='utf-8')
    restored=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
    check=training_features['clean'].loc[val,selected].iloc[:5]
    assert np.allclose(booster.predict(check,num_threads=2),restored.predict(check,num_threads=2),rtol=0,atol=1e-10)
    training.append(dict(country=c,horizon=horizon,model=model,iterations=booster.best_iteration,n_train_original=int(train.sum()),n_train_augmented=len(tx),training_F=int((label_flags[train]=='F').sum()),features=selected))
    for (s,seed),f in development_features.items():
     yh=booster.predict(f.loc[dev,selected],num_threads=2)
     assert np.isfinite(yh).all()
     for i,p in zip(np.flatnonzero(dev),yh):predictions.append(dict(country=c,origin_date=origins[i],target_date=targets[i],cutoff_date=origins[i]-pd.Timedelta(days=2),horizon=horizon,scenario=s,stress_seed=seed,model=model,prediction=float(p),reference=float(target[i]),target_FLAG=str(label_flags[i])))
    print('Trained',c,'h',horizon,model,'rounds',booster.best_iteration,flush=True)
   for s,seed in dev_keys:
    for i in np.flatnonzero(dev):
     for name,source_date in [('latest',origins[i]-pd.Timedelta(days=2)),('weekly',targets[i]-pd.Timedelta(days=7))]:
      assert source_date<=origins[i]-pd.Timedelta(days=2)
      predictions.append(dict(country=c,origin_date=origins[i],target_date=targets[i],cutoff_date=origins[i]-pd.Timedelta(days=2),horizon=horizon,scenario=s,stress_seed=seed,model=name,prediction=float(y.at[source_date,c]),reference=float(target[i]),target_FLAG=str(label_flags[i])))
  pd.DataFrame(training_features['clean'].loc[dev]).head(8).to_csv(out/f'{c}_feature_spotcheck.csv',encoding='utf-8-sig',index_label='first_target_date')
 pred=pd.DataFrame(predictions);pred['abs_error']=(pred.prediction-pred.reference).abs()
 # Each comparison has identical dates/targets; no missing target is filled for scoring.
 counts=pred.groupby(['country','horizon','scenario','stress_seed','model']).size();assert counts.nunique()==1
 pred.to_csv(out/'predictions_2023.csv',index=False,encoding='utf-8-sig')
 csvout(out/'forecast_metrics.csv',metric_table(pred));csvout(out/'paired_block_intervals.csv',bootstrap(pred,cfg))
 strat=[]
 for key,g in pred.groupby(['country','model','horizon','scenario','stress_seed','target_FLAG']):strat.append(dict(zip(['country','model','horizon','scenario','stress_seed','target_FLAG'],key),n=len(g),MAE=float(g.abs_error.mean())))
 csvout(out/'flag_stratified_metrics.csv',strat);dump(out/'training_records.json',training);csvout(out/'input_quality_audit.csv',feature_audit)
 print('Forecast comparisons complete; starting rolling decision simulation.',flush=True)
 decision(pred,y,out,cfg)
 manifest=json.loads((out/'source_manifest.json').read_text(encoding='utf-8'))
 assert sha(ROOT/'核查资料/econ.csv')==original_hash
 assert all(sha(Path(r['file']))==r['sha256'] for r in manifest['flow_files'])
 dump(out/'verification.json',dict(raw_unchanged=True,model_reload_matches=True,shared_evaluation_dates=True,target_flags_not_predictors=True,max_development_target_date=str(pred.target_date.max().date()),holdout_2024_scored=False,forecast_rows=len(pred),training_models=len(training),decision_constraints_asserted=True))
 (out/'environment_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True,encoding='utf-8',errors='replace')+'\n# project-target packages: lightgbm=='+lgb.__version__+'\n',encoding='utf-8')
 print('Completed:',out,flush=True)

if __name__=='__main__':main()
