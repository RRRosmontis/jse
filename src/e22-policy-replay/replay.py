
import hashlib,json,tarfile
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent/'results'; OUT.mkdir(exist_ok=True)
COUNTRIES=['BEL','DEU','FRA']; SEEDS=[11,22,33]; GRID=list(product([1,3,7,29],[.1,.3,.5,1.01]))
COSTS=[0,.1]; KEYS=['country','target_date','scenario','seed']; MODES=list(product(['msgnet','timexer'],['natural','augmented']))
AR=ROOT/'next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz'
def validate(d,year):
 assert not d.duplicated(KEYS).any() and set(d.country)==set(COUNTRIES) and set(d.seed)==set(SEEDS)
 assert d.target_date.str.startswith(str(year)).all() and d.scenario.nunique()==22
 assert len(d)==d.target_date.nunique()*22*9 and d.target_date.nunique()==(366 if year==2024 else 363)
 assert np.isfinite(d[['missing_ratio','recency','y','R','L','P']].to_numpy()).all()
 assert d.missing_ratio.between(0,1).all() and (d.recency>=0).all()
def mask(d,r,m): return (d.recency.to_numpy()<r)&(d.missing_ratio.to_numpy()<m)&(d.missing_ratio.to_numpy()<1)
def dev(unit):
 b,t=unit; p=ROOT/'cdr_fusion/replay_v1_all_units'; d=pd.read_csv(p/f'data/dev/{b}__{t}__development.csv').rename(columns={'y_true':'y','y_pred_local':'L'}); g=json.loads((p/f'selection/{b}__{t}/selection.json').read_text())['gates']; diff=d.y_pred_cross-d.L
 for k,a in [('R','alpha_base_02'),('P','pressure_fixed_alpha')]: d[k]=d.L+d.country.map({c:g[c][a] for c in COUNTRIES})*diff
 validate(d,2023); return d
def fit():
 rules={}; rows=[]
 for u in MODES:
  b,t=u; d=dev(u); l=(d.L-d.y).abs().to_numpy(); r=(d.R-d.y).abs().to_numpy()
  for cost in COSTS:
   for a,m in [(0,0),*GRID]:
    on=mask(d,a,m); rows.append(dict(backbone=b,training=t,cost=cost,recency_lt=a,missing_lt=m,coverage=on.mean(),objective=np.where(on,r+cost,l).mean()))
   best=min(rows[-(len(GRID)+1):],key=lambda x:(x['objective'],x['coverage'],x['recency_lt'],x['missing_lt']))
   rules[f'{b}__{t}__{cost}']=best
 pd.DataFrame(rows).to_csv(OUT/'calibration_grid.csv',index=False)
 p=OUT/'frozen_rules.json'; p.write_text(json.dumps(dict(rules=rules,fit_year=2023,evaluation_year=2024,estimand='22 fixed scenarios equally weighted, equal country and seed; primary cost zero',bootstrap=dict(block=14,draws=2000,seed=20261105)),indent=2)+'\n'); print('freeze',hashlib.sha256(p.read_bytes()).hexdigest())
def test():
 p=OUT/'frozen_rules.json'; receipt=p.read_bytes(); rules=json.loads(receipt)['rules']; parts=[]
 with tarfile.open(AR) as a:
  for f in a:
   if f.isfile() and '/method_predictions/' in f.name and f.name.endswith('.csv'):
    parts.append(pd.read_csv(a.extractfile(f),usecols=KEYS+['backbone','training_mode','missing_ratio','recency','pred__fixed_R_02','pred__local_alpha0','pred__pressure_fixed_alpha']))
 d=pd.concat(parts,ignore_index=True).rename(columns={'pred__fixed_R_02':'R','pred__local_alpha0':'L','pred__pressure_fixed_alpha':'P'}); y=pd.read_csv(ROOT/'实验交接_20261120/核查资料/econ.csv',usecols=['Timestamp','ISO','Value']); y['target_date']=pd.to_datetime(y.Timestamp,format='%Y/%m/%d').dt.strftime('%Y-%m-%d'); d=d.merge(y.rename(columns={'ISO':'country','Value':'y'})[['country','target_date','y']],on=['country','target_date'],how='left',validate='many_to_one')
 rng=np.random.default_rng(20261105); idx=((rng.integers(366,size=(2000,27))[:,:,None]+np.arange(14))%366).reshape(2000,-1)[:,:366]
 rows=[]; cells=[]
 for (b,t),g in d.groupby(['backbone','training_mode']):
  validate(g,2024); assert g.target_date.nunique()==366
  l,r,pr=[(g[k]-g.y).abs().to_numpy() for k in ['L','R','P']]
  for cost in COSTS:
   s=rules[f'{b}__{t}__{cost}']; on=mask(g,s['recency_lt'],s['missing_lt']); cand=np.where(on,r,l); off=np.zeros(len(g)); full=np.ones(len(g))
   h=g[KEYS].assign(locked=cand,local=l,fixed=r,pressure=pr,coverage=on)
   for name,err,use in [('locked',cand,on),('local',l,off),('fixed',r,full),('pressure',pr,(np.abs(g.P-g.L)>1e-12).to_numpy())]:
    # Cost applies to fusion policy usage (pressure charges on effective nonzero correction, not acquisition).
    if name=='pressure': use=full
    agg=h.groupby('scenario')[name].mean(); row=dict(backbone=b,training=t,cost=cost,policy=name,mae=err.mean(),mae_plus_penalty=np.mean(err+cost*use),enable_rate=use.mean(),worst_scenario_mae=agg.max(),worst_scenario=agg.idxmax())
    for bn,be,bu in [('local',l,off),('fixed',r,full),('pressure',pr,full)]:
     daily=pd.Series(err+cost*use-be-cost*bu).groupby(g.target_date.to_numpy()).mean().to_numpy(); assert len(daily)==366
     ci=np.quantile(daily[idx].mean(axis=1),[.025,.975]); row.update({f'diff_{bn}':daily.mean(),f'lo_{bn}':ci[0],f'hi_{bn}':ci[1]})
    rows.append(row)
   cells.extend(h.groupby('scenario')[['locked','local','fixed','pressure','coverage']].mean().reset_index().assign(backbone=b,training=t,cost=cost).to_dict('records'))
 assert receipt==p.read_bytes(); pd.DataFrame(rows).to_csv(OUT/'policy_comparison.csv',index=False); pd.DataFrame(cells).to_csv(OUT/'scenario_results.csv',index=False)
 print(pd.DataFrame(rows).query('policy=="locked"').round(4).to_string(index=False))
if __name__=='__main__':
 import sys
 {'fit':fit,'test':test}[sys.argv[1]]()
