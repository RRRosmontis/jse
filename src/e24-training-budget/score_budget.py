from pathlib import Path
import tarfile, hashlib
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent
late=pd.read_csv(p/'joined_predictions.csv',parse_dates=['target_date']); assert len(late)==1098 and not late.duplicated(['country','target_date']).any()
with tarfile.open(p/'early_predictions.tgz') as f:
 early=[]
 for c,a in [('FRA',.45),('DEU',.45),('BEL',.55)]:
  x=late[late.country==c][['country','target_date','y']].copy()
  for m in ('L','C','CLL'):
   d=pd.read_csv(f.extractfile(f'{c}_{m}/predictions_2024.csv'),parse_dates=['target_date']); assert len(d)==366 and set(d.seed)=={11} and set(d.country)=={c}
   x=x.merge(d[['target_date','y_pred']].rename(columns={'y_pred':m}),on='target_date',validate='one_to_one');assert len(x)==366
  x['R']=(1-a)*x.L+a*x.C;x['RLL']=(1-a)*x.L+a*x.CLL;early.append(x)
early=pd.concat(early); columns=['L','C','CLL','R','RLL']
def errors(x):
 x=x.set_index(['target_date','country']).sort_index(); assert x[columns+['y']].notna().all().all();return x[columns].sub(x.y,axis=0).abs()
e,l=errors(early),errors(late);assert e.index.equals(l.index)
n=366; ix=((np.random.default_rng(20261105).integers(n,size=(2000,27))[:,:,None]+np.arange(14))%n).reshape(2000,-1)[:,:n]
rows=[]
for a,b in list((k,None) for k in columns)+[('R','L'),('RLL','L'),('R','RLL'),('C','CLL')]:
 E=e[a] if b is None else e[a]-e[b]; L=l[a] if b is None else l[a]-l[b]
 for c in ['FRA','DEU','BEL','equal']:
  def cell(d): return d.groupby(level=0).mean().to_numpy() if c=='equal' else d.xs(c,level=1).to_numpy()
  x,y=cell(E),cell(L); z=y-x; assert len(z)==366;lo,hi=np.quantile(z[ix].mean(axis=1),[.025,.975]); rows.append([a if b is None else f'{a}-{b}',c,x.mean(),y.mean(),z.mean(),lo,hi])
df=pd.DataFrame(rows,columns=['contrast','country','early','epoch40','delta_40_minus_early','lo','hi']);df.to_csv(p/'paired_budget.csv',index=False)
print(df.query('country=="equal"').round(4).to_string(index=False));print('early archive sha256',hashlib.sha256((p/'early_predictions.tgz').read_bytes()).hexdigest())
