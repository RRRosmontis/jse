from pathlib import Path
import sys
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'d1'))
from d1_combination_theory import load_msgnet,load_timexer
idx=((np.random.default_rng(20261105).integers(366,size=(2000,27))[:,:,None]+np.arange(14))%366).reshape(2000,-1)[:,:366]
rows=[]
for b,fn,col in [('msgnet',load_msgnet,'y_pred'),('timexer',load_timexer,'L2')]:
 d=fn(HERE.parents[1],per_seed=True); assert len(d)==3294 and not d.duplicated(['country','target_date','seed']).any()
 d['eCLL']=d[col]-d.y
 assert np.allclose(d.eR,(1-d.a)*d.eL+d.a*d.eC) and np.allclose(d.eLL,(1-d.a)*d.eL+d.a*d.eCLL)
 d[['lens','Cpeer','CLLpeer']]=0.
 for j in (1,2):
  q=d[['country','target_date','seed','eL','eC','eCLL']].copy(); q['seed']=q.seed.map({(11,22,33)[(i+j)%3]:s for i,s in enumerate((11,22,33))}); d=d.merge(q,on=['country','target_date','seed'],validate='one_to_one',suffixes=('','_peer'))
  for dest,c in [('lens','eL'),('Cpeer','eC'),('CLLpeer','eCLL')]: d[dest]+=.5*((1-d.a)*d.eL+d.a*d[c+'_peer']).abs()
  d=d.drop(columns=['eL_peer','eC_peer','eCLL_peer'])
 for name,h,l in [('R-L','eR','eL'),('RLL-L','eLL','eL'),('R-RLL','eR','eLL'),('C-CLL','eC','eCLL'),('CLL-L','eCLL','eL'),('Lens-L','lens','eL'),('R-Lens','eR','lens'),('RLL-Lens','eLL','lens'),('R(peer C)-R(peer CLL)','Cpeer','CLLpeer')]:
  panel=d.assign(delta=d[h].abs()-d[l].abs()).groupby(['target_date','country']).delta.mean().unstack()
  assert panel.shape==(366,3) and np.isfinite(panel.to_numpy()).all()
  for c,x in panel.assign(equal=panel.mean(axis=1)).items():
   x=x.to_numpy(); lo,hi=np.quantile(x[idx].mean(axis=1),[.025,.975]);rows.append((b,name,c,x.mean(),lo,hi))
pd.DataFrame(rows,columns=['backbone','contrast','country','mae_difference','ci_low','ci_high']).to_csv(HERE/'contrasts.csv',index=False)
