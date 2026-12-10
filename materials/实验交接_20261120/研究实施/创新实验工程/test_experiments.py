import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from run_experiments import features,protocol,schedule,corrupt
from xml_data import hourly
from datetime import datetime,timezone

class ScientificChecks(unittest.TestCase):
 def test_future_values_do_not_change_features(self):
  idx=pd.date_range('2018-01-01','2023-12-31');cfg=protocol()
  cols=sorted(set(sum(cfg['neighbors'].values(),[])+cfg['countries']))
  y=pd.DataFrame({c:np.arange(len(idx),dtype=float)+j for j,c in enumerate(cols)},index=idx)
  flows=pd.DataFrame({n+'__FRA':np.full(len(idx),10.) for n in cfg['neighbors']['FRA']},index=idx)
  origins=pd.date_range('2023-01-01','2023-01-10');cut=origins.max()-pd.Timedelta(days=2)
  for scenario in cfg['scenarios']:
   a=features(y,flows,'FRA',origins,scenario,11)
   changed=y.copy();changed.loc[changed.index>cut]=999999
   ff=flows.copy();ff.loc[ff.index>cut]=999999
   assert_frame_equal(a,features(changed,ff,'FRA',origins,scenario,11))
 def test_partial_hour_not_filled(self):
  t=datetime(2020,1,1,tzinfo=timezone.utc)
  self.assertEqual(hourly({t:(12.,15)}),{})
 def test_delay_is_seven_source_days(self):
  x=pd.DataFrame({'x':np.arange(40.)})
  np.testing.assert_equal(corrupt(x,'delay7',1).iloc[7:].to_numpy(),x.iloc[:-7].to_numpy())
 def test_task_conservation_and_deadlines(self):
  truth=np.array([100.,1.,10.,100.,5.,2.])
  records=schedule(None,truth,1.5,oracle=True)
  self.assertAlmostEqual(sum(r['energy_mwh'] for r in records),4.)
  self.assertTrue(all(r['capacity_violation']<1e-8 and r['overdue_mwh']<1e-8 for r in records))
 def test_infeasible_task_is_rejected(self):
  with self.assertRaises((AssertionError,RuntimeError)):
   schedule(None,np.full(20,10.),.1,oracle=True)

if __name__=='__main__':unittest.main()
