
import unittest
import pandas as pd
import numpy as np
from build_data_readiness import aggregate_day, merge_values, local_features, PSR

class ReadinessTests(unittest.TestCase):
    def test_missing_hour_is_not_zero(self):
        frame = pd.DataFrame({'load':[2.]*23},index=pd.date_range('2023-01-01',periods=23,freq='h',tz='UTC'))
        daily,count,_=aggregate_day(frame)
        self.assertTrue(pd.isna(daily.at[pd.Timestamp('2023-01-01'),'load']))
        self.assertEqual(count.at[pd.Timestamp('2023-01-01'),'load'],23)

    def test_reported_full_day_zero_is_preserved(self):
        frame=pd.DataFrame({'load':[0.]*24},index=pd.date_range('2023-01-01',periods=24,freq='h',tz='UTC'))
        daily,_,_=aggregate_day(frame)
        self.assertEqual(daily.at[pd.Timestamp('2023-01-01'),'load'],0.)

    def test_local_dst_23_and_25_hours(self):
        for day,n in [('2023-03-26',23),('2023-10-29',25)]:
            start=pd.Timestamp(day,tz='Europe/Paris').tz_convert('UTC')
            idx=pd.date_range(start,periods=n,freq='h')
            frame=pd.DataFrame({'load':10.},index=idx)
            daily,count,expected=aggregate_day(frame,'Europe/Paris')
            self.assertEqual(expected.at[pd.Timestamp(day)],n)
            self.assertEqual(count.at[pd.Timestamp(day),'load'],n)
            self.assertEqual(daily.at[pd.Timestamp(day),'load'],10*n)

    def test_conflicting_revisions_require_review(self):
        with self.assertRaises(ValueError):merge_values({'t':1.},{'t':2.},'test')

    def test_local_features_do_not_use_future_or_backfill(self):
        idx=pd.date_range('2019-01-01','2023-01-10')
        daily=pd.DataFrame({'load_mwh':np.arange(len(idx),dtype=float)},index=idx)
        for p in PSR:daily[f'gen_{p}_mwh']=10. if p=='B16' else np.nan
        counts=pd.DataFrame({'load':24},index=idx)
        origin=pd.DatetimeIndex(['2023-01-05'])
        original=local_features(daily,counts,origin)
        changed=daily.copy();changed.loc['2023-01-04':,:]=999999.
        pd.testing.assert_frame_equal(original,local_features(changed,counts,origin))
        daily.loc['2023-01-03','load_mwh']=np.nan
        f=local_features(daily,counts,origin)
        self.assertTrue(pd.isna(f.iloc[0].energy_load_lag0))
        self.assertEqual(f.iloc[0].q_load_age_days,3.)

if __name__=='__main__':unittest.main()
