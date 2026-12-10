
from pathlib import Path
import math
import json
import xml.etree.ElementTree as ET
from datetime import timedelta
import numpy as np
import pandas as pd
from build_data_readiness import HERE, PSR, sha, write_json, write_csv

P=HERE/'data_readiness/20261109/prepared_v1'

def get(e,name):
    return e.findtext('/'.join('{*}'+x for x in name.split('/')))

def independent_load_day(root, day):
    
    start=pd.Timestamp(day,tz='UTC');end=start+pd.Timedelta(days=1)
    minutes={}
    for s in root.findall('{*}TimeSeries'):
        assert get(s,'quantity_Measure_Unit.name')=='MAW'
        curve=get(s,'curveType')
        for period in s.findall('{*}Period'):
            a=pd.Timestamp(get(period,'timeInterval/start'))
            b=pd.Timestamp(get(period,'timeInterval/end'))
            if b<=start or a>=end:continue
            resolution=get(period,'resolution')
            assert resolution in ['PT15M','PT30M','PT60M']
            step=int(resolution[2:-1]);n=int((b-a).total_seconds()/60/step)
            points=[(int(get(q,'position')),float(get(q,'quantity'))) for q in period.findall('{*}Point')]
            for i,(pos,value) in enumerate(points):
                stop=(points[i+1][0] if i+1<len(points) else n+1) if curve=='A03' else pos+1
                left=max(start,a+pd.Timedelta(minutes=(pos-1)*step))
                right=min(end,a+pd.Timedelta(minutes=(stop-1)*step))
                if left>=right:continue
                for tick in pd.date_range(left,right,freq='min',inclusive='left'):
                    assert tick not in minutes or minutes[tick]==value
                    minutes[tick]=value
    energy=sum(minutes.values())/60 if len(minutes)==1440 else np.nan
    return energy,len(minutes)

def main():
    sources=json.loads((P/'source_manifest.json').read_text(encoding='utf-8'))
    assert all(sha(x['file'])==x['sha256'] for x in sources)
    daily=pd.read_csv(P/'daily_local_inputs.csv',parse_dates=['date'])
    x=pd.read_csv(P/'features_clean.csv',parse_dates=['first_target_date','cutoff_date','issue_time_utc'])
    y=pd.read_csv(P/'targets.csv',parse_dates=['first_target_date','target_date'])
    sets=json.loads((P/'feature_sets.json').read_text(encoding='utf-8'))
    assert not daily.duplicated(['country','date']).any()
    assert not x.duplicated(['country','first_target_date']).any()
    assert not y.duplicated(['country','first_target_date','horizon']).any()
    assert x.first_target_date.max()<pd.Timestamp('2024-01-01')
    assert y.target_date.max()<pd.Timestamp('2024-01-01')
    assert (x.first_target_date-x.cutoff_date).eq(pd.Timedelta(days=2)).all()
    assert (x.first_target_date-x.issue_time_utc).eq(pd.Timedelta(hours=6)).all()
    assert (y.target_date-y.first_target_date).dt.days.eq(y.horizon-1).all()
    checks=[]
    for area,country in [('FR','FRA'),('DE','DEU'),('BE','BEL')]:
        path=HERE/f'data/raw/local_inputs_20261109/load/{area}_202301010000_202401010000.xml'
        root=ET.parse(path).getroot()
        for day in ['2023-01-02','2023-03-26','2023-10-29']:
            value,minutes=independent_load_day(root,day)
            stored=daily.loc[(daily.country==country)&(daily.date==day),'load_mwh'].iloc[0]
            assert np.isclose(value,stored,rtol=1e-12,atol=1e-6,equal_nan=True)
            checks.append(dict(country=country,date=day,raw_covered_minutes=minutes,
                independent_energy_mwh=value,stored_energy_mwh=stored,agrees=True,raw_file=str(path),sha256=sha(path)))
        g=x[x.country==country]
        src=daily[daily.country==country].set_index('date')
        for lag in [0,1,5,7,14]:
            reference=src.load_mwh.reindex(g.cutoff_date-pd.Timedelta(days=lag)).to_numpy()
            assert np.allclose(reference,g[f'energy_load_lag{lag}'],equal_nan=True,rtol=1e-12,atol=1e-6)
        for p in PSR:
            for lag in [0,5]:
                reference=src[f'gen_{p}_mwh'].reindex(g.cutoff_date-pd.Timedelta(days=lag)).to_numpy()
                assert np.allclose(reference,g[f'energy_gen_{p}_lag{lag}'],equal_nan=True,rtol=1e-12,atol=1e-6)
        for model,cols in sets[country].items():
            if not isinstance(cols,list) or model=='excluded_all_missing_in_training':continue
            assert set(cols)<=set(x.columns)
            assert len(cols)==len(set(cols))
            assert not any(n in cols for n in ['reference_ci','target_FLAG_after_observation','first_target_date','split','country','q_energy_gen_missing_all20'])
    write_csv(P/'independent_raw_load_spotchecks.csv',checks)
    write_json(P/'independent_verification.json',dict(raw_hashes_match=True,
        independent_raw_load_day_checks=len(checks),raw_integrals_match=True,
        all_local_feature_lags_match_daily_sources=True,unique_input_and_target_keys=True,
        predictor_selectors_exclude_targets_and_flags=True,no_2024_targets=True,
        issue_to_first_target_hours=6,cutoff_days=2))
    print('9 independent raw-day integrations and all local lag features agree; keys, cutoffs, selectors and source hashes checked.')

if __name__=='__main__':main()
