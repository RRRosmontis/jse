
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from xml_data import read_xml, hourly, text
from run_experiments import protocol, features as existing_features

COUNTRIES = {'FR': 'FRA', 'DE': 'DEU', 'BE': 'BEL'}
PSR = {
    'B01':'生物质','B02':'褐煤','B03':'煤制气','B04':'天然气','B05':'硬煤',
    'B06':'燃油','B07':'油页岩','B08':'泥炭','B09':'地热','B10':'抽水蓄能发电',
    'B11':'径流式水电','B12':'水库式水电','B13':'海洋能','B14':'核电',
    'B15':'其他可再生能源','B16':'光伏','B17':'废弃物','B18':'海上风电',
    'B19':'陆上风电','B20':'其他'}
HOURS = pd.date_range('2019-01-01', '2023-12-31 23:00', freq='h', tz='UTC')
DAYS = pd.date_range('2019-01-01', '2023-12-31', freq='D')
SOURCE_URLS = {
    'ECON': 'https://zenodo.org/records/15987717',
    'ECON_PAPER': 'https://www.nature.com/articles/s41597-025-05978-7',
    'LOAD': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/16647979768084-Actual-Total-Load-Day-ahead-Per-Bidding-Zone-6-1-A-6-1-B',
    'GENERATION': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/16648290299284-Actual-Generation-per-Production-Type-16-1-B-C',
    'FLOW': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/16583889683476-Physical-Flows-12-1-G',
    'PSR': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/15856995130004-PsrType',
    'EIC': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/15885757676308-Area-List-with-Energy-Identification-Code-EIC',
    'NA': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/10026217471892-What-is-the-meaning-behind-N-A-N-E-and-values-in-the-data-view',
    'TIME': 'https://transparencyplatform.zendesk.com/hc/en-us/articles/15696716612372-Request-Parameters',
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def write_csv(path, frame):
    pd.DataFrame(frame).to_csv(path, index=False, encoding='utf-8-sig')

def merge_values(destination, incoming, context):
    
    for t, v in incoming.items():
        if t in destination and destination[t] != v:
            raise ValueError(f'Conflicting values: {context} at {t}; resolve before using.')
        destination[t] = v

def aggregate_day(hourly_frame, tz_name='UTC'):
    
    frame = hourly_frame.copy()
    if frame.index.tz is None:
        raise ValueError('Hourly timestamps must be timezone-aware.')
    frame.index = frame.index.tz_convert(tz_name)
    grouping = frame.index.tz_localize(None).normalize()
    counts = frame.groupby(grouping).count().reindex(DAYS, fill_value=0)
    sums = frame.groupby(grouping).sum(min_count=1).reindex(DAYS)
    expected = pd.Series([
        int(((d + pd.DateOffset(days=1)).tz_localize(tz_name).tz_convert('UTC')
             - d.tz_localize(tz_name).tz_convert('UTC')).total_seconds() / 3600)
        for d in DAYS], index=DAYS)
    return sums.where(counts.eq(expected, axis=0)), counts, expected

def generation_paths(area):
    old = ROOT / 'CFCG复现' / '原始数据' / 'full'
    if area == 'DE':
        paths = [old / 'generation_monthly' / f'DE_{y}{m:02}010000_{y if m < 12 else y+1}{m+1 if m < 12 else 1:02}010000.xml'
                 for y in range(2019, 2022) for m in range(1, 13)]
    else:
        paths = [old / 'generation' / f'{area}_{y}01010000_{y+1}01010000.xml' for y in range(2019, 2022)]
    new = HERE / 'data/raw/local_inputs_20261109/generation'
    if area == 'DE':
        paths += [new / f'DE_{y}{m:02}010000_{y if m<12 else y+1}{m+1 if m<12 else 1:02}010000.xml'
                  for y in [2022,2023] for m in range(1,13)]
    else:
        paths += [new / f'{area}_{y}01010000_{y+1}01010000.xml' for y in [2022,2023]]
    return paths

def load_paths(area):
    return [HERE / 'data/raw/local_inputs_20261109/load' / f'{area}_{y}01010000_{y+1}01010000.xml' for y in range(2019, 2024)]

def read_hourly(area, kind, eic, manifest, series_log):
    paths = generation_paths(area) if kind == 'generation' else load_paths(area)
    columns = {p: {} for p in PSR} if kind == 'generation' else {'load': {}}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f'Download prerequisite missing: {path}')
        digest = sha(path)
        request_start,request_end=[pd.to_datetime(x,format='%Y%m%d%H%M',utc=True) for x in path.stem.split('_')[-2:]]
        root = ET.parse(path).getroot()
        metadata = dict(file=str(path), sha256=digest, kind=kind, area=area,
                        document_type=text(root, 'type'), process=text(root, 'process.processType'),
                        api_response_created=text(root, 'createdDateTime'),
                        publication_vintage='latest response, not historical first publication')
        manifest.append(metadata)
        if root.tag.split('}')[-1] == 'Acknowledgement_MarketDocument':
            metadata['acknowledgement'] = ' | '.join(e.text or '' for e in root.findall('.//{*}Reason/{*}text'))
            series_log.append(dict(area=area, kind=kind, file=path.name, status='ack_retained_missing'))
            continue
        assert metadata['document_type'] == ('A75' if kind == 'generation' else 'A65')
        assert metadata['process'] == 'A16'
        for role, code, native, meta in read_xml(path):
            if kind == 'generation':
                if role != 'generation':
                    series_log.append(dict(area=area, kind=kind, file=path.name, psr=code,
                                           role=role, status='auxiliary_consumption_excluded'))
                    continue
                assert meta.get('inBiddingZone_Domain.mRID') == eic
                if code not in PSR:
                    raise ValueError(f'New PSR code requires review: {code}')
                key = code
            else:
                assert meta.get('outBiddingZone_Domain.mRID') == eic
                assert meta.get('businessType') == 'A04'
                assert code == 'FLOW', 'A65 must not be silently interpreted as a PSR generation series.'
                key = 'load'
            values = {pd.Timestamp(t): v for t, v in hourly(native).items()
                      if request_start<=pd.Timestamp(t)<request_end and HOURS[0] <= pd.Timestamp(t) <= HOURS[-1]}
            merge_values(columns[key], values, f'{area} {kind} {code}')
            series_log.append(dict(area=area, kind=kind, file=path.name, psr=key,
                                   role=role, status='decoded', complete_hours=len(values)))
        print('Read', kind, area, path.name, flush=True)
    return pd.DataFrame({k: pd.Series(v, dtype=float).reindex(HOURS) for k, v in columns.items()})

def local_features(daily, counts, origins):
    cut = origins - pd.Timedelta(days=2)
    f = pd.DataFrame(index=origins)
    load = daily['load_mwh']
    for lag in [0, 1, 5, 7, 14]:
        f[f'energy_load_lag{lag}'] = load.reindex(cut - pd.Timedelta(days=lag)).to_numpy()
    for win in [7, 28]:
        f[f'energy_load_mean{win}'] = load.rolling(win, min_periods=win).mean().reindex(cut).to_numpy()
        f[f'energy_load_std{win}'] = load.rolling(win, min_periods=win).std().reindex(cut).to_numpy()
    for psr in PSR:
        for lag in [0, 5]:
            f[f'energy_gen_{psr}_lag{lag}'] = daily[f'gen_{psr}_mwh'].reindex(cut - pd.Timedelta(days=lag)).to_numpy()
    f['q_load_missing'] = f.filter(like='energy_load_').isna().mean(axis=1)
    f['q_load_complete_hours'] = counts['load'].reindex(cut).to_numpy()
    known_load_date = pd.Series(daily.index.where(load.notna()), index=daily.index).ffill()
    # Only date-of-last-known-value is propagated. No numerical value is filled.
    last = pd.to_datetime(known_load_date.reindex(cut).to_numpy())
    f['q_load_age_days'] = (origins - last).days
    f['q_energy_gen_missing_all20'] = f.filter(like='energy_gen_').isna().mean(axis=1)
    train_cutoff = pd.Timestamp(protocol()['train_origin'][1]) - pd.Timedelta(days=2)
    active = [p for p in PSR if daily.loc[:train_cutoff, f'gen_{p}_mwh'].notna().any()]
    active_cols = [f'energy_gen_{p}_lag{lag}' for p in active for lag in [0,5]]
    f['q_energy_gen_missing_training_types'] = f[active_cols].isna().mean(axis=1) if active_cols else np.nan
    return f

def derive_flow_days(flow_manifest, expected_eics, out, cached):
    by_direction = {}
    for item in flow_manifest['flow_files']:
        path = Path(item['file'])
        source,destination = path.stem.split('_')[:2]
        start,end=[pd.to_datetime(x,format='%Y%m%d%H%M',utc=True) for x in path.stem.split('_')[-2:]]
        key = source+'_'+destination
        values = by_direction.setdefault(key, {})
        root = ET.parse(path).getroot()
        if root.tag.split('}')[-1] == 'Acknowledgement_MarketDocument':
            continue
        for _,_,native,meta in read_xml(path):
            assert meta.get('out_Domain.mRID') == expected_eics[source]
            assert meta.get('in_Domain.mRID') == expected_eics[destination]
            merge_values(values, {pd.Timestamp(t):v for t,v in hourly(native).items()
                                  if start<=pd.Timestamp(t)<end and HOURS[0]<=pd.Timestamp(t)<=HOURS[-1]}, key)
        print('Checked flow',path.name,flush=True)
    frame = pd.DataFrame({k:pd.Series(v,dtype=float).reindex(HOURS) for k,v in by_direction.items()})
    utc,counts,_ = aggregate_day(frame)
    central,_,expected = aggregate_day(frame,'Europe/Paris')
    iso = {'AT':'AUT','BE':'BEL','CH':'CHE','CZ':'CZE','DE':'DEU','DK':'DNK','ES':'ESP','FR':'FRA','IT':'ITA','NL':'NLD','NO':'NOR','PL':'POL','SE':'SWE'}
    renamed = utc.rename(columns={k:iso[k.split('_')[0]]+'__'+iso[k.split('_')[1]] for k in utc})
    for col in cached:
        assert np.allclose(renamed[col].to_numpy(), cached[col].reindex(renamed.index).to_numpy(), equal_nan=True,rtol=1e-12,atol=1e-6)
    write_csv(out/'daily_incoming_flow_utc_mwh.csv',utc.reset_index(names='date'))
    write_csv(out/'daily_incoming_flow_cet_mwh.csv',central.reset_index(names='date'))
    write_csv(out/'daily_incoming_flow_complete_hours.csv',counts.reset_index(names='date'))
    return dict(verified_against_v3_utc=True,directions=len(frame.columns),
                negative_reported_hour_values=int((frame<0).sum().sum()),
                local_day_expected_hours=sorted(set(expected)))

def build_matrices(y, flows, local, counts, out):
    cfg = protocol()
    origins = pd.DatetimeIndex(np.concatenate([
        pd.date_range(*cfg['train_origin']).values,
        pd.date_range(*cfg['validation_origin']).values,
        pd.date_range(*cfg['development_origin']).values]))
    all_features, all_targets, selectors, lineage = [], [], {}, []
    for country in COUNTRIES.values():
        base = existing_features(y, flows, country, origins, 'clean', 0)
        energy = local_features(local[country], counts[country], origins)
        f = base.join(energy)
        local_raw = [n for n in base if n.startswith(('local_', 'annual_')) or n in ['dow','month']]
        energy_raw = [n for n in energy if n.startswith('energy_')]
        neighbor = [n for n in base if n.startswith('neighbor_')]
        flow = [n for n in base if n.startswith('flow_')]
        quality = [n for n in f if n.startswith('q_') and n!='q_energy_gen_missing_all20']
        # Drop only columns that are all missing in TRAINING. Never inspect 2024 or validation errors.
        train = origins <= pd.Timestamp(cfg['train_origin'][1])
        dropped = [n for n in energy_raw if f.loc[train, n].isna().all()]
        energy_model = [n for n in energy_raw if n not in dropped]
        selectors[country] = {
            'L0_history_calendar': local_raw,
            'L1_local_energy': local_raw + energy_model,
            'N_neighbor_ci_only': local_raw + energy_model + neighbor,
            'P_directional_flow_only': local_raw + energy_model + flow,
            'X_cross_all': local_raw + energy_model + neighbor + flow + ['import_weighted_neighbor_ci'],
            'XQ_cross_quality': local_raw + energy_model + neighbor + flow + ['import_weighted_neighbor_ci'] + quality,
            'excluded_all_missing_in_training': dropped,
            'quality_warning': 'gen_missing_all20 is an audit-only field, excluded from model lists; active PSR quality denominator is fixed from training-period observations. Missingness is not an outage probability.',
        }
        f.insert(0, 'cutoff_date', origins - pd.Timedelta(days=2))
        f.insert(0, 'issue_time_utc', origins - pd.Timedelta(days=1) + pd.Timedelta(hours=18))
        f.insert(0, 'first_target_date', origins)
        f.insert(0, 'country', country)
        f['split'] = np.where(origins.year <= 2021, 'train', np.where(origins.year == 2022, 'validation', 'development'))
        all_features.append(f.reset_index(drop=True))
        for h in [1,2,3]:
            target = origins + pd.Timedelta(days=h-1)
            all_targets.append(pd.DataFrame(dict(country=country, first_target_date=origins,
                horizon=h, target_date=target, reference_ci=y[country].reindex(target).to_numpy())))
        for n in base.columns:
            family = 'quality' if n.startswith('q_') else ('calendar' if n in ['dow','month','annual_sin','annual_cos'] else 'historical_input')
            lineage.append(dict(country=country, feature=n, family=family,
                max_observation_date='D-2' if family != 'calendar' else 'known at issuance',
                source='ECON / declared incoming-flow scope', uses_target_flag=False))
        for n in energy.columns:
            lineage.append(dict(country=country, feature=n, family='quality' if n.startswith('q_') else 'local_energy',
                max_observation_date='D-2', source='ENTSO-E A65/A75 UTC-day derivation', uses_target_flag=False))
    panel = pd.concat(all_features, ignore_index=True)
    targets = pd.concat(all_targets, ignore_index=True)
    assert not panel.duplicated(['country','first_target_date']).any()
    assert targets.target_date.max() < pd.Timestamp('2024-01-01')
    assert targets.reference_ci.notna().all()
    write_csv(out/'features_clean.csv', panel)
    write_csv(out/'targets.csv', targets)
    write_csv(out/'feature_lineage.csv', lineage)
    write_json(out/'feature_sets.json', selectors)
    write_csv(out/'sample_alignment.csv', panel[panel.first_target_date.isin(pd.to_datetime(['2022-01-01','2023-01-01','2023-03-26','2023-10-29']))])
    for split_a, split_b in [('train','validation'),('validation','development')]:
        latest_origin = panel.loc[panel.split==split_a,'first_target_date'].max()
        earliest_cut = panel.loc[panel.split==split_b,'cutoff_date'].min()
        assert latest_origin+pd.Timedelta(days=2) <= earliest_cut
    return panel, targets, selectors

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE/'data_readiness/20261109/prepared_v1')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    eics = json.loads((HERE/'source_areas.json').read_text(encoding='utf-8'))['country_eic']
    econ = ROOT/'核查资料/econ.csv'
    assert sha(econ)=='6f62a712f0eddcffc587a63c5a28ffd27b26e73f9c51da4de7a3696efe600923'
    df = pd.read_csv(econ)
    df['date'] = pd.to_datetime(df.Timestamp, format='%Y/%m/%d')
    df = df[df.date < '2024-01-01'].copy()
    assert not df.duplicated(['ISO','date']).any()
    y = df.pivot(index='date',columns='ISO',values='Value').asfreq('D')
    manifest = [dict(file=str(econ), sha256=sha(econ), kind='official_ci_v2')]
    v3 = HERE/'runs/development_v3_20261107'
    flow_manifest = json.loads((v3/'source_manifest.json').read_text(encoding='utf-8'))
    for r in flow_manifest['flow_files']:
        assert sha(r['file']) == r['sha256']
        manifest.append(dict(**r, kind='flow_reused_from_verified_v3'))
    flow_path = v3/'daily_incoming_flow_mwh.csv'
    flows = pd.read_csv(flow_path,index_col=0,parse_dates=True)
    assert flows.index.max() < pd.Timestamp('2024-01-01')
    manifest.append(dict(file=str(flow_path), sha256=sha(flow_path),kind='verified_derived_flow'))
    flow_checks = derive_flow_days(flow_manifest,eics,out,flows)
    series_log, hourly_rows, daily_rows, local_rows, coverage = [], [], [], [], []
    local, counts = {}, {}
    for area,country in COUNTRIES.items():
        gen = read_hourly(area,'generation',eics[area],manifest,series_log)
        load = read_hourly(area,'load',eics[area],manifest,series_log)
        hourly_frame = load.join(gen)
        hours_export = hourly_frame.reset_index(names='hour_utc')
        hours_export.insert(0,'country',country)
        hourly_rows.append(hours_export)
        daily,cnt,expected = aggregate_day(hourly_frame)
        daily.columns = ['load_mwh' if c=='load' else f'gen_{c}_mwh' for c in daily]
        local[country] = daily
        counts[country] = cnt
        export = daily.copy()
        export.insert(0,'date',export.index)
        export.insert(0,'country',country)
        export['reference_ci'] = y[country].reindex(export.index)
        export['target_FLAG_after_observation'] = df[df.ISO==country].set_index('date').FLAG.reindex(export.index)
        daily_rows.append(export.reset_index(drop=True))
        local_daily,local_cnt,local_expected = aggregate_day(hourly_frame, 'Europe/Paris')
        local_daily.columns = daily.columns
        local_daily.insert(0,'date',local_daily.index)
        local_daily.insert(0,'country',country)
        local_daily['expected_hours'] = local_expected
        local_rows.append(local_daily.reset_index(drop=True))
        write_csv(out/f'{country}_daily_complete_hours.csv',cnt.reset_index(names='date'))
        for year in range(2019,2024):
            mask = daily.index.year==year
            for var in daily:
                g = daily.loc[mask,var]
                hvar = 'load' if var=='load_mwh' else var[4:7]
                coverage.append(dict(country=country,year=year,variable=var,days=len(g),
                    complete_days=int(g.notna().sum()),missing_days=int(g.isna().sum()),
                    coverage=float(g.notna().mean()),reported_zero_days=int((g==0).sum()),
                    negative_days=int((g<0).sum()),
                    complete_hours=int(cnt.loc[mask,hvar].sum()),
                    status='never_reported_in_training_not_zero' if year<=2021 and not g.notna().any() else 'strict_daily_observation'))
    daily_all = pd.concat(daily_rows,ignore_index=True)
    assert len(daily_all)==len(DAYS)*len(COUNTRIES)
    assert not daily_all.duplicated(['country','date']).any()
    write_csv(out/'hourly_local_mw.csv',pd.concat(hourly_rows,ignore_index=True))
    write_csv(out/'daily_local_inputs.csv',daily_all)
    write_csv(out/'daily_local_inputs_cet_sensitivity.csv',pd.concat(local_rows,ignore_index=True))
    write_csv(out/'coverage_by_country_year_variable.csv',coverage)
    write_csv(out/'series_processing_log.csv',series_log)
    panel,targets,selectors=build_matrices(y,flows,local,counts,out)
    write_json(out/'source_manifest.json',manifest)
    assert all(sha(r['file'])==r['sha256'] for r in manifest)
    checks = dict(raw_unchanged=True,unique_country_date=True,unknown_values_filled_with_zero=False,
        holdout_2024_predicted_or_scored=False,training_performed=False,
        daily_country_rows=len(daily_all),input_matrix_rows=len(panel),target_rows=len(targets),
        source_files=len(manifest),latest_target=str(targets.target_date.max().date()),
        partial_hour_not_promoted=True,utc_days_require_24_hours=True,
        local_day_sensitivity_expected_hours=sorted(set(local_expected)),
        historical_first_publication_verified=False,ci_day_boundary_verified=False,
        source_cutoff_days=2,split_boundary_label_availability_purge=True,
        flow_checks=flow_checks,
        generated_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(out/'verification.json',checks)
    print(json.dumps(checks,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
