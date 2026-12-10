
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
CALENDAR_NAMES = ['dow_sin', 'dow_cos', 'month_sin', 'month_cos', 'annual_sin', 'annual_cos']
PSR = {
    'B01':'生物质', 'B02':'褐煤', 'B03':'煤制气', 'B04':'天然气', 'B05':'硬煤',
    'B06':'燃油', 'B07':'油页岩', 'B08':'泥炭', 'B09':'地热', 'B10':'抽水蓄能发电',
    'B11':'径流式水电', 'B12':'水库式水电', 'B13':'海洋能', 'B14':'核电',
    'B15':'其他可再生能源', 'B16':'光伏', 'B17':'废弃物', 'B18':'海上风电',
    'B19':'陆上风电', 'B20':'其他',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csvout(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def workspace_path(value):
    path = (WORKSPACE / value).resolve()
    if not path.is_relative_to(WORKSPACE):
        raise ValueError(f'Source outside workspace: {path}')
    return path


def read_econ_slice(path, cfg):
    # Check identity of the complete official file, but construct no 2024 arrays.
    assert sha(path) == cfg['econ_sha256'], 'Official CI identity mismatch'
    nodes = sorted(set(cfg['countries']) | {n for ns in cfg['neighbors'].values() for n in ns})
    records = []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            year = int(row['Timestamp'].split('/')[0])
            if not 2019 <= year <= 2023 or row['ISO'] not in nodes:
                continue
            records.append({
                'country': row['ISO'], 'date': pd.Timestamp(row['Timestamp']),
                'value': float(row['Value']) if row['Value'].strip() else np.nan,
                'flag': row['FLAG'],
            })
    result = pd.DataFrame(records)
    assert not result.duplicated(['country', 'date']).any()
    return result


def calendar(dates):
    dates = pd.DatetimeIndex(dates)
    year_days = np.where(dates.is_leap_year, 366., 365.)
    angles = [2 * np.pi * dates.dayofweek.to_numpy() / 7,
              2 * np.pi * (dates.month.to_numpy() - 1) / 12,
              2 * np.pi * (dates.dayofyear.to_numpy() - 1) / year_days]
    return np.column_stack([fn(a) for a in angles for fn in (np.sin, np.cos)]).astype('float32')


def validate_daily(frame, index, context):
    assert frame.index.is_unique, f'{context}: duplicate dates'
    assert frame.index.equals(index), f'{context}: unexpected date coverage or order'
    assert not np.isinf(frame.select_dtypes('number').to_numpy()).any(), f'{context}: inf'


def check_sources(cfg, prepared):
    prior = json.loads(workspace_path(cfg['previous_delivery_manifest']).read_text(encoding='utf-8'))
    pinned = {workspace_path(row['path']): row['sha256'] for row in prior['files']}
    paths = [workspace_path(cfg['econ_file']), prepared / 'daily_local_inputs.csv',
             prepared / 'daily_incoming_flow_utc_mwh.csv',
             prepared / 'daily_incoming_flow_complete_hours.csv',
             prepared / 'features_clean.csv', prepared / 'targets.csv',
             prepared / 'source_manifest.json']
    paths += [prepared / f'{c}_daily_complete_hours.csv' for c in cfg['countries']]
    direct = []
    for path in paths:
        actual = sha(path)
        expected = cfg['econ_sha256'] if path == paths[0] else pinned.get(path)
        assert expected is not None, f'No frozen identity for {path}'
        assert actual == expected, f'Previously prepared source changed: {path}'
        direct.append(dict(path=str(path.relative_to(WORKSPACE)), sha256=actual, bytes=path.stat().st_size))
    upstream = json.loads((prepared / 'source_manifest.json').read_text(encoding='utf-8'))
    checked = []
    for record in upstream:
        path = workspace_path(record['file'])
        assert sha(path) == record['sha256'], f'Upstream hash mismatch: {path}'
        checked.append(dict(path=str(path.relative_to(WORKSPACE)), kind=record['kind'],
                            sha256=record['sha256'], bytes=path.stat().st_size,
                            mtime_ns=path.stat().st_mtime_ns))
    return direct, checked


def build(config_path, out):
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    assert cfg['history_days'] == 28 and cfg['cutoff_days_before_target'] == 2
    assert out.resolve().is_relative_to(HERE / 'data'), 'Outputs must be inside this project/data'
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite snapshot: {out}. Use a new --output name.')
    prepared = workspace_path(cfg['prepared_directory'])
    print('Verifying frozen daily inputs and 177 upstream file identities...', flush=True)
    direct, upstream = check_sources(cfg, prepared)
    area_cfg = json.loads(workspace_path(cfg['previous_area_config']).read_text(encoding='utf-8'))
    for country, neighbors in cfg['neighbors'].items():
        target = cfg['iso2'][country]
        expected = {b if a == target else a for a, b in (p.split('-') for p in area_cfg['pairs']) if target in (a, b)}
        assert expected == {cfg['iso2'][n] for n in neighbors}

    days = pd.date_range(cfg['source_day_start'], cfg['source_day_end'])
    econ = read_econ_slice(workspace_path(cfg['econ_file']), cfg)
    ci = econ.pivot(index='date', columns='country', values='value').reindex(days)
    flags = econ.pivot(index='date', columns='country', values='flag').reindex(days)
    assert ci.notna().all().all(), 'Unexpected missing CI; do not silently fill targets'
    assert set(flags.stack().unique()) <= {'N', 'F'}
    local = pd.read_csv(prepared / 'daily_local_inputs.csv', parse_dates=['date'])
    assert not local.duplicated(['country', 'date']).any()
    flows = pd.read_csv(prepared / 'daily_incoming_flow_utc_mwh.csv', index_col='date', parse_dates=True)
    flow_hours = pd.read_csv(prepared / 'daily_incoming_flow_complete_hours.csv', index_col='date', parse_dates=True)
    validate_daily(flows, days, 'flows')
    validate_daily(flow_hours, days, 'flow hours')
    assert ((flow_hours >= 0) & (flow_hours <= 24)).all().all()
    assert np.array_equal(flows.notna(), flow_hours.eq(24)), 'Flow completeness mismatch'
    assert (flows.stack() >= 0).all()

    origin_parts = [pd.DataFrame({'target_date': pd.date_range(*bounds), 'split': split})
                    for split, bounds in cfg['splits'].items()]
    origin_frame = pd.concat(origin_parts, ignore_index=True)
    origins = pd.DatetimeIndex(origin_frame.target_date)
    splits = origin_frame.split.to_numpy(dtype='U11')
    assert origins.is_unique and origins.is_monotonic_increasing and origins.max().year == 2023
    cutoff = origins - pd.Timedelta(days=2)
    history = cutoff.to_numpy(dtype='datetime64[D]')[:, None] - np.arange(27, -1, -1).astype('timedelta64[D]')
    offsets = days.get_indexer(history.reshape(-1)).reshape(len(origins), 28)
    assert (offsets >= 0).all() and np.all(np.diff(history, axis=1) == np.timedelta64(1, 'D'))
    fit_positions = np.unique(offsets[splits == 'train'])
    fit_days = days[fit_positions]
    assert fit_days.max() < pd.Timestamp(cfg['splits']['validation'][0])
    common_n = flags[cfg['countries']].eq('N').all(axis=1).reindex(origins).to_numpy()
    issue = (origins - pd.Timedelta(days=1)).tz_localize('UTC') + pd.Timedelta(hours=18)
    old_index = pd.read_csv(prepared / 'features_clean.csv', usecols=['country', 'first_target_date', 'cutoff_date', 'issue_time_utc', 'split'])
    old_targets = pd.read_csv(prepared / 'targets.csv')
    old_targets = old_targets[old_targets.horizon == 1]

    out.mkdir(parents=True)
    (out / 'arrays').mkdir()
    (out / 'preprocessing').mkdir()
    dump(out / 'config_snapshot.json', cfg)
    all_index, dictionary, excluded, quality, coverage, dataset_stats = [], [], [], [], [], []
    spot_summaries, spot_values, f_exposure = [], [], []
    source_flags = econ[econ.flag.eq('F')].copy()
    csvout(out / 'ci_F_source_records_audit_only.csv', source_flags)
    boundary_rows = []
    for left, right in [('train', 'validation'), ('validation', 'development')]:
        last_y = origins[splits == left].max()
        next_c = cutoff[splits == right].min()
        assert last_y <= next_c
        boundary_rows.append(dict(previous_split=left, next_split=right,
                                  previous_last_target=str(last_y.date()),
                                  next_first_cutoff=str(next_c.date()),
                                  target_available_under_assumption=True))

    for country in cfg['countries']:
        print(f'Building {country}: {len(origins)} origins and four information sets...', flush=True)
        daily = local[local.country.eq(country)].set_index('date').drop(columns='country')
        hours = pd.read_csv(prepared / f'{country}_daily_complete_hours.csv', index_col='date', parse_dates=True)
        validate_daily(daily, days, country)
        validate_daily(hours, days, country + ' hours')
        assert np.allclose(daily.reference_ci, ci[country], rtol=0, atol=1e-10)
        assert np.array_equal(daily.target_FLAG_after_observation, flags[country])
        assert np.array_equal(daily.load_mwh.notna(), hours.load.eq(24))
        gen = []
        for psr, label in PSR.items():
            key = f'gen_{psr}_mwh'
            assert np.array_equal(daily[key].notna(), hours[psr].eq(24))
            selected = daily[key].iloc[fit_positions].notna().any()
            if selected:
                gen.append(key)
            else:
                excluded.append(dict(country=country, feature=key, label=label,
                                     reason='No finite value in unique train-window source days',
                                     later_reported_days_audit_only=int(daily.loc[fit_days.max() + pd.Timedelta(days=1):, key].notna().sum())))
        frame = daily[['load_mwh', *gen]].copy()
        roles = {column: 'local' for column in frame}
        for neighbor in cfg['neighbors'][country]:
            name = f'neighbor_ci_{neighbor}'
            frame[name] = ci[neighbor]
            roles[name] = 'neighbor_ci'
        for neighbor in cfg['neighbors'][country]:
            name = f'flow_{neighbor}_to_{country}_mwh'
            edge = cfg['iso2'][neighbor] + '_' + cfg['iso2'][country]
            assert edge in flows
            frame[name] = flows[edge]
            roles[name] = 'directional_flow'
        frame['local_ci'] = ci[country]
        roles['local_ci'] = 'local'
        columns = list(frame)
        train_source = frame.iloc[fit_positions]
        assert train_source.notna().any().all(), 'All-missing training feature must not get a made-up median'
        median = train_source.median().to_numpy('float64')
        mean = train_source.mean().to_numpy('float64')
        std = train_source.std(ddof=0).to_numpy('float64')
        constant = std <= 1e-12
        scale = np.where(constant, 1., std)
        assert np.isfinite([median, mean, scale]).all() and (scale > 0).all()
        raw = frame.to_numpy('float64')[offsets]
        available = np.isfinite(raw)
        scaled = ((np.where(available, raw, median) - mean) / scale).astype('float32')
        assert np.isfinite(scaled).all()
        y = ci[country].reindex(origins).to_numpy('float64')
        y_flags = flags[country].reindex(origins).to_numpy(dtype='U1')
        y_mean = float(y[splits == 'train'].mean())
        y_std = float(y[splits == 'train'].std(ddof=0))
        y_scale = 1. if y_std <= 1e-12 else y_std
        assert np.isfinite(y).all() and y_scale > 0
        scaler = dict(country=country, feature_names=columns, median=median.tolist(),
                      mean=mean.tolist(), population_std=std.tolist(), scale=scale.tolist(),
                      constant_training_feature=constant.tolist(),
                      fit_source_dates=fit_days.strftime('%Y-%m-%d').tolist(),
                      fit_source_day_count=len(fit_days),
                      target_mean=y_mean, target_scale=y_scale,
                      target_fit_count=int((splits == 'train').sum()),
                      rule=cfg['preprocessing'])
        dump(out / 'preprocessing' / f'{country}.json', scaler)
        sample_ids = np.array([f'{country}_{d:%Y%m%d}' for d in origins])
        old = old_index[old_index.country.eq(country)].reset_index(drop=True)
        assert np.array_equal(pd.to_datetime(old.first_target_date), origins)
        assert np.array_equal(pd.to_datetime(old.cutoff_date), cutoff)
        assert np.array_equal(pd.to_datetime(old.issue_time_utc, utc=True), issue)
        assert np.array_equal(old.split, splits)
        old_y = old_targets[old_targets.country.eq(country)].set_index('target_date').reference_ci
        assert np.allclose(old_y.reindex(origins.strftime('%Y-%m-%d')), y, rtol=0, atol=1e-10)
        idx = pd.DataFrame(dict(sample_id=sample_ids, country=country, target_date=origins.strftime('%Y-%m-%d'),
                                split=splits, history_start=pd.DatetimeIndex(history[:, 0]).strftime('%Y-%m-%d'),
                                history_end=cutoff.strftime('%Y-%m-%d'), history_days=28,
                                issue_time_utc=issue.strftime('%Y-%m-%dT%H:%M:%SZ'),
                                cutoff_day_end_utc=(cutoff + pd.Timedelta(days=1)).strftime('%Y-%m-%dT00:00:00Z'),
                                reference_ci=y, target_flag_audit_only=y_flags,
                                target_is_N=y_flags == 'N', all_three_targets_N=common_n))
        all_index.append(idx)
        local_f = flags[country].eq('F').to_numpy()[offsets].sum(axis=1)
        neighbor_f_daily = flags[cfg['neighbors'][country]].eq('F').sum(axis=1).to_numpy()
        neighbor_f = neighbor_f_daily[offsets].sum(axis=1)
        for i in np.flatnonzero((local_f + neighbor_f) > 0):
            f_exposure.append(dict(sample_id=sample_ids[i], country=country, target_date=idx.target_date.iloc[i],
                                   local_ci_F_history_days=int(local_f[i]),
                                   neighbor_ci_F_history_cells=int(neighbor_f[i])))
        for split in cfg['splits']:
            subset = splits == split
            quality.append(dict(country=country, split=split, samples=int(subset.sum()),
                                target_N=int(((y_flags == 'N') & subset).sum()),
                                target_F=int(((y_flags == 'F') & subset).sum()),
                                all_three_target_N_samples=int((common_n & subset).sum())))
        for feature in columns:
            category = roles[feature]
            label = ('本国消费侧参考碳强度' if feature == 'local_ci' else
                     '本国负荷' if feature == 'load_mwh' else
                     PSR[feature.split('_')[1]] if feature.startswith('gen_') else
                     '邻国消费侧参考碳强度' if category == 'neighbor_ci' else '流入目标国的方向物理电量')
            dictionary.append(dict(country=country, feature=feature, role=category, label=label,
                                   unit='kg CO2/MWh' if feature == 'local_ci' or category == 'neighbor_ci' else 'MWh',
                                   included_in='|'.join(g for g, r in cfg['information_sets'].items() if category in r),
                                   mask_definition='1=finite supplied daily value; not a claim of direct observation',
                                   last_source_day='D-2', target_flag_predictor=False))

        hist_cal = calendar(pd.DatetimeIndex(history.reshape(-1))).reshape(len(origins), 28, 6)
        target_cal = calendar(origins)
        for group, included_roles in cfg['information_sets'].items():
            selected = np.array([i for i, col in enumerate(columns) if roles[col] in included_roles])
            names = np.array([columns[i] for i in selected])
            assert names[-1] == 'local_ci'
            np.savez_compressed(out / 'arrays' / f'{country}_{group}.npz',
                sample_id=sample_ids, split=splits, feature_names=names,
                history_dates=history, target_dates=origins.to_numpy('datetime64[D]'),
                cutoff_dates=cutoff.to_numpy('datetime64[D]'),
                issue_time_utc=issue.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy(dtype='U20'),
                x_raw=raw[:, :, selected], available_mask=available[:, :, selected].astype('uint8'),
                x_scaled=scaled[:, :, selected],
                historical_calendar=hist_cal, target_calendar=target_cal,
                calendar_names=np.array(CALENDAR_NAMES),
                y_raw=y, y_scaled=((y-y_mean)/y_scale).astype('float32'),
                target_flag_audit_only=y_flags, target_is_N=(y_flags == 'N'),
                all_three_targets_N=common_n, target_feature_index=np.array(len(selected)-1, dtype='int64'))
            for split in cfg['splits']:
                chosen = splits == split
                mask = available[chosen][:, :, selected]
                dataset_stats.append(dict(country=country, information_set=group, split=split,
                                          samples=int(chosen.sum()), history_days=28, numeric_features=len(selected),
                                          missing_cells=int((~mask).sum()), cells=int(mask.size),
                                          missing_fraction=float((~mask).mean()),
                                          windows_with_missing=int((~mask).any(axis=(1, 2)).sum()),
                                          raw_unknowns_retained=True))
            for col in selected:
                for split in cfg['splits']:
                    chosen = splits == split
                    unique_pos = np.unique(offsets[chosen])
                    values = frame.iloc[unique_pos, col]
                    coverage.append(dict(country=country, information_set=group, split=split,
                                         feature=columns[col], unique_history_days=len(unique_pos),
                                         supplied_days=int(values.notna().sum()), missing_days=int(values.isna().sum()),
                                         reported_zero_days=int(values.eq(0).sum())))

        # Include split edges, leap day, a missing-load day, and the F-label date.
        cases = ['2019-02-01', '2020-02-29', '2021-12-27', '2022-01-01',
                 '2022-12-27', '2023-01-01', '2023-05-28', '2023-06-10', '2023-12-29']
        missing_load_pos = np.flatnonzero(~available[:, :, columns.index('load_mwh')].all(axis=1))
        if len(missing_load_pos):
            cases.append(str(origins[missing_load_pos[0]].date()))
        for date in dict.fromkeys(cases):
            pos = origins.get_loc(date)
            spot_summaries.append(idx.iloc[pos].to_dict())
            for step in range(28):
                for col, feature in enumerate(columns):
                    present = bool(available[pos, step, col])
                    spot_values.append(dict(sample_id=sample_ids[pos], country=country,
                                            target_date=date, history_step=step,
                                            source_date=str(pd.Timestamp(history[pos, step]).date()),
                                            feature=feature, raw_value=raw[pos, step, col],
                                            available=int(present),
                                            model_filled_value=float(raw[pos, step, col] if present else median[col]),
                                            standardized_value=float(scaled[pos, step, col]),
                                            fill_is_physical_observation=False if not present else None))

    index_frame = pd.concat(all_index, ignore_index=True)
    assert not index_frame.duplicated(['country', 'target_date']).any()
    csvout(out / 'sample_index.csv', index_frame)
    csvout(out / 'feature_dictionary.csv', dictionary)
    csvout(out / 'excluded_training_empty_generation.csv', excluded)
    csvout(out / 'target_quality_summary.csv', quality)
    csvout(out / 'feature_coverage.csv', coverage)
    csvout(out / 'dataset_summary.csv', dataset_stats)
    csvout(out / 'date_spotchecks.csv', spot_summaries)
    csvout(out / 'window_value_spotchecks.csv', spot_values)
    csvout(out / 'F_history_exposure_audit_only.csv', f_exposure)
    csvout(out / 'split_boundary_checks.csv', boundary_rows)
    omitted = pd.date_range(origins.min(), origins.max()).difference(origins)
    csvout(out / 'excluded_origin_dates.csv', [dict(target_date=str(d.date()),
            reason='Retained existing split-boundary purge, not a missing-data deletion') for d in omitted])
    for record in direct:
        assert sha(workspace_path(record['path'])) == record['sha256']
    for record in upstream:
        stat = workspace_path(record['path']).stat()
        assert stat.st_size == record['bytes'] and stat.st_mtime_ns == record['mtime_ns']
    source_manifest = dict(direct_inputs=direct, upstream_inputs=upstream,
                           previous_delivery_manifest_sha256=sha(workspace_path(cfg['previous_delivery_manifest'])),
                           previous_area_config_sha256=sha(workspace_path(cfg['previous_area_config'])),
                           builder_sha256=sha(Path(__file__)), config_sha256=sha(config_path))
    dump(out / 'source_manifest.json', source_manifest)
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), version=cfg['version'],
                   countries=cfg['countries'], samples=len(index_frame), unique_target_dates=len(origins),
                   array_files=12, history_days=28,
                   counts_per_country={s: int((splits == s).sum()) for s in cfg['splits']},
                   fit_source_day_count=len(fit_days), fit_source_start=str(fit_days.min().date()),
                   fit_source_end=str(fit_days.max().date()),
                   history_min=str(pd.Timestamp(history.min()).date()),
                   history_max=str(pd.Timestamp(history.max()).date()),
                   target_max=str(origins.max().date()), target_F_records=int((index_frame.target_flag_audit_only == 'F').sum()),
                   filled_CI_source_records_audit_only=len(source_flags),
                   upstream_identity_checks=len(upstream), raw_and_old_inputs_preserved=True,
                   train_preprocessing_only=True, date_alignment_all_samples_checked=True,
                   no_2024_windows=True, model_training_performed=False,
                   historical_publication_and_ci_day_boundary_not_certified=True)
    dump(out / 'build_verification.json', summary)
    payload = []
    for path in sorted(out.rglob('*')):
        if path.is_file():
            payload.append(dict(path=path.relative_to(out).as_posix(), sha256=sha(path), bytes=path.stat().st_size))
    dump(out / 'payload_manifest.json', payload)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'configs/windows_28d_v1.json')
    parser.add_argument('--output', type=Path, default=HERE / 'data/windows_28d_v1')
    args = parser.parse_args()
    build(args.config.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
