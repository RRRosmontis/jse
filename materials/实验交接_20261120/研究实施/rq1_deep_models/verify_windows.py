
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def assert_close(a, b, context, atol=1e-10, rtol=1e-12):
    assert np.allclose(a, b, equal_nan=True, atol=atol, rtol=rtol), context


def check_calendar(array, date_array):
    dates = pd.DatetimeIndex(np.asarray(date_array).reshape(-1))
    denominator = np.where(dates.is_leap_year, 366, 365)
    expected = np.array([
        np.sin(dates.weekday / 7 * 2 * np.pi), np.cos(dates.weekday / 7 * 2 * np.pi),
        np.sin((dates.month - 1) / 12 * 2 * np.pi), np.cos((dates.month - 1) / 12 * 2 * np.pi),
        np.sin((dates.dayofyear - 1) / denominator * 2 * np.pi),
        np.cos((dates.dayofyear - 1) / denominator * 2 * np.pi),
    ]).T
    assert_close(array.reshape(-1, 6), expected, 'calendar mismatch', atol=7e-8, rtol=1e-6)


def verify(folder):
    cfg = json.loads((folder / 'config_snapshot.json').read_text(encoding='utf-8'))
    manifest = json.loads((folder / 'source_manifest.json').read_text(encoding='utf-8'))
    payload = json.loads((folder / 'payload_manifest.json').read_text(encoding='utf-8'))
    for record in payload:
        path = (folder / record['path']).resolve()
        assert path.is_relative_to(folder), 'payload path escapes snapshot'
        assert file_sha(path) == record['sha256'], f'Payload changed: {path.name}'
    for record in manifest['direct_inputs'] + manifest['upstream_inputs']:
        path = (WORKSPACE / record['path']).resolve()
        assert path.is_relative_to(WORKSPACE)
        assert file_sha(path) == record['sha256'], f'Input changed: {path}'
    assert file_sha(HERE / 'build_windows.py') == manifest['builder_sha256']
    assert file_sha(HERE / 'configs/windows_28d_v1.json') == manifest['config_sha256']

    prepared = WORKSPACE / cfg['prepared_directory']
    local = pd.read_csv(prepared / 'daily_local_inputs.csv', parse_dates=['date'])
    flows = pd.read_csv(prepared / 'daily_incoming_flow_utc_mwh.csv', index_col='date', parse_dates=True)
    flow_hours = pd.read_csv(prepared / 'daily_incoming_flow_complete_hours.csv', index_col='date', parse_dates=True)
    econ = pd.read_csv(WORKSPACE / cfg['econ_file'])
    econ = econ[econ.Timestamp.str[:4].astype(int).between(2019, 2023)].copy()
    econ['date'] = pd.to_datetime(econ.Timestamp, format='%Y/%m/%d')
    ci = econ.pivot(index='date', columns='ISO', values='Value')
    flags = econ.pivot(index='date', columns='ISO', values='FLAG')
    sample_index = pd.read_csv(folder / 'sample_index.csv')
    dictionary = pd.read_csv(folder / 'feature_dictionary.csv')
    excluded = pd.read_csv(folder / 'excluded_training_empty_generation.csv')
    expected_dates = pd.DatetimeIndex(np.concatenate([
        pd.date_range(*bounds).to_numpy() for bounds in cfg['splits'].values()
    ]))
    expected_splits = np.concatenate([np.repeat(split, len(pd.date_range(*bounds)))
                                     for split, bounds in cfg['splits'].items()])
    all_country_n = flags[cfg['countries']].reindex(expected_dates).eq('N').all(axis=1).to_numpy()
    assert not sample_index.duplicated(['country', 'target_date']).any()
    assert len(sample_index) == len(expected_dates) * len(cfg['countries'])
    assert not dictionary.feature.str.contains('FLAG|flag|target|reference_ci', regex=True).any()
    assert not dictionary.target_flag_predictor.any()
    checked_cells = 0
    spot = []
    summaries = []
    flagged_targets = []
    for country in cfg['countries']:
        daily = local[local.country.eq(country)].set_index('date')
        hours = pd.read_csv(prepared / f'{country}_daily_complete_hours.csv', index_col='date', parse_dates=True)
        scaler = json.loads((folder / 'preprocessing' / f'{country}.json').read_text(encoding='utf-8'))
        with np.load(folder / 'arrays' / f'{country}_C.npz', allow_pickle=False) as archive:
            cpack = {key: archive[key] for key in archive.files}
        train_history_days = np.unique(cpack['history_dates'][cpack['split'] == 'train'])
        assert np.array_equal(np.array(scaler['fit_source_dates'], dtype='datetime64[D]'), train_history_days)
        assert len(train_history_days) == scaler['fit_source_day_count'] == 1088
        expected_active = [name for name in daily if name.startswith('gen_') and
                           daily[name].reindex(pd.DatetimeIndex(train_history_days)).notna().any()]
        actual_active = [name for name in cpack['feature_names'] if name.startswith('gen_')]
        assert actual_active == expected_active
        expected_excluded = {name for name in daily if name.startswith('gen_')} - set(expected_active)
        assert set(excluded.loc[excluded.country.eq(country), 'feature']) == expected_excluded
        source = pd.DataFrame(index=daily.index)
        for name in cpack['feature_names']:
            if name == 'local_ci':
                source[name] = ci[country]
            elif name == 'load_mwh' or name.startswith('gen_'):
                source[name] = daily[name]
                hour_name = 'load' if name == 'load_mwh' else name.split('_')[1]
                assert np.array_equal(source[name].notna(), hours[hour_name].eq(24))
            elif name.startswith('neighbor_ci_'):
                neighbor = name.rsplit('_', 1)[1]
                assert neighbor in cfg['neighbors'][country]
                source[name] = ci[neighbor]
            elif name.startswith('flow_'):
                neighbor = name.split('_')[1]
                assert name == f'flow_{neighbor}_to_{country}_mwh'
                edge = cfg['iso2'][neighbor] + '_' + cfg['iso2'][country]
                source[name] = flows[edge]
                assert np.array_equal(source[name].notna(), flow_hours[edge].eq(24))
            else:
                raise AssertionError(f'Unexpected feature: {name}')
        assert list(source) == scaler['feature_names']
        train_unique = source.reindex(pd.DatetimeIndex(train_history_days)).to_numpy()
        median = np.nanmedian(train_unique, axis=0)
        center = np.nanmean(train_unique, axis=0)
        standard = np.nanstd(train_unique, axis=0, ddof=0)
        scale = np.where(standard <= 1e-12, 1., standard)
        assert_close(median, scaler['median'], 'train median', atol=1e-8)
        assert_close(center, scaler['mean'], 'train mean', atol=1e-8)
        assert_close(scale, scaler['scale'], 'train scale', atol=1e-8)
        actual_y = ci[country].reindex(expected_dates).to_numpy()
        assert_close(actual_y[expected_splits == 'train'].mean(), scaler['target_mean'], 'label mean')
        assert_close(actual_y[expected_splits == 'train'].std(), scaler['target_scale'], 'label scale')
        y_flags = flags[country].reindex(expected_dates).to_numpy()
        for i in np.flatnonzero(y_flags == 'F'):
            flagged_targets.append(dict(country=country, target_date=str(expected_dates[i].date()),
                                        value=float(actual_y[i]), flag='F'))
        for group, roles in cfg['information_sets'].items():
            with np.load(folder / 'arrays' / f'{country}_{group}.npz', allow_pickle=False) as data:
                pack = {key: data[key] for key in data.files}
            dates = pack['target_dates']
            history = pack['history_dates']
            assert np.array_equal(dates, expected_dates.to_numpy(dtype='datetime64[D]'))
            assert np.array_equal(pack['split'], expected_splits)
            assert np.array_equal(history[:, 0], dates - np.timedelta64(29, 'D'))
            assert np.array_equal(history[:, -1], dates - np.timedelta64(2, 'D'))
            assert np.all(np.diff(history, axis=1) == np.timedelta64(1, 'D'))
            assert np.array_equal(pack['cutoff_dates'], history[:, -1])
            issue = pd.to_datetime(pack['issue_time_utc'], utc=True)
            assert ((expected_dates.tz_localize('UTC') - issue) == pd.Timedelta(hours=6)).all()
            end_of_history = pd.DatetimeIndex(history[:, -1]).tz_localize('UTC') + pd.Timedelta(days=1)
            assert (end_of_history <= issue).all()
            names = list(pack['feature_names'])
            expected_names = [n for n in cpack['feature_names'] if
                              ('neighbor_ci' if n.startswith('neighbor_ci_') else
                               'directional_flow' if n.startswith('flow_') else 'local') in roles]
            assert names == expected_names and names[-1] == 'local_ci'
            assert pack['target_feature_index'].item() == len(names)-1
            actual_raw = source[names].reindex(pd.DatetimeIndex(history.reshape(-1))).to_numpy().reshape(len(dates), 28, len(names))
            assert_close(pack['x_raw'], actual_raw, 'all raw historical cells')
            mask = np.isfinite(actual_raw)
            assert np.array_equal(pack['available_mask'], mask)
            assert np.array_equal(np.isnan(pack['x_raw']), ~mask)
            positions = [list(source).index(n) for n in names]
            expected_scaled = ((np.where(mask, actual_raw, median[positions]) - center[positions]) / scale[positions]).astype('float32')
            assert_close(pack['x_scaled'], expected_scaled, 'scaled inputs', atol=2e-6, rtol=2e-6)
            assert np.isfinite(pack['x_scaled']).all() and pack['x_scaled'].dtype == np.float32
            assert_close(pack['y_raw'], actual_y, 'target values')
            assert_close(pack['y_scaled'], ((actual_y-scaler['target_mean'])/scaler['target_scale']).astype('float32'), 'target scale', atol=1e-6)
            assert np.array_equal(pack['target_flag_audit_only'], y_flags)
            assert np.array_equal(pack['target_is_N'], y_flags == 'N')
            assert np.array_equal(pack['all_three_targets_N'], all_country_n)
            check_calendar(pack['historical_calendar'], history)
            check_calendar(pack['target_calendar'], dates)
            assert np.max(dates) < np.datetime64('2024-01-01')
            assert np.array_equal(pack['sample_id'], cpack['sample_id'])
            summaries.append(dict(country=country, information_set=group,
                                  samples=len(dates), features=len(names),
                                  raw_cells=int(actual_raw.size), missing_cells=int((~mask).sum()),
                                  original_reported_zero_cells=int((actual_raw == 0).sum())))
            checked_cells += actual_raw.size

        index_country = sample_index[sample_index.country.eq(country)]
        assert np.array_equal(pd.to_datetime(index_country.target_date).to_numpy(dtype='datetime64[D]'), cpack['target_dates'])
        assert np.array_equal(index_country.target_flag_audit_only, y_flags)
        assert_close(index_country.reference_ci, actual_y, 'index labels')
        # Human-readable oracle cases include a leap day inside the history window.
        for target in ['2019-02-01', '2020-02-29', '2020-03-02', '2021-12-27',
                       '2022-01-01', '2022-12-27', '2023-01-01', '2023-05-28', '2023-06-10', '2023-12-29']:
            pos = expected_dates.get_loc(target)
            spot.append(dict(country=country, target_date=target, split=str(expected_splits[pos]),
                             issue_time_utc=str(cpack['issue_time_utc'][pos]),
                             expected_first_source=str((pd.Timestamp(target)-pd.Timedelta(days=29)).date()),
                             actual_first_source=str(cpack['history_dates'][pos, 0]),
                             expected_last_source=str((pd.Timestamp(target)-pd.Timedelta(days=2)).date()),
                             actual_last_source=str(cpack['history_dates'][pos, -1]),
                             history_days=28, source_and_label_match=True,
                             target_flag=str(y_flags[pos]), target_value=float(actual_y[pos])))

    boundary = pd.read_csv(folder / 'split_boundary_checks.csv')
    assert (pd.to_datetime(boundary.previous_last_target) <= pd.to_datetime(boundary.next_first_cutoff)).all()
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), status='passed',
                  independent_of_builder=True, array_files=12, sample_count=len(sample_index),
                  raw_window_cells_checked=int(checked_cells), all_dates_checked=True,
                  all_raw_values_masks_and_labels_match_daily_sources=True,
                  fill_and_scale_refitted_from_unique_train_days=True,
                  calendar_and_leap_day_checked=True, split_boundary_checked=True,
                  source_and_payload_hashes_match=True, no_unknown_raw_value_replaced_with_zero=True,
                  target_flags_are_metadata_only=True, no_2024_windows=True,
                  model_training_performed=False, flagged_target_records=flagged_targets)
    (folder / 'independent_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pd.DataFrame(spot).to_csv(folder / 'independent_date_spotchecks.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(summaries).to_csv(folder / 'independent_array_checks.csv', index=False, encoding='utf-8-sig')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE / 'data/windows_28d_v1')
    args = parser.parse_args()
    verify(args.data.resolve())
